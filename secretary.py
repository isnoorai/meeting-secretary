"""Meeting Secretary Agent — one command: audio in, transcript and protocol out.

    python secretary.py samples/meeting.m4a
    python secretary.py samples/meeting.m4a --language ru --num-speakers 3

Results go to output/<audio name>/ and the run log to logs/.
"""
import argparse
import json
from pathlib import Path

from agent import config
from agent.audio import check_input, duration_seconds, prepare
from agent.logger import RunLogger
from agent.merge import build_transcript, speaker_stats
from agent.protocol import apply_names, find_speaker_names, make_protocol
from agent.render import protocol_markdown, write_json, write_transcript

LANG_CODES = {"kazakh": "kk", "russian": "ru", "english": "en"}


def cached(path: Path, reuse: bool, make, logger, step: str):
    """Reuse a saved step result (so a re-run does not pay for diarization/ASR again)."""
    if reuse and path.exists():
        logger.log("step_reused", step=step, file=str(path))
        return json.loads(path.read_text(encoding="utf-8"))
    data = make()
    write_json(path, data)
    return data


def main() -> None:
    ap = argparse.ArgumentParser(description="Audio in, transcript and protocol out.")
    ap.add_argument("audio", type=Path, help="mp3, wav or m4a file")
    ap.add_argument("--out", type=Path, help="output folder (default: output/<audio name>)")
    ap.add_argument("--language", choices=sorted(config.SUPPORTED_LANGUAGES),
                    help="kk, ru or en (default: detect automatically)")
    ap.add_argument("--num-speakers", type=int, help="if you know how many people spoke")
    ap.add_argument("--reuse", action="store_true", help="reuse saved diarization/ASR from a previous run")
    args = ap.parse_args()

    check_input(args.audio)
    out = args.out or Path("output") / args.audio.stem
    out.mkdir(parents=True, exist_ok=True)
    logger = RunLogger(Path("logs"))
    logger.log("run_started", audio=str(args.audio), output=str(out),
               duration_s=round(duration_seconds(args.audio), 1),
               llm_model=config.LLM_MODEL, asr_model=config.ASR_MODEL)

    from groq import Groq
    client = Groq(api_key=config.require("GROQ_API_KEY", config.GROQ_API_KEY))

    # 1. Prepare audio
    wav, mp3 = prepare(args.audio, out / "work")
    logger.log("audio_prepared", wav=str(wav), mp3=str(mp3))

    # 2. Diarization: who spoke when
    def run_diarization():
        from agent.diarize import diarize
        return diarize(wav, config.require("HF_TOKEN", config.HF_TOKEN),
                       config.DIARIZATION_MODEL, args.num_speakers)
    turns = cached(out / "diarization.json", args.reuse, run_diarization, logger, "diarization")
    stats = speaker_stats(turns)
    write_json(out / "speakers.json", stats)
    logger.log("diarization_done", num_speakers=stats["num_speakers"], turns=len(turns),
               talk_time={s["speaker"]: s["talk_time"] for s in stats["speakers"]})

    # 3. Speech recognition: what was said
    def run_asr():
        from agent.transcribe import transcribe
        return transcribe(mp3, client, config.ASR_MODEL, args.language)
    asr = cached(out / "asr.json", args.reuse, run_asr, logger, "asr")
    language = args.language or LANG_CODES.get(str(asr.get("language", "")).lower(), asr.get("language"))
    logger.log("asr_done", language=language, segments=len(asr["segments"]), words=len(asr["words"]))

    # 4. Merge into a timed, speaker-labelled transcript
    lines = build_transcript(asr, turns)
    logger.log("transcript_built", lines=len(lines))

    # 5. Agent: names, protocol draft, validation, repair
    from agent.llm import GroqLLM
    llm = GroqLLM(client, config.LLM_MODEL, logger)
    names = find_speaker_names(lines, llm, logger)
    lines = apply_names(lines, names)
    for s in stats["speakers"]:
        if s["speaker"] in names:
            s["speaker"] = f"{names[s['speaker']]} ({s['speaker']})"
    write_json(out / "speakers.json", stats)
    write_json(out / "transcript.json", lines)
    write_transcript(out / "transcript.txt", lines)

    protocol = make_protocol(lines, llm, logger, language, config.MAX_REPAIR_ROUNDS)
    write_json(out / "protocol.json", protocol)
    (out / "protocol.md").write_text(protocol_markdown(protocol, stats, args.audio.name), encoding="utf-8")

    logger.log("run_finished", decisions=len(protocol["decisions"]), action_items=len(protocol["action_items"]),
               open_questions=len(protocol["open_questions"]),
               dropped=len(protocol["checks"]["dropped_items"]), auto_fixes=len(protocol["checks"]["auto_fixes"]))
    print(f"\nDone.\n  Transcript: {out / 'transcript.txt'}\n  Protocol:   {out / 'protocol.md'}\n  Log:        {logger.path}")


if __name__ == "__main__":
    main()
