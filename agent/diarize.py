"""Speaker diarization: who spoke when.

Uses the open pyannote model locally (CPU works, GPU is faster).
The model is gated: accept its terms on Hugging Face once and put HF_TOKEN in .env.
"""
import os
from pathlib import Path


def diarize(wav_path: Path, hf_token: str, model_name: str, num_speakers: int | None = None) -> list[dict]:
    # Imported here so the rest of the project (and the tests) work without torch installed.
    import soundfile as sf
    import torch
    from pyannote.audio import Pipeline

    os.environ.setdefault("HF_TOKEN", hf_token)
    pipeline = Pipeline.from_pretrained(model_name, use_auth_token=hf_token)
    if pipeline is None:
        raise SystemExit(
            f"Could not load {model_name}. Accept the model terms on huggingface.co "
            "and check HF_TOKEN in .env."
        )
    if torch.cuda.is_available():
        pipeline.to(torch.device("cuda"))

    # Audio is loaded here and passed in memory, so pyannote does not depend on
    # torchaudio's file readers (they changed in recent torchaudio versions).
    data, sample_rate = sf.read(str(wav_path), dtype="float32", always_2d=True)
    waveform = torch.from_numpy(data.T)  # (channels, samples)

    kwargs = {"num_speakers": num_speakers} if num_speakers else {}
    annotation = pipeline({"waveform": waveform, "sample_rate": sample_rate}, **kwargs)

    raw = [
        {"start": round(turn.start, 2), "end": round(turn.end, 2), "label": label}
        for turn, _, label in annotation.itertracks(yield_label=True)
    ]
    return rename_speakers(raw)


def rename_speakers(raw_turns: list[dict]) -> list[dict]:
    """SPEAKER_00, SPEAKER_01 ... -> 'Speaker 1', 'Speaker 2' in order of first appearance."""
    order: dict[str, str] = {}
    turns = []
    for t in sorted(raw_turns, key=lambda t: t["start"]):
        if t["label"] not in order:
            order[t["label"]] = f"Speaker {len(order) + 1}"
        turns.append({"start": t["start"], "end": t["end"], "speaker": order[t["label"]]})
    return turns
