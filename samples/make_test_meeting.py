"""Backup test audio (macOS only): builds a short 3-voice meeting with the built-in `say` voices.

Use it to check that the whole pipeline runs. The task asks for a REAL recording of
3 people, so for the submission record your own meeting (see meeting_script.md) and
say honestly in the report if you also used this synthetic file.

    python samples/make_test_meeting.py      ->  samples/test_meeting_tts.m4a
"""
import shutil
import subprocess
import tempfile
from pathlib import Path

# Three clearly different voices (US female, UK male, US male) so diarization can tell them apart.
VOICES = {"Aidana": "Samantha", "Erlan": "Daniel", "Dana": "Fred"}

SCRIPT = [
    ("Aidana", "Hi everyone, I'm Aidana. Let's start. Today we have three things: the Big Data report, the NLP lab, and our presentation."),
    ("Erlan", "Hello, my name is Erlan."),
    ("Dana", "Hi, I'm Dana."),
    ("Aidana", "First item, the Big Data report. What is still missing?"),
    ("Erlan", "The results section is done. We still need the conclusion and the references."),
    ("Dana", "I think we should submit it on Friday, not earlier. The teacher said Friday is fine."),
    ("Aidana", "Okay. So we agree: we submit the Big Data report on Friday."),
    ("Erlan", "Agreed."),
    ("Aidana", "Dana, can you write the conclusion by Thursday evening?"),
    ("Dana", "Yes, I will write the conclusion by Thursday evening."),
    ("Aidana", "Second item, the NLP lab. The code works, but it is not on GitHub yet."),
    ("Erlan", "I will check the code and push it to GitHub by Wednesday."),
    ("Aidana", "Good. Someone should also ask the teacher about the report format."),
    ("Dana", "Yes, someone should ask."),
    ("Aidana", "Third item, the presentation. Should it be ten slides or fifteen?"),
    ("Erlan", "I think ten is enough."),
    ("Dana", "I would prefer fifteen, we have a lot of charts."),
    ("Aidana", "Let's not decide now. We will ask the teacher next week."),
    ("Aidana", "Okay, that's all for today. Thank you everyone."),
]


def main() -> None:
    if not shutil.which("say"):
        raise SystemExit("This script needs macOS (the `say` command).")
    out = Path(__file__).resolve().parent / "test_meeting_tts.m4a"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        silence = tmp / "silence.wav"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                        "anullsrc=r=16000:cl=mono", "-t", "0.6", str(silence)], check=True)
        parts = []
        for i, (who, text) in enumerate(SCRIPT):
            aiff, wav = tmp / f"{i}.aiff", tmp / f"{i}.wav"
            subprocess.run(["say", "-v", VOICES[who], "-o", str(aiff), text], check=True)
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(aiff),
                            "-ar", "16000", "-ac", "1", str(wav)], check=True)
            parts += [wav, silence]
        listing = tmp / "list.txt"
        listing.write_text("".join(f"file '{p}'\n" for p in parts))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                        "-i", str(listing), "-c:a", "aac", "-b:a", "96k", str(out)], check=True)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
