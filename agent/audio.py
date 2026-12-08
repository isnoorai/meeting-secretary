"""Checks the input file and converts it with ffmpeg.

- 16 kHz mono WAV for diarization (pyannote expects this).
- Small 16 kHz mono MP3 for the speech-recognition API (Groq accepts up to 25 MB).
"""
import json
import shutil
import subprocess
from pathlib import Path

from .config import SUPPORTED_EXTENSIONS


def check_input(path: Path) -> None:
    if not path.exists():
        raise SystemExit(f"File not found: {path}")
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise SystemExit(f"Unsupported format {path.suffix}. Use one of: {sorted(SUPPORTED_EXTENSIONS)}")
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg is not installed. See README, section 'Setup'.")


def duration_seconds(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    )
    return float(json.loads(out.stdout)["format"]["duration"])


def _ffmpeg(args: list[str]) -> None:
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args], check=True)


def prepare(path: Path, work_dir: Path) -> tuple[Path, Path]:
    work_dir.mkdir(parents=True, exist_ok=True)
    wav = work_dir / "audio_16k_mono.wav"
    mp3 = work_dir / "audio_for_asr.mp3"
    _ffmpeg(["-i", str(path), "-ac", "1", "-ar", "16000", str(wav)])
    _ffmpeg(["-i", str(path), "-ac", "1", "-ar", "16000", "-b:a", "48k", str(mp3)])
    size_mb = mp3.stat().st_size / 1e6
    if size_mb > 25:
        raise SystemExit(f"Audio is too long for one API call ({size_mb:.1f} MB > 25 MB). Use a recording under ~60 min.")
    return wav, mp3
