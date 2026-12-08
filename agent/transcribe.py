"""Speech recognition with timestamps (Whisper large-v3 through the Groq API).

Whisper supports Kazakh (kk), Russian (ru) and English (en). If no language is
given, Whisper detects it from the first 30 seconds, for the whole file.
"""
from pathlib import Path


def _get(obj, key, default=None):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def transcribe(mp3_path: Path, client, model: str, language: str | None = None) -> dict:
    params = {
        "model": model,
        "response_format": "verbose_json",
        "timestamp_granularities": ["segment", "word"],
        "temperature": 0.0,
    }
    if language:
        params["language"] = language
    with mp3_path.open("rb") as f:
        resp = client.audio.transcriptions.create(file=(mp3_path.name, f.read()), **params)

    segments = [
        {"start": float(_get(s, "start")), "end": float(_get(s, "end")), "text": str(_get(s, "text")).strip()}
        for s in (_get(resp, "segments") or [])
        if str(_get(s, "text", "")).strip()
    ]
    words = [
        {"start": float(_get(w, "start")), "end": float(_get(w, "end")), "word": str(_get(w, "word")).strip()}
        for w in (_get(resp, "words") or [])
    ]
    return {"language": _get(resp, "language"), "segments": segments, "words": words}
