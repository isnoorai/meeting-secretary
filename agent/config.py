"""Settings are read from environment variables (or a local .env file).
No keys or tokens are ever written in the code."""
import os

from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
HF_TOKEN = os.getenv("HF_TOKEN")

LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
ASR_MODEL = os.getenv("ASR_MODEL", "whisper-large-v3")
DIARIZATION_MODEL = os.getenv("DIARIZATION_MODEL", "pyannote/speaker-diarization-3.1")

# How many times the agent may ask the LLM to repair a protocol that failed validation.
MAX_REPAIR_ROUNDS = int(os.getenv("MAX_REPAIR_ROUNDS", "2"))

SUPPORTED_EXTENSIONS = {".mp3", ".wav", ".m4a"}
SUPPORTED_LANGUAGES = {"kk", "ru", "en"}


def require(name: str, value: str | None) -> str:
    if not value:
        raise SystemExit(
            f"Missing {name}. Copy .env.example to .env and fill it in "
            f"(see README, section 'Setup')."
        )
    return value
