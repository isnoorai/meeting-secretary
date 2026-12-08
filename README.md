# Meeting Secretary Agent

**Mini Task 12, Option 3:** an AI agent that takes **only an audio recording** of a meeting and produces
a speaker-labelled transcript and a formal meeting protocol, with every decision and task tied to the
moment it was said.

```
python secretary.py samples/meeting.m4a
```

Audio in → `transcript.txt` + `protocol.md` out, plus a JSON log of every action.

---

## How it works

```
 meeting.m4a
     │
     ▼
 1. Audio prep (ffmpeg) ──► 16 kHz mono WAV + small MP3
     │
     ├──► 2. Diarization  (pyannote 3.1, local)        who spoke when
     │
     └──► 3. Speech recognition (Whisper large-v3, Groq) what was said + timestamps
                │
                ▼
 4. Merge: each segment → speaker with the most overlap (split if the speaker changes mid-segment)
     │        "[00:01:12] Speaker 2: …"
     ▼
 5. Agent loop (GPT-OSS 120B, Groq, JSON only)
     a. find self-introductions → name speakers        (checked: the name is really in that speaker's line)
     b. draft protocol as JSON                          (validated with Pydantic)
     c. CHECK every item against the transcript:
          - decision / task must cite a real line ID and a quote that is really in that line
          - owner / deadline not found near that line → "not stated"
          - participants are taken from the audio, never from the LLM
     d. problems found → sent back to the LLM to repair (max 2 rounds)
     e. still not grounded → item is removed and logged
     │
     ▼
 transcript.txt · transcript.json · speakers.json · protocol.md · protocol.json · logs/run_*.jsonl
```

The LLM cites **line IDs** (`L012`), not timestamps. The program converts IDs to times, so a timestamp
in the protocol can never be invented.

| Requirement (task sheet) | Where |
|---|---|
| 1. Audio file mp3/wav/m4a only input | `agent/audio.py` |
| 2. Diarization, number of speakers, talk time | `agent/diarize.py`, `merge.speaker_stats` → `speakers.json` |
| 3. Speech recognition with timestamps, kk/ru/en | `agent/transcribe.py` |
| 4. Transcript `[time] Speaker: …`, names from introductions | `agent/merge.py`, `protocol.find_speaker_names` |
| 5. Protocol: title, participants, agenda, discussion, decisions, action items, open questions | `agent/schemas.py`, `agent/protocol.py` |
| 6. Every decision/task tied to a timestamp; nothing not said; "not stated" | `protocol.validate_protocol`, `drop_invalid` |
| 7. One command | `secretary.py` |
| Structured output | Pydantic schemas + JSON mode |
| Logging | `agent/logger.py` → `logs/run_*.jsonl` |
| Security | keys only in `.env` (git-ignored) |

## Setup

1. **Python 3.10–3.12** and **ffmpeg**
   - Windows: `winget install ffmpeg` · macOS: `brew install ffmpeg` · Linux: `sudo apt install ffmpeg`
2. Install:
   ```
   python -m venv .venv
   .venv\Scripts\activate        # Windows   (macOS/Linux: source .venv/bin/activate)
   pip install -r requirements.txt
   ```
3. Keys:
   - Groq API key: https://console.groq.com/keys (free)
   - Hugging Face read token: https://huggingface.co/settings/tokens, then click **Agree** on
     [speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1) and
     [segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0)
   - `copy .env.example .env` (macOS/Linux: `cp`) and paste both values.

## Run

```
python secretary.py samples/meeting.m4a
python secretary.py samples/meeting.m4a --language ru --num-speakers 3
python secretary.py samples/meeting.m4a --reuse     # re-run only the LLM part, reuse saved diarization/ASR
```

Diarization runs on CPU; a 10-minute recording takes a few minutes (faster on a GPU or in Google Colab).

## Tests (offline, no keys)

```
pytest -q
```

The tests use a fake LLM that returns an invented decision, a wrong speaker name, an invented
deadline and an extra participant, and check that the agent removes or corrects all of them.

## Limits

- Whisper picks **one language per file**; meetings that switch between Kazakh and Russian lose accuracy
  in the second language. `--language` forces one.
- Kazakh recognition is clearly weaker than Russian or English.
- Overlapping speech goes to one speaker only; very short replies ("да", "ok") are often given to the
  previous speaker.
- The grounding check proves a quote **was said**, not that the LLM understood it correctly — the
  protocol still needs a human read before it is sent.
- Audio is sent to the Groq API for recognition; diarization stays on your computer.

See [REPORT.md](REPORT.md) for results and answers to the task questions.
