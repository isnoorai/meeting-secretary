# Report — Meeting Secretary Agent

## 1. How the agent works

The agent takes one audio file and runs a fixed pipeline: audio preparation (ffmpeg), speaker
diarization (pyannote 3.1, local), speech recognition with timestamps (Whisper large-v3 via Groq), and
a merge step that gives every recognized segment to the speaker whose turns overlap it most.

The agent part is a loop around the LLM (GPT-OSS 120B via Groq; Groq retired Llama 3.3 70B in August 2026):

1. **Observe:** read the timed, speaker-labelled transcript (each line has an ID like `L012`).
2. **Decide:** the LLM returns the protocol as JSON. Every decision and action item must cite a
   line ID and a short exact quote.
3. **Act / check:** the program validates each item:
   - the line exists and the quote is really in it (fuzzy match ≥ 0.85 to allow punctuation/ASR noise);
   - the owner is a speaker or is named near that line, otherwise **"not stated"**;
   - the deadline words appear near that line, otherwise **"not stated"**;
   - participants come from diarization, not from the LLM;
   - the same task said twice is kept once; an empty title gets a default.
   Problems are sent back to the LLM for repair (up to 2 rounds). Items that are still not grounded are
   **removed**.
4. **Log:** every LLM call, rejected name, automatic fix and removed item is written to `logs/run_*.jsonl`.

Timestamps in the protocol are computed by the program from line IDs, so they cannot be invented.

## 2. Test runs

### 2.1 Synthetic test meeting (pipeline check)

`samples/make_test_meeting.py` builds a 77-second English meeting with three built-in macOS voices
(Aidana = Samantha, Erlan = Daniel, Dana = Fred) from a known script, so every result can be checked
against the truth. Command: `python secretary.py samples/test_meeting_tts.m4a --num-speakers 3`.

| Result | Value |
|---|---|
| Speakers found | 3 (true: 3) |
| Lines with the right speaker | 16 of 19 (84%) |
| Word error rate | 2 / 186 words = **1.1%** |
| Decisions | 1 (submit the report on Friday) — correct |
| Action items | 4: conclusion by Thursday evening, push code by Wednesday, ask about the format (owner "not stated"), ask the teacher next week |
| Open questions | 1 (10 or 15 slides) — correct |
| Items removed by the checker | 0 |

An earlier run with two similar female voices (Samantha and Karen) found **only 2 speakers**: two people were
merged into one. pyannote warned that it found 2 clusters although 3 were requested.

### 2.2 Real recording (3 people)

`samples/ru_interview.m4a`: a real, informal conversation of **2 friends** (one woman, one man) in **Russian**,
75 seconds, recorded on a phone. It was run twice:

| | Run A: `--num-speakers 3` (wrong hint) | Run B: no hint (auto) |
|---|---|---|
| Speakers found | 3 — **one person split into two** | **2 — correct** |
| Talk time | 41% / 30% / 29% | woman 57%, man 43% |
| Lines | 29 | 30 |
| Names | none (nobody introduced themselves — correct) | none |
| Decisions / action items | 0 / 0 | 0 / 0 |
| Open questions | 1 ("Девочка?") | 3 clarifying questions (wrong) → **0 after the prompt fix** (correct) |

Lessons:
- **A wrong `--num-speakers` hint breaks diarization**: forced to find 3 speakers, pyannote split the woman's
  voice into "Speaker 1" and "Speaker 3". Without the hint it found the right number. So the hint should only be
  used when the number of people is known for sure.
- It was a casual talk with **no decisions and no tasks, and the agent invented none** — the best evidence for
  the "no invented facts" rule.
- The LLM listed clarifying questions ("Девочка?", "как это называется?") as open questions. I added a prompt rule
  that open questions must be real unresolved issues, not clarifying or rhetorical questions. Re-running only the
  LLM step (`--reuse`) gave 0 open questions, which is correct for this talk.

## 3. Questions

### Where did diarization go wrong (overlapping speech, short replies, similar voices)?

On the synthetic meeting all three mistakes were **short replies** (under ~2 seconds):

| Time | Said by | Given to | Why |
|---|---|---|---|
| [00:00:11] "Hi, I'm Dana." | Dana | Speaker 2 (Erlan) | 1.5 s turn right after Erlan; too short to build a voice embedding |
| [00:00:33] "Agreed" | Erlan | Speaker 3 (Dana) | one word, 0.6 s |
| [00:00:55] "Yes, someone should ask" | Dana | Speaker 1 (Aidana) | short reply; pyannote also produced 0.03 s micro-turns here |

**Similar voices:** with two similar female voices, two people were merged into one speaker (2 found instead of 3).
**Consequence:** because "Hi, I'm Dana" was given to Erlan, the agent could not name Dana. Its name check
correctly refused to give Erlan a second name, so the speaker stayed "Speaker 3" instead of getting a wrong name.

**Overlapping speech (real recording):** pyannote marked several overlaps — e.g. at 00:00:09 Speaker 2
asks "Девочка?" while Speaker 1 is still talking, and at 00:00:19 and 00:01:02 two people speak at once.
The merge step gives each text segment to only one speaker, so the short overlapping question "Девочка?" was
written as the woman's line. In the auto run the very first word "У" was split off to the man, because his voice
overlapped the start of her sentence. Around 00:00:54–00:00:57 pyannote also produced micro-turns of 0.02–0.4 s that flip
between speakers, which is noise from laughing and quick replies.

### Check one minute of the transcript by hand: how many words were wrong, and in which language?

Synthetic meeting (whole 77 s, English), compared word by word with the script:

| | Count |
|---|---|
| Words in the reference | 186 |
| Substituted | 2 |
| Deleted | 0 |
| Inserted | 0 |
| **WER** | **1.1%** |

Both errors are **Kazakh names in English speech**: "Aidana" → "Adena" (in another run "A. Dana"),
"Erlan" → "Erlen". English words were recognized perfectly; numbers came out as digits ("10", "15").

Real recording (Russian, 00:00:00–00:01:03, checked by ear against the audio):

| | Count |
|---|---|
| Words in the reference | 144 |
| Substituted | 4 |
| Deleted | 0 |
| Inserted | 0 |
| **WER** | **2.8%** |

| Time | Said | Recognised | Type |
|---|---|---|---|
| [00:00:36] | в **плане** отношений | в **фане** отношений | similar-sounding word in fast speech |
| [00:00:36] | много **причин** | много **причины** | wrong word ending (Russian grammar) |
| [00:00:52] | **Армашкой** | **армушкой** | name (nickname) |
| [00:01:02] | подготовка к **ЕНТ** | подготовка к **МТ** | abbreviation; the same word "ЕНТ" was right at 00:00:00 |

Pattern: ordinary Russian words are recognised well; errors are in a **name**, an **abbreviation** and **fast,
casual speech** (word endings, similar sounds). Russian WER (2.8%) is higher than on clear synthetic English (1.1%).

## 4. Limits

- One recognition language per file; code-switching meetings lose accuracy. Kazakh names are misspelled
  even in English speech.
- Short replies and overlapping speech are attributed poorly; similar voices can be merged.
- The grounding check proves a quote was said, not that it was interpreted correctly. Example: for
  "We will ask the teacher next week" the LLM made the chair the owner, although the speaker said "we".
  A person should read the protocol before it is shared.
- The discussion summary is not checked word by word: on the Russian recording the LLM wrote "заплатить сердце"
  instead of the spoken "залатать" (patch up). Decisions and tasks are checked, summaries are not.
- Audio leaves the computer for recognition (Groq API); diarization is local.
