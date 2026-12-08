"""Offline tests: no API key, no GPU. The LLM is replaced by a fake that returns fixed JSON,
including one invented decision, to show the checker removes it."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.diarize import rename_speakers
from agent.logger import RunLogger
from agent.merge import build_transcript, format_ts, speaker_stats
from agent.protocol import apply_names, find_speaker_names, make_protocol, quote_supported
from agent.render import protocol_markdown

TURNS = rename_speakers([
    {"start": 0.0, "end": 6.0, "label": "SPEAKER_01"},
    {"start": 6.2, "end": 12.0, "label": "SPEAKER_00"},
    {"start": 12.1, "end": 20.0, "label": "SPEAKER_02"},
    {"start": 20.1, "end": 30.0, "label": "SPEAKER_01"},
])

ASR = {
    "language": "english",
    "segments": [
        {"start": 0.0, "end": 5.8, "text": "Hi everyone, I'm Aidana, let's start the meeting."},
        {"start": 6.3, "end": 11.9, "text": "Hello, my name is Rauza. First item is the Big Data report."},
        {"start": 12.2, "end": 19.8, "text": "I'm Erlan. I think we should present on Thursday."},
        {"start": 20.2, "end": 29.9, "text": "Okay, we agreed to present on Thursday. Rauza will make the slides by Wednesday."},
    ],
    "words": [],
}


class FakeLLM:
    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = 0

    def chat_json(self, messages, schema, step):
        self.calls += 1
        raw = json.dumps(self.answers.pop(0))
        return schema.model_validate_json(raw), raw


def test_format_ts():
    assert format_ts(72.4) == "[00:01:12]"
    assert format_ts(3725) == "[01:02:05]"


def test_rename_in_order_of_appearance():
    assert [t["speaker"] for t in TURNS] == ["Speaker 1", "Speaker 2", "Speaker 3", "Speaker 1"]


def test_transcript_and_stats():
    lines = build_transcript(ASR, TURNS)
    assert [l["speaker"] for l in lines] == ["Speaker 1", "Speaker 2", "Speaker 3", "Speaker 1"]
    assert lines[3]["time"] == "[00:00:20]" and lines[0]["id"] == "L001"
    stats = speaker_stats(TURNS)
    assert stats["num_speakers"] == 3
    assert stats["speakers"][0]["speaker"] == "Speaker 1"


def test_split_when_speaker_changes_inside_segment():
    turns = [{"start": 0, "end": 3, "speaker": "Speaker 1"}, {"start": 3, "end": 6, "speaker": "Speaker 2"}]
    asr = {"segments": [{"start": 0, "end": 6, "text": "are you ready yes I am ready"}],
           "words": [{"start": 0.0, "end": 0.8, "word": "are"}, {"start": 0.8, "end": 1.6, "word": "you"},
                     {"start": 1.6, "end": 2.6, "word": "ready"}, {"start": 3.2, "end": 3.8, "word": "yes"},
                     {"start": 3.8, "end": 4.3, "word": "I"}, {"start": 4.3, "end": 4.9, "word": "am"},
                     {"start": 4.9, "end": 5.8, "word": "ready"}]}
    lines = build_transcript(asr, turns)
    assert [(l["speaker"], l["text"]) for l in lines] == [("Speaker 1", "are you ready"),
                                                           ("Speaker 2", "yes I am ready")]


def test_name_check_ignores_initials_and_rejects_merged_names():
    from agent.protocol import name_in_line
    assert name_in_line("Aidana", "Hi everyone, I'm Aidana, let's start.")
    assert not name_in_line("A. Dana", "Hi everyone, I'm Aidana, let's start.")
    assert not name_in_line("A.", "Hi everyone, I'm Aidana.")


def test_quote_matching():
    assert quote_supported("we agreed to present on thursday", "Okay, we agreed to present on Thursday.")
    assert quote_supported("договорились сдать в пятницу", "Ну всё, договорились сдать в пятницу!")
    assert not quote_supported("we will hire two people", "Okay, we agreed to present on Thursday.")


def test_full_agent_loop_removes_invented_items(tmp_path):
    logger = RunLogger(tmp_path)
    lines = build_transcript(ASR, TURNS)
    names_answer = {"names": [
        {"speaker": "Speaker 1", "name": "Aidana", "line_id": "L001"},
        {"speaker": "Speaker 2", "name": "Rauza", "line_id": "L002"},
        {"speaker": "Speaker 3", "name": "Erlan", "line_id": "L003"},
        {"speaker": "Speaker 3", "name": "Bolat", "line_id": "L004"},   # wrong: not his line
    ]}
    draft = {
        "title": "Big Data project meeting", "language": "en",
        "participants": ["Aidana", "Rauza", "Erlan", "Professor"],          # invented participant
        "agenda": [{"title": "Big Data report", "discussion": "The team chose a date.", "line_ids": ["L002", "L099"]}],
        "decisions": [
            {"text": "Present on Thursday", "line_id": "L004", "quote": "we agreed to present on Thursday"},
            {"text": "Hire a designer", "line_id": "L003", "quote": "we will hire a designer"},  # invented
        ],
        "action_items": [
            {"task": "Make the slides", "owner": "Rauza", "deadline": "by Wednesday",
             "line_id": "L004", "quote": "Rauza will make the slides by Wednesday"},
            {"task": "Make the slides", "owner": "Rauza", "deadline": "by Wednesday",
             "line_id": "L004", "quote": "Rauza will make the slides by Wednesday"},   # duplicate
            {"task": "Book a room", "owner": "Erlan", "deadline": "December 10",              # deadline invented
             "line_id": "L003", "quote": "we should present on Thursday"},
        ],
        "open_questions": [],
    }
    # The fake LLM "repairs" badly twice (returns the same draft), so the checker must drop the item itself.
    llm = FakeLLM([names_answer, draft, draft, draft])

    names = find_speaker_names(lines, llm, logger)
    assert names == {"Speaker 1": "Aidana", "Speaker 2": "Rauza", "Speaker 3": "Erlan"}
    lines = apply_names(lines, names)

    p = make_protocol(lines, llm, logger, "en", max_rounds=2)
    assert [d["text"] for d in p["decisions"]] == ["Present on Thursday"]
    assert p["decisions"][0]["time"] == "[00:00:20]"
    assert p["action_items"][0]["owner"] == "Rauza" and p["action_items"][0]["deadline"] == "by Wednesday"
    assert len(p["action_items"]) == 2           # duplicate removed
    assert p["action_items"][1]["deadline"] == "not stated"
    assert "Professor" not in p["participants"]
    assert p["agenda"][0]["line_ids"] == ["L002"]
    assert len(p["checks"]["dropped_items"]) == 1
    assert llm.calls == 4  # names + draft + 2 repair rounds

    md = protocol_markdown(p, speaker_stats(TURNS), "test.m4a")
    assert "Present on Thursday" in md and "Hire a designer" not in md

    log = [json.loads(x) for x in logger.path.read_text(encoding="utf-8").splitlines()]
    events = {r["event"] for r in log}
    assert {"speaker_name_rejected", "auto_fix", "item_dropped_not_grounded", "participants_replaced"} <= events
