"""The agent part: the LLM drafts, the program checks, the LLM repairs, the program decides.

observe  -> read the transcript
decide   -> LLM returns names / protocol as JSON
act      -> validate every item against the transcript; send problems back for repair
log      -> every call, every rejected or changed item goes to the run log

Rules (from the task):
- nothing goes into the protocol that was not said: every decision and action item
  must point to a real line and quote words that are really in that line;
- an owner or deadline that is not in the transcript becomes "not stated".
"""
import re
from difflib import SequenceMatcher

from .schemas import NOT_STATED, Protocol, SpeakerNames

QUOTE_MATCH_THRESHOLD = 0.85   # fuzzy match, allows small ASR/punctuation differences
CONTEXT_LINES = 3              # owner/deadline may be said a few lines around the item

LANG_NAMES = {"kk": "Kazakh", "ru": "Russian", "en": "English",
              "kazakh": "Kazakh", "russian": "Russian", "english": "English"}


# ---------- text helpers ----------

def normalize(text: str) -> str:
    text = text.lower().replace("ё", "е")
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def quote_supported(quote: str, text: str) -> bool:
    q, t = normalize(quote), normalize(text)
    if not q:
        return False
    if q in t:
        return True
    q_tokens, t_tokens = q.split(), t.split()
    n = len(q_tokens)
    if n > len(t_tokens):
        return SequenceMatcher(None, q, t).ratio() >= QUOTE_MATCH_THRESHOLD
    best = 0.0
    for i in range(len(t_tokens) - n + 1):
        window = " ".join(t_tokens[i:i + n])
        best = max(best, SequenceMatcher(None, q, window).ratio())
    return best >= QUOTE_MATCH_THRESHOLD


def transcript_for_llm(lines: list[dict]) -> str:
    return "\n".join(f"{l['id']} {l['time']} {l['speaker']}: {l['text']}" for l in lines)


class Transcript:
    def __init__(self, lines: list[dict]):
        self.lines = lines
        self.by_id = {l["id"]: l for l in lines}
        self.index = {l["id"]: i for i, l in enumerate(lines)}

    def has(self, line_id: str) -> bool:
        return line_id in self.by_id

    def around(self, line_id: str, k: int = CONTEXT_LINES) -> str:
        i = self.index[line_id]
        return " ".join(l["text"] for l in self.lines[max(0, i - k): i + k + 1])

    def line_and_next(self, line_id: str) -> str:
        i = self.index[line_id]
        return " ".join(l["text"] for l in self.lines[i: i + 2])


# ---------- step 1: speaker names ----------

NAMES_PROMPT = """You read a meeting transcript. Find speakers who clearly introduce themselves
(for example "I'm Aidana", "Меня зовут Ерлан", "Менің атым Дана").
Only use names a speaker says about HIMSELF or HERSELF. Do not guess.
Return JSON: {"names": [{"speaker": "Speaker 2", "name": "Aidana", "line_id": "L004"}]}
If nobody introduces themselves, return {"names": []}."""


def find_speaker_names(lines: list[dict], llm, logger) -> dict[str, str]:
    tr = Transcript(lines)
    result, _ = llm.chat_json(
        [{"role": "system", "content": NAMES_PROMPT},
         {"role": "user", "content": transcript_for_llm(lines)}],
        SpeakerNames, step="speaker_names",
    )
    accepted: dict[str, str] = {}
    for item in result.names:
        reason = None
        if not tr.has(item.line_id):
            reason = "line does not exist"
        elif tr.by_id[item.line_id]["speaker"] != item.speaker:
            reason = "that line was said by another speaker"
        elif not name_in_line(item.name, tr.by_id[item.line_id]["text"]):
            reason = "name is not in that line"
        elif item.speaker in accepted:
            reason = "speaker already has a name"
        if reason:
            logger.log("speaker_name_rejected", speaker=item.speaker, name=item.name,
                       line_id=item.line_id, reason=reason)
        else:
            accepted[item.speaker] = item.name.strip()
            logger.log("speaker_named", speaker=item.speaker, name=item.name, line_id=item.line_id)
    return accepted


def name_in_line(name: str, text: str) -> bool:
    """Every real word of the name (2+ letters, initials like 'A.' ignored) must be said in the line."""
    words = [w for w in normalize(name).split() if len(w) >= 2]
    line_words = set(normalize(text).split())
    return bool(words) and all(w in line_words for w in words)


def apply_names(lines: list[dict], names: dict[str, str]) -> list[dict]:
    for l in lines:
        l["speaker_label"] = l["speaker"]
        if l["speaker"] in names:
            l["speaker"] = f"{names[l['speaker']]} ({l['speaker']})"
    return lines


# ---------- step 2: protocol ----------

PROTOCOL_PROMPT = """You are a meeting secretary. Write a formal meeting protocol from the transcript.
Each transcript line looks like: L012 [00:01:12] Speaker 2: text

STRICT RULES
1. Use ONLY what was said in the transcript. Do not add facts, names, dates or tasks.
2. Every decision and action item must have the line_id where it was said and a "quote":
   words copied exactly from that line (5-15 words).
3. owner = the person who will do the task, using the speaker name as written in the transcript.
   If it is not clear who, write "not stated".
4. deadline = the deadline in the words used in the meeting ("by Friday", "до 10 декабря").
   If no deadline was said, write "not stated". Do not invent dates.
5. A decision is something the group agreed on. A wish or a proposal without agreement is not a decision;
   an unresolved issue goes to open_questions.
6. title: a short formal title naming what the meeting was about (never empty).
7. discussion: a SHORT SUMMARY in your own words (2-4 sentences) of what was said on that item.
   Do not copy the transcript.
8. List each task only once, even if it is repeated or confirmed in several lines
   (use the line where it was first assigned).
9. open_questions: only real issues the group left unresolved. Not clarifying questions,
   rhetorical questions or a speaker searching for a word ("как это называется?").
10. Write the protocol in {language}.

Return JSON with exactly these keys:
{{"title": str, "language": "kk|ru|en", "participants": [str],
 "agenda": [{{"title": str, "discussion": str, "line_ids": [str]}}],
 "decisions": [{{"text": str, "line_id": str, "quote": str}}],
 "action_items": [{{"task": str, "owner": str, "deadline": str, "line_id": str, "quote": str}}],
 "open_questions": [{{"question": str, "line_id": str}}]}}"""


def validate_protocol(p: Protocol, tr: Transcript, speakers: list[str]) -> tuple[list[str], Protocol, list[dict]]:
    """Returns (problems the LLM must fix, protocol with safe automatic fixes, list of fixes)."""
    problems: list[str] = []
    fixes: list[dict] = []

    for i, d in enumerate(p.decisions):
        if not tr.has(d.line_id):
            problems.append(f"decisions[{i}]: line {d.line_id} does not exist.")
        elif not quote_supported(d.quote, tr.line_and_next(d.line_id)):
            problems.append(f"decisions[{i}]: quote '{d.quote}' is not in line {d.line_id}. "
                            "Copy the exact words or remove the decision if it was not said.")

    speaker_tokens = {normalize(s) for s in speakers} | {normalize(s.split(" (")[0]) for s in speakers}
    speaker_tokens |= {normalize(m) for s in speakers for m in re.findall(r"\((.*?)\)", s)}
    for i, a in enumerate(p.action_items):
        if not tr.has(a.line_id):
            problems.append(f"action_items[{i}]: line {a.line_id} does not exist.")
            continue
        if not quote_supported(a.quote, tr.line_and_next(a.line_id)):
            problems.append(f"action_items[{i}]: quote '{a.quote}' is not in line {a.line_id}. "
                            "Copy the exact words or remove the task if it was not said.")
        context = normalize(tr.around(a.line_id))
        owner = a.owner.strip()
        if owner.lower() != NOT_STATED:
            known = normalize(owner) in speaker_tokens or normalize(owner.split(" (")[0]) in speaker_tokens
            said = normalize(owner.split(" (")[0]) in context
            if not (known or said):
                fixes.append({"item": f"action_items[{i}]", "field": "owner", "was": owner, "now": NOT_STATED})
                a.owner = NOT_STATED
        deadline = a.deadline.strip()
        if deadline.lower() != NOT_STATED:
            tokens = [t for t in normalize(deadline).split() if len(t) >= 3 or t.isdigit()]
            if not tokens or not any(t in context for t in tokens):
                fixes.append({"item": f"action_items[{i}]", "field": "deadline", "was": deadline, "now": NOT_STATED})
                a.deadline = NOT_STATED

    for i, q in enumerate(p.open_questions):
        if not tr.has(q.line_id):
            problems.append(f"open_questions[{i}]: line {q.line_id} does not exist.")

    for item in p.agenda:
        good = [x for x in item.line_ids if tr.has(x)]
        if len(good) != len(item.line_ids):
            fixes.append({"item": f"agenda '{item.title}'", "field": "line_ids",
                          "was": item.line_ids, "now": good})
            item.line_ids = good

    return problems, p, fixes


def drop_invalid(p: Protocol, tr: Transcript) -> tuple[Protocol, list[dict]]:
    """Last resort after the repair rounds: remove items that are still not grounded."""
    dropped = []
    keep_d = []
    for d in p.decisions:
        if tr.has(d.line_id) and quote_supported(d.quote, tr.line_and_next(d.line_id)):
            keep_d.append(d)
        else:
            dropped.append({"type": "decision", "text": d.text, "line_id": d.line_id, "quote": d.quote})
    keep_a = []
    for a in p.action_items:
        if tr.has(a.line_id) and quote_supported(a.quote, tr.line_and_next(a.line_id)):
            keep_a.append(a)
        else:
            dropped.append({"type": "action_item", "text": a.task, "line_id": a.line_id, "quote": a.quote})
    keep_q = [q for q in p.open_questions if tr.has(q.line_id)]
    dropped += [{"type": "open_question", "text": q.question, "line_id": q.line_id}
                for q in p.open_questions if not tr.has(q.line_id)]
    p.decisions, p.action_items, p.open_questions = keep_d, keep_a, keep_q
    return p, dropped


def make_protocol(lines: list[dict], llm, logger, language: str | None, max_rounds: int) -> dict:
    tr = Transcript(lines)
    speakers = sorted({l["speaker"] for l in lines})
    lang_name = LANG_NAMES.get((language or "").lower(), "the main language of the meeting")

    messages = [
        {"role": "system", "content": PROTOCOL_PROMPT.format(language=lang_name)},
        {"role": "user", "content": transcript_for_llm(lines)},
    ]
    all_fixes: list[dict] = []
    protocol, raw = llm.chat_json(messages, Protocol, step="protocol_draft")

    for round_no in range(max_rounds + 1):
        problems, protocol, fixes = validate_protocol(protocol, tr, speakers)
        all_fixes += fixes
        for f in fixes:
            logger.log("auto_fix", round=round_no, **f)
        logger.log("validation", round=round_no, problems=len(problems), details=problems)
        if not problems:
            break
        if round_no == max_rounds:
            break
        messages += [
            {"role": "assistant", "content": raw},
            {"role": "user", "content": "The checker found these problems:\n- " + "\n- ".join(problems)
             + "\nReturn the full corrected JSON. Remove any item that was not really said."},
        ]
        protocol, raw = llm.chat_json(messages, Protocol, step=f"protocol_repair_{round_no + 1}")

    protocol, dropped = drop_invalid(protocol, tr)
    for d in dropped:
        logger.log("item_dropped_not_grounded", **d)

    # The same task said twice ("can you do X?" / "yes, I will do X") is kept once.
    seen, unique = set(), []
    for a in protocol.action_items:
        key = normalize(a.task)
        if key in seen:
            logger.log("duplicate_task_removed", task=a.task, line_id=a.line_id)
            continue
        seen.add(key)
        unique.append(a)
    protocol.action_items = unique
    if not protocol.title.strip():
        protocol.title = "Meeting protocol"
        logger.log("auto_fix", field="title", was="", now=protocol.title)

    # Participants come from the audio, not from the LLM: it cannot add or lose a person.
    llm_participants = protocol.participants
    protocol.participants = speakers
    if sorted(llm_participants) != speakers:
        logger.log("participants_replaced", llm_said=llm_participants, from_audio=speakers)

    out = protocol.model_dump()
    for key in ("decisions", "action_items", "open_questions"):
        for item in out[key]:
            item["time"] = tr.by_id[item["line_id"]]["time"]
    for item in out["agenda"]:
        item["times"] = [tr.by_id[x]["time"] for x in item["line_ids"]]
    out["checks"] = {"auto_fixes": all_fixes, "dropped_items": dropped}
    return out
