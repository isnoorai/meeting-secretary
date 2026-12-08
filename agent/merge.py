"""Combines diarization (who spoke when) with recognition (what was said)
into one transcript where every line has a time and a speaker.

Rule: each recognized segment goes to the speaker whose turns overlap it most.
If the word timestamps show that the speaker changes inside a segment,
the segment is split at that point.
"""

MIN_SPLIT_SECONDS = 0.8  # a speaker part shorter than this is not split off


def format_ts(seconds: float) -> str:
    s = int(round(seconds))
    return f"[{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}]"


def _overlap(a_start, a_end, b_start, b_end) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def speaker_at(start: float, end: float, turns: list[dict]) -> str:
    """Speaker with the largest overlap; if nothing overlaps, the nearest turn."""
    if not turns:
        return "Speaker 1"
    totals: dict[str, float] = {}
    for t in turns:
        ov = _overlap(start, end, t["start"], t["end"])
        if ov > 0:
            totals[t["speaker"]] = totals.get(t["speaker"], 0.0) + ov
    if totals:
        return max(totals, key=totals.get)
    mid = (start + end) / 2
    nearest = min(turns, key=lambda t: min(abs(mid - t["start"]), abs(mid - t["end"])))
    return nearest["speaker"]


def _words_in(seg: dict, words: list[dict]) -> list[dict]:
    return [w for w in words if w["start"] >= seg["start"] - 0.05 and w["end"] <= seg["end"] + 0.05]


def _split_by_words(seg: dict, seg_words: list[dict], turns: list[dict]) -> list[dict] | None:
    """Return several lines if the speaker clearly changes inside the segment, else None."""
    if len(seg_words) < 2:
        return None
    groups: list[dict] = []
    for w in seg_words:
        spk = speaker_at(w["start"], w["end"], turns)
        if groups and groups[-1]["speaker"] == spk:
            groups[-1]["end"] = w["end"]
            groups[-1]["words"].append(w["word"])
        else:
            groups.append({"speaker": spk, "start": w["start"], "end": w["end"], "words": [w["word"]]})
    # Glue very short parts to the previous group: one-word "flips" are usually noise.
    cleaned: list[dict] = []
    for g in groups:
        if cleaned and (g["end"] - g["start"] < MIN_SPLIT_SECONDS):
            cleaned[-1]["end"] = g["end"]
            cleaned[-1]["words"].extend(g["words"])
        elif cleaned and cleaned[-1]["speaker"] == g["speaker"]:
            cleaned[-1]["end"] = g["end"]
            cleaned[-1]["words"].extend(g["words"])
        else:
            cleaned.append(g)
    if len(cleaned) < 2:
        return None
    return [
        {"start": g["start"], "end": g["end"], "speaker": g["speaker"], "text": " ".join(g["words"]).strip()}
        for g in cleaned
    ]


def build_transcript(asr: dict, turns: list[dict]) -> list[dict]:
    lines: list[dict] = []
    words = asr.get("words") or []
    for seg in asr["segments"]:
        split = _split_by_words(seg, _words_in(seg, words), turns) if words else None
        if split:
            lines.extend(split)
        else:
            lines.append({
                "start": seg["start"], "end": seg["end"],
                "speaker": speaker_at(seg["start"], seg["end"], turns),
                "text": seg["text"],
            })
    for i, line in enumerate(lines, start=1):
        line["id"] = f"L{i:03d}"
        line["time"] = format_ts(line["start"])
    return lines


def speaker_stats(turns: list[dict]) -> dict:
    """Number of speakers and how long each one spoke (from diarization)."""
    talk: dict[str, float] = {}
    count: dict[str, int] = {}
    for t in turns:
        talk[t["speaker"]] = talk.get(t["speaker"], 0.0) + (t["end"] - t["start"])
        count[t["speaker"]] = count.get(t["speaker"], 0) + 1
    total = sum(talk.values()) or 1.0
    return {
        "num_speakers": len(talk),
        "speakers": [
            {
                "speaker": s,
                "talk_time_s": round(talk[s], 1),
                "talk_time": format_ts(talk[s]).strip("[]"),
                "share_percent": round(100 * talk[s] / total, 1),
                "turns": count[s],
            }
            for s in sorted(talk, key=talk.get, reverse=True)
        ],
    }
