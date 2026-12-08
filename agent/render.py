"""Writes the results: transcript.txt, speakers.json, protocol.json, protocol.md."""
import json
from pathlib import Path

HEADINGS = {
    "en": dict(participants="Participants", agenda="Agenda", discussion="Discussion",
               decisions="Decisions", actions="Action items", task="Task", owner="Owner",
               deadline="Deadline", time="Time", questions="Open questions", none="None.",
               speakers="Speakers and talk time", checks="Agent checks"),
    "ru": dict(participants="Участники", agenda="Повестка", discussion="Обсуждение",
               decisions="Решения", actions="Поручения", task="Задача", owner="Ответственный",
               deadline="Срок", time="Время", questions="Открытые вопросы", none="Нет.",
               speakers="Спикеры и время речи", checks="Проверки агента"),
    "kk": dict(participants="Қатысушылар", agenda="Күн тәртібі", discussion="Талқылау",
               decisions="Шешімдер", actions="Тапсырмалар", task="Тапсырма", owner="Жауапты",
               deadline="Мерзім", time="Уақыт", questions="Ашық сұрақтар", none="Жоқ.",
               speakers="Спикерлер және сөйлеу уақыты", checks="Агент тексерістері"),
}


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def write_transcript(path: Path, lines: list[dict]) -> None:
    path.write_text("\n".join(f"{l['time']} {l['speaker']}: {l['text']}" for l in lines) + "\n", encoding="utf-8")


def protocol_markdown(p: dict, stats: dict, source_name: str) -> str:
    h = HEADINGS.get(p.get("language", "en"), HEADINGS["en"])
    md = [f"# {p['title']}", "", f"_Source: {source_name}_", ""]

    md += [f"## {h['participants']}", ""] + [f"- {x}" for x in p["participants"]] + [""]

    md += [f"## {h['speakers']}", "", f"| Speaker | {h['time']} | % | Turns |", "|---|---|---|---|"]
    md += [f"| {s['speaker']} | {s['talk_time']} | {s['share_percent']} | {s['turns']} |" for s in stats["speakers"]]
    md += [""]

    md += [f"## {h['agenda']}", ""]
    md += [f"{i}. {a['title']}" for i, a in enumerate(p["agenda"], 1)] or [h["none"]]
    md += ["", f"## {h['discussion']}", ""]
    for i, a in enumerate(p["agenda"], 1):
        times = ", ".join(a.get("times", [])[:4])
        md += [f"**{i}. {a['title']}** {times}", "", a["discussion"], ""]

    md += [f"## {h['decisions']}", ""]
    md += [f"{i}. {d['time']} {d['text']}  \n   > {d['quote']}" for i, d in enumerate(p["decisions"], 1)] or [h["none"]]
    md += [""]

    md += [f"## {h['actions']}", ""]
    if p["action_items"]:
        md += [f"| # | {h['task']} | {h['owner']} | {h['deadline']} | {h['time']} |", "|---|---|---|---|---|"]
        md += [f"| {i} | {a['task']} | {a['owner']} | {a['deadline']} | {a['time']} |"
               for i, a in enumerate(p["action_items"], 1)]
    else:
        md += [h["none"]]
    md += [""]

    md += [f"## {h['questions']}", ""]
    md += [f"- {q['time']} {q['question']}" for q in p["open_questions"]] or [h["none"]]
    md += [""]

    checks = p.get("checks", {})
    md += [f"## {h['checks']}", "",
           f"- Auto-fixes (owner/deadline not found in transcript → 'not stated'): {len(checks.get('auto_fixes', []))}",
           f"- Items removed because they were not found in the transcript: {len(checks.get('dropped_items', []))}",
           ""]
    return "\n".join(md)
