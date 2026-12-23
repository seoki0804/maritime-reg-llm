"""Law-subject exam sets for development and testing.

2025 is the only year at hand, so its four sessions are split in time: sessions 1-2 for
development (model, prompt and retriever choices) and 3-4 for the final test. A question asked
again in a later session is kept only at its first session (see mrl.exams.parse), so the test set
holds no question already seen in development. Questions that need a figure are dropped.

    python -m mrl.exams.sets
"""

import json
import re
from collections import Counter
from pathlib import Path

DEV_SESSIONS = {1, 2}
COLREG = re.compile(r"국제\s*해상\s*충돌\s*(?:방지|예방)?\s*규칙")


def category(stem: str) -> str:
    """COLREG questions are told apart: the convention itself is not in the corpus, only its
    transposition in 해상교통안전법."""
    return "colreg" if COLREG.search(stem) else "korean_law"


def make_sets(rows: list[dict]) -> dict[str, list[dict]]:
    sets: dict[str, list[dict]] = {"dev": [], "test": []}
    for r in rows:
        if r["subject"] != "법규" or r["has_figure"]:
            continue
        item = {
            "id": r["id"],
            "date": r["date"],
            "session": r["session"],
            "question": r["stem"],
            "choices": r["choices"],
            "answer_index": r["answer_index"],
            "category": category(r["stem"]),
            "grades": sorted({w["grade"] for w in r["seen_in"]}),
        }
        sets["dev" if r["session"] in DEV_SESSIONS else "test"].append(item)
    return sets


def main(src: Path = Path("data/exams/questions_2025.jsonl"), out: Path = Path("data/exams")):
    with src.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    sets = make_sets(rows)
    summary = {}
    for name, items in sets.items():
        with (out / f"law_{name}.jsonl").open("w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        summary[name] = {
            "questions": len(items),
            "by_category": dict(Counter(it["category"] for it in items)),
            "by_session": dict(sorted(Counter(it["session"] for it in items).items())),
            "answer_balance": dict(sorted(Counter(it["answer_index"] for it in items).items())),
        }
    summary["dropped_with_figure"] = sum(r["subject"] == "법규" and r["has_figure"] for r in rows)
    path = Path("reports/exams/law_sets.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", "utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
