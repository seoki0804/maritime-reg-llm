"""Question sets for the router comparison.

Every question is a dict with ``id``, ``set``, ``text`` (what the router sees) and ``label``
(a domain, or None for out of scope):

- train: synthetic train questions, labeled with the domain of the article they came from.
- synth_dev: synthetic dev questions, labeled the same way.
- exam_dev: exam law questions of the dev sessions that mrl.router.labels.exam_domain labels.
- oos_dev, oos_test: exam questions from subjects with no law in them (항해, 기관, 영어) of the
  dev and the test sessions, out of scope. Exam questions are evaluated on, never trained on.

A question that names its law is routed by the name alone, and a user often does not know the
law. ``masked`` copies replace law names (and the COLREG title) with a neutral word.
"""

import json
import re
from functools import cache
from pathlib import Path

from mrl.exams.sets import COLREG, DEV_SESSIONS
from mrl.router.labels import exam_domain, law_patterns

OOS_SUBJECTS = ("항해", "기관", "기관1", "기관2", "기관3", "영어")
BRACKETED = re.compile(r"「[^」]*」")
LAW_TITLE = re.compile(r"(법|법률|령|규칙|협약)$")


@cache
def _law_names(laws_file: str = "conf/laws.yaml") -> re.Pattern:
    return re.compile("|".join(p.pattern for p, _ in law_patterns(laws_file)))


def mask_laws(text: str, laws_file: str = "conf/laws.yaml") -> str:
    """「선원법 시행령」 -> 관련 법령, a bare 선원법 -> 관련 법, the COLREG title -> 관련 규칙.
    Any bracketed title ending like a law is masked too, so old names (「해사안전법」) go."""
    names = _law_names(laws_file)

    def bracketed(m: re.Match) -> str:
        inner = m.group(0)
        title = inner[1:-1].strip()
        if names.search(inner) or COLREG.search(inner) or LAW_TITLE.search(title):
            return "관련 법령"
        return inner

    text = BRACKETED.sub(bracketed, text)
    text = names.sub("관련 법", text)
    return COLREG.sub("관련 규칙", text)


def with_choices(question: str, choices: list[str] | None) -> str:
    return question + ("\n" + "\n".join(choices) if choices else "")


def _read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def load_sets(
    qa_dir: Path = Path("data/qa"), exam_dir: Path = Path("data/exams")
) -> dict[str, list[dict]]:
    sets: dict[str, list[dict]] = {}
    for split, name in (("train", "train"), ("dev", "synth_dev")):
        sets[name] = [
            {
                "id": it["id"],
                "set": name,
                "text": with_choices(it["question"], it["choices"]),
                "label": it["domain"],
            }
            for it in _read(qa_dir / f"{split}.jsonl")
        ]
    sets["exam_dev"] = [
        {
            "id": it["id"],
            "set": "exam_dev",
            "text": with_choices(it["question"], it["choices"]),
            "label": label,
            "category": it["category"],
        }
        for it in _read(exam_dir / "law_dev.jsonl")
        if (label := exam_domain(it))
    ]
    exam = _read(exam_dir / "questions_2025.jsonl")
    for name, dev in (("oos_dev", True), ("oos_test", False)):
        sets[name] = [
            {
                "id": r["id"],
                "set": name,
                "text": with_choices(r["stem"], r["choices"]),
                "label": None,
                "subject": r["subject"],
            }
            for r in exam
            if (r["session"] in DEV_SESSIONS) == dev
            and r["subject"] in OOS_SUBJECTS
            and not r["has_figure"]
        ]
    for name in ("synth_dev", "exam_dev"):
        sets[f"{name}_masked"] = [
            {**q, "set": f"{name}_masked", "text": mask_laws(q["text"])} for q in sets[name]
        ]
    return sets
