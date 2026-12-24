"""Rule-based checks on teacher output. Each check returns a reason string when an item fails,
so the drop counts per reason can be reported."""

import json
import re
from difflib import SequenceMatcher

TYPES = {"short", "scenario", "mcq"}
# Questions must stand alone: no pointing at "the article above".
DEICTIC = re.compile(
    r"(이|위|본|해당|제시된|주어진)\s?(조문|규정|조항|법조문)"
    r"|(이|위|본|해당)\s?조(?=[에의는은을를\s,.?]|$)"
)
NUMBER = re.compile(r"\d+(?:\.\d+)?")
# Users do not know article numbers, and a number in the question gives retrieval away.
ARTICLE_NO = re.compile(r"제\s?\d+\s?조")
# a freshness question must not say that it asks about an amendment
CHANGE_HINT = re.compile(r"개정|바뀐|신규로|새로\s?(?:추가|생긴|신설)")
BARE_LABEL = re.compile(r"^\(?[A-Da-d①-④1-4가-라]\)?[.)]?$")
SPACE = re.compile(r"\s+")
ELLIPSIS = re.compile(r"\.{2,}|…|⋯")


def parse_items(raw: str) -> list[dict] | None:
    """The items list from a teacher reply, tolerating code fences and text around the JSON."""
    raw = raw.strip()
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(raw[start : end + 1])
    except json.JSONDecodeError:
        return None
    items = data.get("items") if isinstance(data, dict) else None
    return items if isinstance(items, list) else None


def _norm(text: str) -> str:
    return SPACE.sub("", text.replace("**", ""))


def _span_in(ev: str, src: str, min_ratio: float) -> bool:
    if ev in src:
        return True
    match = SequenceMatcher(None, src, ev, autojunk=False).find_longest_match(
        0, len(src), 0, len(ev)
    )
    return match.size / len(ev) >= min_ratio


def evidence_in(evidence: str, source: str, min_ratio: float = 0.9) -> bool:
    """The evidence is a (near-)verbatim span of the source article, or several such spans
    joined by an ellipsis ("① ... 다음 각 호와 같다. ... 3. ...")."""
    ev, src = _norm(evidence), _norm(source)
    if not ev:
        return False
    if _span_in(ev, src, min_ratio):
        return True
    parts = [p for p in ELLIPSIS.split(ev) if len(p) >= 8]
    return len(parts) > 1 and all(_span_in(p, src, min_ratio) for p in parts)


def numbers_in(text: str, source: str) -> bool:
    """Every number in the text also appears in the source."""
    return set(NUMBER.findall(text)) <= set(NUMBER.findall(source))


def check(item: dict, chunk_text: str) -> str | None:
    """None if the item passes, otherwise the first failed rule."""
    if not isinstance(item, dict) or item.get("type") not in TYPES:
        return "bad_type"
    q, a, ev = item.get("question"), item.get("answer"), item.get("evidence")
    if not all(isinstance(x, str) and x.strip() for x in (q, a, ev)):
        return "missing_field"
    if DEICTIC.search(q):
        return "deictic_question"
    if ARTICLE_NO.search(q):
        return "article_number_in_question"
    answer_text = a
    if item["type"] == "mcq":
        choices, idx = item.get("choices"), item.get("answer_index")
        if (
            not isinstance(choices, list)
            or len(choices) != 4
            or not all(isinstance(c, str) and c.strip() for c in choices)
            or len({_norm(c) for c in choices}) != 4
            or any(BARE_LABEL.match(c.strip()) for c in choices)
        ):
            return "bad_choices"
        if not isinstance(idx, int) or not 0 <= idx < 4:
            return "bad_answer_index"
        answer_text = f"{a} {choices[idx]}"
    if not evidence_in(ev, chunk_text):
        return "evidence_not_in_article"
    if not numbers_in(answer_text, chunk_text):
        return "number_not_in_article"
    return None


def dedupe_key(question: str) -> str:
    return re.sub(r"[^\w]", "", question)


def check_fresh(item: dict, new_text: str, old_text: str | None) -> str | None:
    """A freshness item must pass the usual checks on the new text, and its evidence must not
    already be in the old text."""
    reason = check(item, new_text)
    if reason:
        return reason
    if CHANGE_HINT.search(item["question"]):
        return "change_hint_in_question"
    if old_text and _norm(item["evidence"]) in _norm(old_text):
        return "evidence_unchanged"
    return None
