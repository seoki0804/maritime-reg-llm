"""Domain labels and the simplest router.

Exam questions carry no domain, so the reference label comes from the question: COLREG
questions are navigation (해상교통안전법 holds the rules of the road in the corpus), and a
question naming exactly one corpus law takes that law's domain. Other questions get no label.
Synthetic questions have the domain of the article they were written from.

The retrieval vote routes a question to the most common domain among its top retrieved chunks.
"""

import re
from collections import Counter
from functools import cache
from pathlib import Path

import yaml

DOMAINS = ("navigation", "ship_safety", "environment", "seafarers", "shipping_port")


@cache
def law_patterns(laws_file: str = "conf/laws.yaml") -> tuple[tuple[re.Pattern, str], ...]:
    """Law-name patterns with their domain, longest name first, spaces optional."""
    domains = yaml.safe_load(Path(laws_file).read_text(encoding="utf-8"))["domains"]
    law_domain = {law: d for d, laws in domains.items() for law in laws}
    names = sorted(law_domain, key=len, reverse=True)
    return tuple(
        (re.compile(r"\s*".join(map(re.escape, n.replace(" ", "")))), law_domain[n]) for n in names
    )


def exam_domain(item: dict, laws_file: str = "conf/laws.yaml") -> str | None:
    if item.get("category") == "colreg":
        return "navigation"
    found = {d for pattern, d in law_patterns(laws_file) if pattern.search(item["question"])}
    return found.pop() if len(found) == 1 else None


def vote(chunk_ids: list[str], domain_of: dict[str, str], k: int = 3) -> str:
    """Most common domain among the top k chunks; ties go to the better-ranked chunk."""
    top = [domain_of[c] for c in chunk_ids[:k]]
    counts = Counter(top)
    best = max(counts.values())
    return next(d for d in top if counts[d] == best)


LETTERS = "ABCDEF"
DOMAIN_KO = {
    "navigation": "항법",
    "ship_safety": "선박안전",
    "environment": "해양환경",
    "seafarers": "선원",
    "shipping_port": "해운항만",
}


def router_prompt(text: str, laws_file: str = "conf/laws.yaml") -> str:
    domains = yaml.safe_load(Path(laws_file).read_text(encoding="utf-8"))["domains"]
    laws = {d: list(v) for d, v in domains.items()}
    laws["navigation"].append("국제해상충돌방지규칙")
    lines = [f"{LETTERS[i]}. {DOMAIN_KO[d]}: {', '.join(laws[d])}" for i, d in enumerate(DOMAINS)]
    lines.append("F. 해사 법령과 관계없는 질문")
    return (
        "다음 질문이 어느 분야의 해사 법령을 묻는지 고르고 기호(A, B, C, D, E, F)만 답하라.\n\n"
        + "\n".join(lines)
        + f"\n\n[질문]\n{text}"
    )
