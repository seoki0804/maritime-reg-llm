"""Pick the version of each law file in force on a date.

Each legalize-kr version carries 공포일자 (promulgation) and 시행일자 (entry into force). The
version in force on a date is the latest-promulgated one whose 시행일자 is on or before it.

Two cases this rule gets wrong are counted, not fixed (``overlaps``):
- an amendment promulgated earlier but entering into force later than a newer one: the newer
  file text already contains the earlier amendment, which is not yet in force;
- 부칙 that delays only some articles ("다만, 제101조제3항은 공포 후 1년이 ..."): the whole file
  is treated as in force from 시행일자.
"""

import re
from collections.abc import Iterable


def in_force(versions: Iterable[dict], date: str) -> dict | None:
    """The version in force on ``date`` (YYYY-MM-DD), or None if the file did not exist yet.

    ``versions`` are manifest rows with ``promulgated`` and ``effective`` dates.
    """
    live = [v for v in versions if v["effective"] <= date]
    return max(live, key=lambda v: (v["promulgated"], v["effective"])) if live else None


def overlaps(versions: Iterable[dict]) -> list[tuple[dict, dict]]:
    """Pairs (earlier, later) by promulgation where the earlier one enters into force later."""
    vs = sorted(versions, key=lambda v: v["promulgated"])
    return [
        (a, b)
        for i, a in enumerate(vs)
        for b in vs[i + 1 :]
        if a["effective"] > b["effective"] and b["promulgated"] > a["promulgated"]
    ]


PARTIAL = re.compile(r"제1조\s*\(시행일\)[^\n]*다만")


def has_partial_start(supplement: str) -> bool:
    """True if the newest 부칙 delays some articles. legalize-kr lists 부칙 oldest first, each
    starting with a line like ``부칙 <제19573호,2023.7.25>``, so the last block is the newest."""
    blocks = re.split(r"\n(?=부칙\s*[(<])", supplement.strip())
    return bool(blocks) and bool(PARTIAL.search(blocks[-1]))
