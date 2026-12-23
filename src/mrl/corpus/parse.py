"""Parse a legalize-kr law file into articles.

A file is YAML front matter (제목, 공포일자, 시행일자, ...) followed by Markdown:
``# 법령명``, ``## 제N장``, ``### 제N절``, ``##### 제N조 (제목)`` and a final ``## 부칙`` section
with the supplementary provisions of every amendment. 부칙 is kept apart from the articles.
"""

import re
from dataclasses import asdict, dataclass

import yaml

ARTICLE = re.compile(r"^#####\s+(제\d+조(?:의\d+)?)\s*(?:\((.*)\))?\s*(.*)$")
CHAPTER = re.compile(r"^##\s+(제\d+장(?:의\d+)?\s*.*)$")
SECTION = re.compile(r"^###\s+(제\d+절(?:의\d+)?\s*.*)$")
SUPPLEMENT = re.compile(r"^##\s+부칙\s*$")


@dataclass
class Article:
    law: str  # title of the file, e.g. 해상교통안전법 시행령
    number: str  # 제70조, 제17조의2
    title: str  # 경계
    chapter: str
    section: str
    text: str
    deleted: bool = False

    @property
    def ref(self) -> str:
        """Citation form: 「해상교통안전법」 제70조."""
        return f"「{self.law}」 {self.number}"

    def to_dict(self) -> dict:
        return {**asdict(self), "ref": self.ref}


def read_front_matter(text: str) -> dict:
    if not text.startswith("---"):
        return {}
    end = text.index("\n---", 3)
    meta = yaml.safe_load(text[3:end]) or {}
    dates = ("공포일자", "시행일자")
    return {k: (str(v) if k in dates and v is not None else v) for k, v in meta.items()}


def _body(text: str) -> str:
    if text.startswith("---"):
        return text[text.index("\n---", 3) + 4 :]
    return text


def _clean(lines: list[str]) -> str:
    out = []
    for ln in lines:
        ln = ln.rstrip().replace("\\.", ".").replace("\\*", "*")
        if ln.strip():
            out.append(ln.strip())
    return "\n".join(out)


def split_supplement(text: str) -> tuple[str, str]:
    """(main text, 부칙 text) of a file body."""
    lines = _body(text).splitlines()
    for i, ln in enumerate(lines):
        if SUPPLEMENT.match(ln):
            return "\n".join(lines[:i]), "\n".join(lines[i + 1 :])
    return "\n".join(lines), ""


def parse_articles(text: str) -> list[Article]:
    meta = read_front_matter(text)
    law = meta.get("제목", "")
    main_text, _ = split_supplement(text)
    arts: list[Article] = []
    chapter = section = ""
    cur: dict | None = None
    buf: list[str] = []

    def flush():
        if cur is not None:
            body = _clean(buf)
            deleted = cur["tail"].startswith("삭제") or (not body and "삭제" in cur["title"])
            arts.append(
                Article(
                    law=law,
                    number=cur["number"],
                    title=cur["title"],
                    chapter=cur["chapter"],
                    section=cur["section"],
                    text=body,
                    deleted=deleted,
                )
            )

    for ln in main_text.splitlines():
        if m := CHAPTER.match(ln):
            flush()
            cur, buf = None, []
            chapter, section = m.group(1).strip(), ""
        elif m := SECTION.match(ln):
            flush()
            cur, buf = None, []
            section = m.group(1).strip()
        elif m := ARTICLE.match(ln):
            flush()
            cur = {
                "number": m.group(1),
                "title": (m.group(2) or "").strip(),
                "tail": (m.group(3) or "").strip(),
                "chapter": chapter,
                "section": section,
            }
            buf = []
        elif cur is not None:
            buf.append(ln)
    flush()
    return arts
