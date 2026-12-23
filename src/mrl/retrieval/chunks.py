"""Retrieval chunks: one per article, long articles split at paragraph marks (①, ②, ...).

Each chunk starts with a header (law, article number and title, chapter and section) so that a
chunk cut out of a long article still says where it comes from.
"""

import re

# Amendment notes such as <개정 2016.12.2>, <신설 2020.2.18> and the date after 삭제 <2014.11.19>.
AMEND_NOTE = re.compile(r"\s*<(?:개정|신설|전문개정|본조신설|제목개정|타법개정)?\s*[\d.,\s]+>")
IMAGE = re.compile(r"<img[^>]*>.*?</img>|<img[^>]*/?>", re.S)
BOLD = re.compile(r"\*\*")
# A paragraph starts at a circled number at the start of a line.
PARAGRAPH = re.compile(r"(?m)^(?=\*{0,2}[①-⑳])")


def clean(text: str) -> str:
    """Article text for indexing: amendment notes, images and bold marks removed."""
    text = IMAGE.sub("", text)
    text = AMEND_NOTE.sub("", text)
    text = BOLD.sub("", text)
    return re.sub(r"[ \t]+\n", "\n", text).strip()


def header(row: dict) -> str:
    title = f"({row['title']})" if row.get("title") else ""
    # chapter headings carry amendment notes too ("제1장 총칙 <개정 2009.2.6>")
    place = " ".join(clean(p) for p in (row.get("chapter"), row.get("section")) if p)
    head = f"「{row['law']}」 {row['number']}{title}"
    return f"{head}\n{place}" if place else head


def split_paragraphs(text: str, max_chars: int) -> list[str]:
    """Group consecutive paragraphs into pieces of at most max_chars (a single longer
    paragraph stays whole). Text before the first paragraph mark stays with the first piece."""
    parts = [p.strip() for p in PARAGRAPH.split(text) if p.strip()]
    pieces: list[str] = []
    current = ""
    for part in parts:
        if current and len(current) + 1 + len(part) > max_chars:
            pieces.append(current)
            current = part
        else:
            current = f"{current}\n{part}" if current else part
    if current:
        pieces.append(current)
    return pieces


def make_chunks(rows: list[dict], max_chars: int = 1200) -> list[dict]:
    """Chunks for the given article rows (from data/corpus/articles_<date>.jsonl)."""
    chunks = []
    for row in rows:
        body = clean(row["text"])
        pieces = [body] if len(body) <= max_chars else split_paragraphs(body, max_chars)
        for i, piece in enumerate(pieces):
            chunks.append(
                {
                    "id": row["id"] if len(pieces) == 1 else f"{row['id']}#{i}",
                    "article_id": row["id"],
                    "ref": row["ref"],
                    "domain": row["domain"],
                    "law": row["law"],
                    "kind": row["kind"],
                    "number": row["number"],
                    "text": f"{header(row)}\n{piece}",
                }
            )
    return chunks
