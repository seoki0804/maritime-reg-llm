"""Parse the 해기사 regular-exam booklets and the answer key into question rows.

The booklets are downloaded by hand from lems.seaman.or.kr and stay under data/raw/exams (never
committed, evaluation only). One booklet PDF holds the four sessions of a year for one grade;
pages are two columns. The answer key PDF (정답.pdf) lists, per grade and session, the answers of
every subject as 가/나/사/아.

Output: ``data/exams/questions_<year>.jsonl`` (local only) and a summary with counts only in
``reports/exams/summary.json``.

    python -m mrl.exams.parse
"""

import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

MARKS = "㉮㉯㉴㉵"  # the four choice marks, read as 가, 나, 사, 아
LETTERS = "가나사아"
COVER = re.compile(r"(\d{4})년\s*정기\s*제\s*(\d)\s*회\s*해기사\s*시험")
ANSWER_DATE = re.compile(r"(\d{4})\.\s*(\d{1,2})\.\s*(\d{1,2})\.")
SUBJECT = re.compile(r"\[제\s*\d\s*과목\s*:\s*([^\]]+?)\s*\]")
QUESTION = re.compile(r"^(\d{1,2})\.\s*(.*)$")
FOOTER_TOP = 985  # page-number band at the bottom of every page
FIGURE_WORDS = re.compile(r"그림|아래\s*(?:도면|표)|다음\s*(?:도면|표)")


@dataclass
class Question:
    year: int
    session: int
    date: str
    grade: str
    subject: str
    number: int
    stem: str = ""
    choices: list[str] = field(default_factory=lambda: ["", "", "", ""])
    answer_index: int | None = None
    has_figure: bool = False
    source: str = ""
    # (page, column, top, bottom) of every text line, to match figures
    boxes: list = field(default_factory=list, repr=False)

    @property
    def id(self) -> str:
        return f"{self.year}-{self.session}-{self.grade}-{self.subject}-{self.number}"


def split_marks(text: str) -> list[tuple[int | None, str]]:
    """Split a line at choice marks: [(None, text before), (0, choice 가 text), ...]."""
    parts: list[tuple[int | None, str]] = []
    pos = [(m.start(), MARKS.index(m.group())) for m in re.finditer(f"[{MARKS}]", text)]
    head = text[: pos[0][0]] if pos else text
    if head.strip():
        parts.append((None, head.strip()))
    for k, (start, idx) in enumerate(pos):
        end = pos[k + 1][0] if k + 1 < len(pos) else len(text)
        parts.append((idx, text[start + 1 : end].strip()))
    return parts


WRAP = "\u2063"  # marks a line wrap between two Hangul syllables; resolved by respace()


def _join(a: str, b: str) -> str:
    """Join a wrapped line. Between two Hangul syllables the wrap may or may not have been a
    space, so it is marked and decided later."""
    if not a:
        return b
    return a + WRAP + b if re.search(r"[가-힣]$", a) and re.match(r"[가-힣]", b) else f"{a} {b}"


def read_booklet(path: Path) -> list[Question]:
    import pdfplumber

    questions: list[Question] = []
    year = session = 0
    date = grade = subject = ""
    cur: Question | None = None
    field_idx: int | None = None
    figures: dict[tuple[int, int], list[tuple[float, float]]] = defaultdict(list)

    with pdfplumber.open(path) as pdf:
        for p, page in enumerate(pdf.pages):
            full = page.extract_text() or ""
            cover = COVER.search(full)
            if cover:
                year, session = int(cover.group(1)), int(cover.group(2))
                lines = [ln.strip() for ln in full.splitlines() if ln.strip()]
                grade = lines[lines.index(cover.group(0)) + 1].replace(" ", "")
                d = ANSWER_DATE.search(full)
                date = f"{d.group(1)}-{int(d.group(2)):02d}-{int(d.group(3)):02d}" if d else ""
                subject, cur = "", None
                continue
            mid = page.width / 2
            for im in page.images:
                if im["top"] < FOOTER_TOP and im["bottom"] - im["top"] > 10:
                    col = 0 if (im["x0"] + im["x1"]) / 2 < mid else 1
                    figures[(p, col)].append((im["top"], im["bottom"]))
            for col, box in enumerate(
                ((0, 0, mid, page.height), (mid, 0, page.width, page.height))
            ):
                for line in page.crop(box).extract_text_lines():
                    if line["top"] >= FOOTER_TOP:
                        continue
                    text = line["text"].strip()
                    m = SUBJECT.search(text)
                    if m:
                        subject = m.group(1).replace(" ", "")
                        cur, field_idx = None, None
                        text = (text[: m.start()] + text[m.end() :]).strip()
                        if not text:
                            continue
                    if not subject:
                        continue
                    q = QUESTION.match(text)
                    expected = (cur.number + 1) if cur else 1
                    if q and int(q.group(1)) == expected:
                        cur = Question(year, session, date, grade, subject, expected,
                                       source=path.name)  # fmt: skip
                        questions.append(cur)
                        field_idx = None
                        text = q.group(2)
                    if cur is None:
                        continue
                    cur.boxes.append((p, col, line["top"], line["bottom"]))
                    for idx, part in split_marks(text):
                        if idx is not None:
                            field_idx = idx
                        if field_idx is None:
                            cur.stem = _join(cur.stem, part)
                        else:
                            cur.choices[field_idx] = _join(cur.choices[field_idx], part)

    for q in questions:
        regions: dict[tuple[int, int], list[float]] = {}
        for p, col, top, bottom in q.boxes:
            r = regions.setdefault((p, col), [top, bottom])
            r[0], r[1] = min(r[0], top), max(r[1], bottom)
        q.has_figure = bool(FIGURE_WORDS.search(q.stem)) or any(
            ftop < bottom + 5 and fbottom > top
            for key, (top, bottom) in regions.items()
            for ftop, fbottom in figures.get(key, [])
        )
    return questions


def read_answers(path: Path) -> dict[tuple[str, int, str], list[int]]:
    """(grade, session, subject) -> answer indices."""
    import pdfplumber

    with pdfplumber.open(path) as pdf:
        return parse_answer_text("\n".join(pg.extract_text() or "" for pg in pdf.pages))


def parse_answer_text(text: str) -> dict[tuple[str, int, str], list[int]]:
    out: dict[tuple[str, int, str], list[int]] = {}
    grade, session = "", 0
    for line in text.splitlines():
        if m := re.match(r"<(.+?)\s*답안>", line):
            grade = m.group(1).replace(" ", "")
        elif m := re.search(r"제\s*(\d)\s*회", line):
            session = int(m.group(1))
        elif m := re.match(r"^(\S+)\s+([가나사아](?:\s+[가나사아])+)\s*$", line):
            out[(grade, session, m.group(1))] = [LETTERS.index(c) for c in m.group(2).split()]
    return out


class SpacingStats:
    """How often the syllables around a wrap appear joined inside a word versus split by a space,
    counted in the law corpus. Legal terms such as 형상물, 예인선 or 원뿔 stay whole this way,
    where a general spacing model splits them."""

    CONTEXTS = ((2, 2), (2, 1), (1, 2), (1, 1))  # syllables taken (left, right), longest first

    def __init__(self, texts):
        self.joined: Counter = Counter()
        self.split: Counter = Counter()
        for text in texts:
            words = text.split()
            for w in words:
                for n in (2, 3, 4):
                    for i in range(len(w) - n + 1):
                        self.joined[w[i : i + n]] += 1
            for w1, w2 in zip(words, words[1:], strict=False):
                for a, b in self.CONTEXTS:
                    if len(w1) >= a and len(w2) >= b:
                        self.split[w1[-a:] + "|" + w2[:b]] += 1

    def decide(self, left: str, right: str, min_count: int = 3) -> bool | None:
        """True for a space, False for none, None when the corpus has too few examples."""
        for a, b in self.CONTEXTS:
            if len(left) < a or len(right) < b:
                continue
            j = self.joined[left[-a:] + right[:b]]
            sp = self.split[left[-a:] + "|" + right[:b]]
            if j + sp >= min_count:
                return sp > j
        return None


def resolve_wraps(text: str, kiwi, stats: SpacingStats | None = None) -> str:
    """Decide each wrap mark: by corpus counts of the two syllables around it, else by Kiwi's
    spacing model on the words around it. The rest of the text is left as printed."""
    while WRAP in text:
        i = text.index(WRAP)
        word_l = re.search(r"[가-힣]{0,2}$", text[:i]).group()
        word_r = re.match(r"[가-힣]{0,2}", text[i + 1 :]).group()
        decided = stats.decide(word_l, word_r) if stats else None
        if decided is not None:
            text = text[:i] + (" " if decided else "") + text[i + 1 :]
            continue
        left = re.search(r"\S{0,8}$", text[:i]).group()
        right = re.match(r"\S{0,8}", text[i + 1 :].replace(WRAP, "")).group()
        spaced = kiwi.space(left + right, reset_whitespace=True)
        seen, space = 0, False
        for ch in spaced:
            if seen == len(left):
                space = ch == " "
                break
            if ch != " ":
                seen += 1
        text = text[:i] + (" " if space else "") + text[i + 1 :]
    return text


def respace(questions: list[Question], stats: SpacingStats | None) -> None:
    from kiwipiepy import Kiwi

    kiwi = Kiwi()
    for q in questions:
        q.stem = resolve_wraps(q.stem, kiwi, stats)
        q.choices = [resolve_wraps(c, kiwi, stats) for c in q.choices]


def complete(q: Question) -> bool:
    return bool(q.stem) and all(c.strip() for c in q.choices)


def main(
    raw: Path = Path("data/raw/exams"),
    out_dir: Path = Path("data/exams"),
    corpus: Path = Path("data/corpus/articles_2026-12-23.jsonl"),
) -> None:
    answers = read_answers(raw / "정답.pdf")
    booklets = sorted(p for p in raw.rglob("*.pdf") if p.name != "정답.pdf")
    questions = [q for b in booklets for q in read_booklet(b)]
    with corpus.open(encoding="utf-8") as f:
        stats = SpacingStats(json.loads(line)["text"] for line in f)
    respace(questions, stats)
    stats: Counter = Counter()
    for q in questions:
        key = (q.grade, q.session, q.subject)
        if key in answers and q.number <= len(answers[key]):
            q.answer_index = answers[key][q.number - 1]

    by_year: dict[int, list[dict]] = defaultdict(list)
    seen: dict[str, dict] = {}
    for q in questions:
        if not complete(q):
            stats["incomplete"] += 1
            continue
        if q.answer_index is None:
            stats["no_answer"] += 1
            continue
        key = re.sub(r"\s", "", q.stem + "|".join(q.choices))
        where = {"session": q.session, "grade": q.grade, "number": q.number}
        if key in seen:  # set for several grades, or asked again in a later session
            seen[key]["seen_in"].append(where)
            stats["duplicate"] += 1
            if q.session != seen[key]["session"]:
                stats["repeated_across_sessions"] += 1
            continue
        row = {"id": q.id, **{k: v for k, v in asdict(q).items() if k != "boxes"}}
        row["seen_in"] = [where]
        seen[key] = row
        by_year[q.year].append(row)

    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict = {"parsed": len(questions), **stats, "years": {}}
    for year, rows in by_year.items():
        with (out_dir / f"questions_{year}.jsonl").open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        summary["years"][year] = {
            "unique": len(rows),
            "by_subject": dict(Counter(r["subject"] for r in rows).most_common()),
            "law_with_figure": sum(r["has_figure"] for r in rows if r["subject"] == "법규"),
            "by_session": dict(sorted(Counter(r["session"] for r in rows).items())),
            "dates": dict(sorted({r["session"]: r["date"] for r in rows}.items())),
        }
    expected = Counter((g, s) for (g, s, _subj) in answers)
    summary["answer_key_sessions"] = len(expected)
    report = Path("reports/exams/summary.json")
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", "utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
