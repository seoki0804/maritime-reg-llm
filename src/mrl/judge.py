"""Judge open answers against the reference answer with the teacher model (LLM as a judge).

String matching (mrl.train.evaluate) misses a correct answer worded differently and counts a
wrong answer that happens to contain the reference words. The teacher reads the question, the
reference answer, the sentence it comes from and a model's output, and says whether the output
answers the question correctly. Only synthetic questions are judged (exam items never leave the
laptop).

    python -m mrl.judge build                 # laptop: data/judge/jobs.jsonl from the M6 runs
    python -m mrl.judge judge --jobs jobs.jsonl --out judged.jsonl   # Kaggle, beside the server
    python -m mrl.judge score                 # laptop: reports/judge/scores.json
    python -m mrl.judge sample                # laptop: data/judge/review.csv for a person to mark

The review sheet is blind: it shows the question, reference, evidence and output, not the run or
the verdict. Mark 사람 판정 with O or X; `score` then adds the judge's agreement with the person.
"""

import argparse
import csv
import json
import random
import re
from collections import defaultdict
from pathlib import Path

SETS = ("test_seen", "test_unseen", "fresh")
SYSTEM = (
    "너는 해사 법규 시험의 채점자다. 질문, 기준 답, 기준 답의 근거 문장, 응시자 답을 받는다. "
    "응시자 답이 질문에 대한 답으로 기준 답과 같은 내용을 밝히면 맞음이다. 표현이 달라도 뜻이 "
    "같으면 맞음이다. 핵심이 빠졌거나 기준 답과 어긋나는 내용을 답으로 내놓았거나 조문만 옮겨 "
    "적고 답을 밝히지 않았으면 틀림이다. 근거 조문 표기는 채점하지 않는다. "
    'JSON {"correct": true 또는 false, "reason": "한 문장"}으로만 답하라.'
)


def messages(item: dict, output: str) -> list[dict]:
    user = (
        f"[질문]\n{item['question']}\n\n[기준 답]\n{item['answer']}\n\n"
        f"[근거 문장]\n{item['evidence']}\n\n[응시자 답]\n{output.strip()}"
    )
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def parse_verdict(reply: str) -> bool | None:
    try:
        value = json.loads(reply).get("correct")
    except (ValueError, AttributeError):
        m = re.search(r'"correct"\s*:\s*(true|false)', reply)
        return None if not m else m.group(1) == "true"
    return value if isinstance(value, bool) else None


def _read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def runs(preds_dir: Path = Path("data/sft/preds"), agent_dir: Path = Path("data/agent")):
    """(set, run name, {item id: output or None}) for every M6 run of a synthetic set. The agent
    gives None for a question it declined; open questions only."""
    for s in SETS:
        for path in sorted(preds_dir.glob(f"{s}__*.jsonl")):
            outputs = {r["id"]: r["output"] for r in _read(path) if "output" in r}
            yield s, path.stem.split("__", 1)[1], outputs
        path = agent_dir / f"{s}__vote.jsonl"
        if path.exists():
            rows = [r for r in _read(path) if "id" in r]
            yield s, "agent", {r["id"]: r["output"] if r["status"] == "answered" else None
                               for r in rows}  # fmt: skip


def build(out: Path) -> None:
    jobs = {}
    for s, run, outputs in runs():
        items = {it["id"]: it for it in _read(Path("data/qa") / f"{s}.jsonl")}
        for item_id, output in outputs.items():
            if output is not None:
                jobs[f"{s}|{run}|{item_id}"] = messages(items[item_id], output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for key, m in jobs.items():
            f.write(json.dumps({"key": key, "messages": m}, ensure_ascii=False) + "\n")
    print(f"{len(jobs)} jobs to {out}")


def judge(jobs_path: Path, out: Path, url: str, workers: int) -> None:
    from mrl.synth.generate import _run

    jobs = {r["key"]: r["messages"] for r in _read(jobs_path)}
    args = argparse.Namespace(url=url, model="teacher")
    _run(jobs, lambda k, reply: {"key": k, "reply": reply}, out, workers, 256, args, 0.0)


def kappa(a: list[int], b: list[int]) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


REVIEW_COLUMNS = ("번호", "셋", "질문", "기준 답", "근거 문장", "응시자 답", "사람 판정", "메모")


def sample(judged: Path, sheet: Path, n: int, seed: int) -> None:
    """A random sample of judged answers as a blind CSV sheet; the keys go beside it."""
    keys = sorted(r["key"] for r in _read(judged) if parse_verdict(r["reply"]) is not None)
    keys = random.Random(seed).sample(keys, min(n, len(keys)))
    outputs = {f"{s}|{run}|{i}": o for s, run, outs in runs() for i, o in outs.items()}
    items = {s: {it["id"]: it for it in _read(Path("data/qa") / f"{s}.jsonl")} for s in SETS}
    sheet.parent.mkdir(parents=True, exist_ok=True)
    with sheet.open("w", encoding="utf-8-sig", newline="") as f:  # BOM so Excel reads UTF-8
        w = csv.writer(f)
        w.writerow(REVIEW_COLUMNS)
        for no, key in enumerate(keys, 1):
            s, _, item_id = key.split("|", 2)  # item ids may hold "|", run names do not
            it = items[s][item_id]
            w.writerow(
                [no, s, it["question"], it["answer"], it["evidence"], outputs[key].strip(), "", ""]
            )
    sheet.with_suffix(".keys.json").write_text(
        json.dumps(keys, ensure_ascii=False, indent=0), encoding="utf-8"
    )
    print(f"{len(keys)} answers to {sheet}")


def human_marks(sheet: Path) -> dict[str, bool]:
    """Key -> the person's verdict, for rows marked O or X."""
    keys = json.loads(sheet.with_suffix(".keys.json").read_text(encoding="utf-8"))
    with sheet.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    marks = {}
    for row in rows:
        mark = row["사람 판정"].strip().upper()
        if mark in ("O", "X"):
            marks[keys[int(row["번호"]) - 1]] = mark == "O"
    return marks


def score(judged: Path, report: Path, sheet: Path | None = None) -> None:
    verdict = {r["key"]: parse_verdict(r["reply"]) for r in _read(judged)}
    hit = {}
    for s in SETS:
        for path in Path("data/sft/preds").glob(f"{s}__*.jsonl"):
            run = path.stem.split("__", 1)[1]
            for r in _read(path):
                if "answer_hit" in r:
                    hit[f"{s}|{run}|{r['id']}"] = r["answer_hit"]
    rows = defaultdict(dict)
    for s, run, outputs in runs():
        keys = [f"{s}|{run}|{i}" for i in outputs]
        judged_keys = [k for k in keys if k in verdict]
        correct = [int(bool(verdict.get(k))) for k in keys]  # declined or unparsed: not correct
        row = {
            "n": len(keys),
            "judged": len(judged_keys),
            "unparsed": sum(verdict[k] is None for k in judged_keys),
            "correct": round(sum(correct) / len(keys), 4),
        }
        if run == "agent":
            row["correct_of_answered"] = round(
                sum(int(bool(verdict[k])) for k in judged_keys) / max(len(judged_keys), 1), 4
            )
        paired = [k for k in judged_keys if k in hit and verdict[k] is not None]
        if paired:
            a = [int(verdict[k]) for k in paired]
            b = [hit[k] for k in paired]
            row["answer_hit"] = round(sum(b) / len(b), 4)
            agree = sum(x == y for x, y in zip(a, b, strict=True))
            row["agree_with_answer_hit"] = round(agree / len(a), 4)
            row["kappa"] = round(kappa(a, b), 4)
        rows[s][run] = row
    marks = human_marks(sheet) if sheet and sheet.exists() else {}
    if marks:
        keys = sorted(marks)
        person = [int(marks[k]) for k in keys]
        judge_says = [int(bool(verdict[k])) for k in keys]
        rows["human"] = {
            "n": len(keys),
            "correct": round(sum(person) / len(keys), 4),
            "judge_agree": round(
                sum(x == y for x, y in zip(person, judge_says, strict=True)) / len(keys), 4
            ),
            "judge_kappa": round(kappa(person, judge_says), 4),
        }
        with_hit = [k for k in keys if k in hit]
        if with_hit:
            a = [int(marks[k]) for k in with_hit]
            b = [hit[k] for k in with_hit]
            rows["human"]["answer_hit_n"] = len(with_hit)
            rows["human"]["answer_hit_agree"] = round(
                sum(x == y for x, y in zip(a, b, strict=True)) / len(a), 4
            )
            rows["human"]["answer_hit_kappa"] = round(kappa(a, b), 4)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(rows, ensure_ascii=False, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "judge", "score", "sample"])
    ap.add_argument("--jobs", type=Path, default=Path("data/judge/jobs.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("data/judge/judged.jsonl"))
    ap.add_argument("--report", type=Path, default=Path("reports/judge/scores.json"))
    ap.add_argument("--sheet", type=Path, default=Path("data/judge/review.csv"))
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if args.cmd == "build":
        build(args.jobs)
    elif args.cmd == "judge":
        judge(args.jobs, args.out, args.url, args.workers)
    elif args.cmd == "sample":
        sample(args.out, args.sheet, args.n, args.seed)
    else:
        score(args.out, args.report, args.sheet)


if __name__ == "__main__":
    main()
