"""Judge open answers against the reference answer with the teacher model (LLM as a judge).

String matching (mrl.train.evaluate) misses a correct answer worded differently and counts a
wrong answer that happens to contain the reference words. The teacher reads the question, the
reference answer, the sentence it comes from and a model's output, and says whether the output
answers the question correctly. Only synthetic questions are judged (exam items never leave the
laptop).

    python -m mrl.judge build                 # laptop: data/judge/jobs.jsonl from the M6 runs
    python -m mrl.judge judge --jobs jobs.jsonl --out judged.jsonl   # Kaggle, beside the server
    python -m mrl.judge score                 # laptop: reports/judge/scores.json
"""

import argparse
import json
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


def score(judged: Path, report: Path) -> None:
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
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(rows, ensure_ascii=False, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "judge", "score"])
    ap.add_argument("--jobs", type=Path, default=Path("data/judge/jobs.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("data/judge/judged.jsonl"))
    ap.add_argument("--report", type=Path, default=Path("reports/judge/scores.json"))
    ap.add_argument("--url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if args.cmd == "build":
        build(args.jobs)
    elif args.cmd == "judge":
        judge(args.jobs, args.out, args.url, args.workers)
    else:
        score(args.out, args.report)


if __name__ == "__main__":
    main()
