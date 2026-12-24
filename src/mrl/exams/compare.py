"""Compare exam runs on the same questions from their per-question scores in data/exams/preds.

Accuracy is batch-calibrated (see mrl.exams.evaluate). Each run gets a 95% bootstrap interval,
and the difference from the closed-book run of the same model gets a paired bootstrap interval
and an exact McNemar p-value over the questions where exactly one of the two runs is right.

    python -m mrl.exams.compare --set dev
"""

import argparse
import json
import random
from math import comb
from pathlib import Path

from mrl.exams.evaluate import calibrate


def mcnemar(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value: b and c count the questions only one run gets right."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def bootstrap(values: list[float], reps: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return means[int(0.025 * reps)], means[int(0.975 * reps) - 1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="dev")
    ap.add_argument("--category", help="colreg or korean_law; default all questions")
    args = ap.parse_args()

    data = Path("data/exams")
    with (data / f"law_{args.set}.jsonl").open(encoding="utf-8") as f:
        items = {r["id"]: r for r in map(json.loads, f)}
    runs = {}
    for path in sorted((data / "preds").glob(f"{args.set}__*.jsonl")):
        with path.open(encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        picks = calibrate([r["logprobs"] for r in rows])
        hits = {
            r["id"]: int(p == items[r["id"]]["answer_index"])
            for r, p in zip(rows, picks, strict=True)
        }
        if args.category:
            hits = {k: v for k, v in hits.items() if items[k]["category"] == args.category}
        runs[path.stem.split("__", 1)[1]] = hits

    table = []
    for name, hits in runs.items():
        model, context = name.split("__")
        ids = sorted(hits)
        values = [hits[i] for i in ids]
        row = {"model": model, "context": context, "n": len(ids)}
        row["acc"] = round(sum(values) / len(values), 4)
        row["ci95"] = [round(x, 4) for x in bootstrap(values)]
        base = runs.get(f"{model}__none")
        if base is not None and context != "none":
            diff = [hits[i] - base[i] for i in ids]
            row["vs_none"] = round(sum(diff) / len(diff), 4)
            row["vs_none_ci95"] = [round(x, 4) for x in bootstrap(diff)]
            row["mcnemar_p"] = round(mcnemar(diff.count(1), diff.count(-1)), 4)
        table.append(row)

    suffix = f"_{args.category}" if args.category else ""
    out = Path("reports/exams") / f"compare_{args.set}{suffix}.json"
    out.write_text(json.dumps(table, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for row in table:
        print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
