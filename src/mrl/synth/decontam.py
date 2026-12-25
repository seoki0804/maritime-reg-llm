"""Drop synthetic questions that read like a 해기사 exam question, so no exam item reaches training.

Every synthetic question (with its choices) is embedded with BGE-M3 next to every exam question
(stem and choices); an item goes when its nearest exam question has cosine similarity at or above
the threshold. The split files under --qa are rewritten in place. Exam text is only read here: the
report holds counts and similarity quantiles, no question text.

    python -m mrl.synth.decontam --qa data/qa --exams data/exams/questions_2025.jsonl
"""

import argparse
import json
from pathlib import Path

import numpy as np

SPLITS = ("train", "dev", "test_seen", "test_unseen", "fresh")
BANDS = (0.80, 0.85, 0.90, 0.95)


def item_text(question: str, choices: list[str] | None) -> str:
    return "\n".join([question.strip(), *(c.strip() for c in choices or [])])


def nearest(a: np.ndarray, b: np.ndarray, block: int = 2048) -> np.ndarray:
    """Highest cosine similarity of each row of a to any row of b (both L2-normalised)."""
    out = np.empty(len(a), dtype=np.float32)
    for i in range(0, len(a), block):
        out[i : i + block] = (a[i : i + block] @ b.T).max(axis=1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa", type=Path, default=Path("data/qa"))
    ap.add_argument("--exams", type=Path, default=Path("data/exams/questions_2025.jsonl"))
    ap.add_argument("--threshold", type=float, default=0.85)  # see docs/NOTES.md (M3)
    ap.add_argument("--model", default="BAAI/bge-m3")
    ap.add_argument("--report", type=Path, default=Path("reports/synth/decontam.json"))
    args = ap.parse_args()

    from mrl.retrieval.search import Dense

    with args.exams.open(encoding="utf-8") as f:
        exams = [json.loads(line) for line in f if line.strip()]
    splits = {}
    for name in SPLITS:
        path = args.qa / f"{name}.jsonl"
        if path.exists():
            with path.open(encoding="utf-8") as f:
                splits[name] = [json.loads(line) for line in f if line.strip()]

    enc = Dense("bge-m3", args.model, max_seq_length=512, batch_size=32)
    exam_vecs = enc.encode([item_text(e["stem"], e.get("choices")) for e in exams])

    report = {"exam_questions": len(exams), "threshold": args.threshold, "splits": {}}
    for name, items in splits.items():
        vecs = enc.encode([item_text(it["question"], it.get("choices")) for it in items])
        sim = nearest(vecs, exam_vecs)
        keep = [it for it, s in zip(items, sim, strict=True) if s < args.threshold]
        with (args.qa / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for it in keep:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        report["splits"][name] = {
            "before": len(items),
            "dropped": len(items) - len(keep),
            "at_or_above": {str(b): int((sim >= b).sum()) for b in BANDS},
            "similarity_quantiles": {
                q: round(float(np.quantile(sim, float(q))), 3) for q in ("0.5", "0.9", "0.99")
            },
        }
        print(name, report["splits"][name])
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", "utf-8")


if __name__ == "__main__":
    main()
