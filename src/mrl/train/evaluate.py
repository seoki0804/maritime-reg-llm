"""Score a base model, or a base with a LoRA adapter, on a synthetic QA split.

Multiple-choice items are scored like the exams (letter with the highest next-token
probability, raw and batch-calibrated). Short and scenario items are answered greedily and
scored on three things:

- answer: the gold answer appears in the first paragraph of the output (spaces and
  punctuation ignored), or anywhere in it (lenient: a base model that does not put the answer
  first, or copies the article, still counts), and the token F1 of Kiwi content morphemes of
  the first paragraph against the gold answer
- citation: the gold article is among the articles the output cites (「법령」 제N조)
- quote: the output quotes a sentence that is in the gold article

``--context retrieved`` gives the plain top-k chunks of the default retriever (as served),
``none`` the question alone. Items of the amendment set carry the answer before the amendment
(``old_answer``); ``old_hit`` is the share whose first paragraph gives it.

    python -m mrl.train.evaluate --model kakaocorp/kanana-1.5-2.1b-instruct-2505 \\
        --adapter models/kanana-1.5-2.1b-instruct-2505__unified__raft__r16/adapter
"""

import argparse
import json
import re
import time
from collections import Counter, defaultdict
from contextlib import nullcontext
from pathlib import Path

from mrl.exams.evaluate import LABELS, calibrate, last_logits, load_model, run_name, use_adapter
from mrl.router.labels import DOMAINS, vote
from mrl.synth.filters import evidence_in
from mrl.train.format import user_text

REF = re.compile(r"「([^」]+)」\s*(제\s?\d+\s?조(?:\s?의\s?\d+)?)")
QUOTE = re.compile(r"[\"“]([^\"”]{8,})[\"”]")
STRIP = re.compile(r"[\s\W_]+")
OPEN_METRICS = ("answer_hit", "answer_any", "answer_f1", "citation", "quote")


def norm_ref(law: str, number: str) -> str:
    return f"「{' '.join(law.split())}」 {number.replace(' ', '')}"


def cited(text: str) -> set[str]:
    return {norm_ref(law, number) for law, number in REF.findall(text)}


def first_part(text: str) -> str:
    return text.strip().split("\n\n", 1)[0].split("근거:", 1)[0]


def token_f1(pred: list[str], gold: list[str]) -> float:
    common = sum((Counter(pred) & Counter(gold)).values())
    if not common:
        return 0.0
    p, r = common / len(pred), common / len(gold)
    return 2 * p * r / (p + r)


def score_open(item: dict, output: str, article_text: str, tokenize) -> dict:
    answer = first_part(output)
    gold_refs = {norm_ref(*REF.match(g).groups()) for g in item["gold"]}
    quotes = QUOTE.findall(output)
    return {
        "answer_hit": int(STRIP.sub("", item["answer"]) in STRIP.sub("", answer)),
        "answer_any": int(STRIP.sub("", item["answer"]) in STRIP.sub("", output)),
        "answer_f1": token_f1(tokenize(answer), tokenize(item["answer"])),
        "citation": int(bool(gold_refs & cited(output))),
        "quote": int(any(evidence_in(q, article_text) for q in quotes)),
    } | (
        {"old_hit": int(STRIP.sub("", item["old_answer"]) in STRIP.sub("", answer))}
        if item.get("old_answer")
        else {}
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--experts", help="adapter directory with {domain}, one per domain")
    ap.add_argument("--route", choices=["oracle", "vote"], default="oracle")
    ap.add_argument("--quant", choices=["nf4", "bf16"], default="nf4")
    ap.add_argument("--set", default="dev")
    ap.add_argument("--context", choices=["retrieved", "none"], default="retrieved")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--date", default="2025-12-31", help="corpus the articles come from")
    ap.add_argument("--data-dir", type=Path, default=Path("data/sft"), help="mrl.train.data output")
    ap.add_argument("--score-date", help="corpus of the gold article text; default --date")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", type=Path, default=Path("reports/sft/eval.jsonl"))
    args = ap.parse_args()

    import torch
    from kiwipiepy import Kiwi

    from mrl.retrieval.search import KEEP_TAGS

    kiwi = Kiwi()

    def tokenize(text: str) -> list[str]:
        return [t.form for t in kiwi.tokenize(text) if t.tag.split("-")[0] in KEEP_TAGS]

    with (args.data_dir / f"{args.set}.jsonl").open(encoding="utf-8") as f:
        items = [json.loads(line) for line in f][: args.limit]
    with Path(f"data/index/chunks_{args.date}.jsonl").open(encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]
    text_of = {c["id"]: c["text"] for c in chunks}
    article_text = defaultdict(str)
    score_date = args.score_date or args.date
    with Path(f"data/index/chunks_{score_date}.jsonl").open(encoding="utf-8") as f:
        for c in map(json.loads, f):
            article_text[c["ref"]] += c["text"] + "\n"

    experts = {d: args.experts.format(domain=d) for d in DOMAINS} if args.experts else None
    model, tok = load_model(
        args.model, args.quant == "nf4", args.adapter, double_quant=True, experts=experts
    )
    domain_of = {c["id"]: c["domain"] for c in chunks}

    def adapter_of(it):
        if args.route == "oracle":
            return it["domain"]
        return vote(it["retrieved"], domain_of)

    template_kwargs = {"enable_thinking": False} if "enable_thinking" in (
        tok.chat_template or ""
    ) else {}  # fmt: skip
    label_ids = [tok.encode(x, add_special_tokens=False)[0] for x in LABELS]
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    preds, mcq_logprobs, mcq_items = [], [], []
    for it in items:
        articles = [text_of[c] for c in it["retrieved"][: args.k]] if args.context != "none" else []
        messages = [{"role": "user", "content": user_text(it, articles)}]
        text = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **template_kwargs
        )
        ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
        switch = use_adapter(model, adapter_of(it)) if experts else nullcontext()
        with torch.no_grad(), switch:
            if it["type"] == "mcq":
                logits = last_logits(model, ids).float()
                mcq_logprobs.append(torch.log_softmax(logits[label_ids], dim=-1).tolist())
                mcq_items.append(it)
                continue
            out = model.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id or tok.eos_token_id,
            )
        output = tok.decode(out[0, ids.shape[1] :], skip_special_tokens=True)
        ref = it["gold"][0]
        scores = score_open(it, output, article_text[ref], tokenize)
        preds.append({"id": it["id"], "type": it["type"], "output": output, **scores})

    def mean(rows, key):
        return round(sum(r[key] for r in rows) / len(rows), 4) if rows else None

    raw = [max(range(4), key=lp.__getitem__) for lp in mcq_logprobs]
    cal = calibrate(mcq_logprobs) if mcq_logprobs else []
    hits = [int(p == it["answer_index"]) for p, it in zip(raw, mcq_items, strict=True)]
    hits_cal = [int(p == it["answer_index"]) for p, it in zip(cal, mcq_items, strict=True)]
    by_type = {
        t: {k: mean([p for p in preds if p["type"] == t], k)
            for k in OPEN_METRICS}
        for t in ("short", "scenario")
    }  # fmt: skip
    row = {
        "model": args.model,
        "quant": args.quant,
        "adapter": args.adapter,
        "experts": args.experts,
        "route": args.route if args.experts else None,
        "double_quant": True,
        "set": args.set,
        "context": args.context + ("" if args.date == "2025-12-31" else f"@{args.date}"),
        "score_date": score_date,
        "k": args.k if args.context != "none" else 0,
        "n": len(items),
        "open": {k: mean(preds, k) for k in OPEN_METRICS},
        "old_hit": mean([p for p in preds if "old_hit" in p], "old_hit"),
        "by_type": by_type,
        "mcq": {
            "n": len(mcq_items),
            "acc": round(sum(hits) / len(hits), 4) if hits else None,
            "acc_calibrated": round(sum(hits_cal) / len(hits_cal), 4) if hits else None,
        },
        "minutes": round((time.perf_counter() - start) / 60, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
    }
    print(json.dumps(row, ensure_ascii=False))
    if args.limit:
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    out = Path("data/sft/preds") / f"{args.set}__{run_name(row)}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for p in preds:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
        for it, lp in zip(mcq_items, mcq_logprobs, strict=True):
            f.write(json.dumps({"id": it["id"], "type": "mcq", "logprobs": lp}) + "\n")


if __name__ == "__main__":
    from mrl.power import keep_awake

    with keep_awake():
        main()
