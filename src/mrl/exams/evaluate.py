"""Score a model on the law exam set: the question and its four choices (A-D) go into the chat
template, and the answer is the choice letter with the highest next-token probability. With
``--context`` the top-k retrieved articles (from data/exams/ctx_<set>.jsonl) come first.

Only the logits of the last position are computed, so long contexts fit in 4 GB.
Accuracy, raw and batch-calibrated, goes to reports/exams/scores.jsonl (no question text
leaves data/).

    python -m mrl.exams.evaluate --model Qwen/Qwen3.5-0.8B --set dev
    python -m mrl.exams.evaluate --model Qwen/Qwen3.5-0.8B --set dev --context bm25 --k 5
    python -m mrl.exams.evaluate --model Qwen/Qwen3.5-0.8B --set dev --context all
"""

import argparse
import json
import time
from collections import Counter, defaultdict
from contextlib import nullcontext
from pathlib import Path

from mrl.router.labels import DOMAINS, exam_domain, vote

LABELS = "ABCD"
INSTRUCTION = (
    "다음은 해기사 시험의 법규 문제다. 보기 가운데 정답 하나를 골라 기호(A, B, C, D)만 답하라."
)


def prompt(item: dict, articles: list[str]) -> str:
    parts = [INSTRUCTION]
    if articles:
        parts.append("[참고 조문]\n" + "\n\n".join(articles))
    choices = "\n".join(f"{LABELS[i]}. {c}" for i, c in enumerate(item["choices"]))
    parts.append(f"[문제]\n{item['question']}\n{choices}")
    return "\n\n".join(parts)


def load_model(
    name: str,
    four_bit: bool,
    adapter: str | None = None,
    double_quant: bool = False,
    experts: dict[str, str] | None = None,
):
    """The base model, 4-bit NF4 if asked, with LoRA adapters on top: ``adapter`` loads as
    "main", and each of ``experts`` (domain -> directory) under its domain name. Adapters from
    mrl.train.sft were trained on a double-quantized base, so pass double_quant with them."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    from mrl.compat import allow_explicit_head_dim, avoid_math_sdpa_for_gqa

    allow_explicit_head_dim()
    avoid_math_sdpa_for_gqa()
    kwargs = {"dtype": torch.bfloat16, "device_map": "cuda"}
    if four_bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=double_quant,
        )
    model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
    adapters = ({"main": adapter} if adapter else {}) | (experts or {})
    if adapters:
        from peft import PeftModel

        (first, path), *rest = adapters.items()
        model = PeftModel.from_pretrained(model, path, adapter_name=first)
        for key, path in rest:
            model.load_adapter(path, adapter_name=key)
        model.set_adapter(first)
    return model.eval(), AutoTokenizer.from_pretrained(name)


def use_adapter(model, name: str | None):
    """Context for one forward pass with the named adapter, or with none (the base model)."""
    if not hasattr(model, "set_adapter"):
        return nullcontext()
    if name is None:
        return model.disable_adapter()
    model.set_adapter(name)
    return nullcontext()


def accuracy(items: list[dict], picks: list[int]) -> dict:
    correct: dict[str, list[int]] = defaultdict(list)
    for it, pick in zip(items, picks, strict=True):
        hit = int(pick == it["answer_index"])
        for key in ("all", it["category"], f"session_{it['session']}"):
            correct[key].append(hit)
    return {k: round(sum(v) / len(v), 4) for k, v in sorted(correct.items())}


def calibrate(logprobs: list[list[float]]) -> list[int]:
    """Batch calibration (Zhou et al., 2023): subtract each letter's mean log-probability over
    the set before taking the argmax. It needs no answers and removes a model's preference for
    a letter regardless of the question."""
    mean = [sum(col) / len(col) for col in zip(*logprobs, strict=True)]
    return [max(range(len(LABELS)), key=lambda i: lp[i] - mean[i]) for lp in logprobs]


def last_logits(model, ids, chunk: int = 0):
    """Logits at the last position. With chunk > 0 a long prompt is fed in pieces through the
    KV cache: the same computation, but attention memory grows with chunk x length instead of
    length squared (full-attention models spill out of 4 GB past about 3,000 tokens)."""
    if not chunk or ids.shape[1] <= chunk:
        return model(input_ids=ids, logits_to_keep=1).logits[0, -1]
    past = None
    for start in range(0, ids.shape[1], chunk):
        out = model(
            input_ids=ids[:, start : start + chunk],
            past_key_values=past,
            use_cache=True,
            logits_to_keep=1,
        )
        past = out.past_key_values
    return out.logits[0, -1]


def score(
    model, tok, items, articles_of, label_ids, chunk: int = 0, adapter_of=None
) -> tuple[dict, list[list[float]]]:
    """Letter log-probabilities for every item. ``adapter_of(item)`` names the adapter to use
    (None: the base model); without it the loaded adapter, if any, serves every item."""
    import torch

    start = time.perf_counter()
    logprobs, tokens = [], []
    for it in items:
        messages = [{"role": "user", "content": prompt(it, articles_of(it))}]
        text = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
        tokens.append(ids.shape[1])
        switch = use_adapter(model, adapter_of(it)) if adapter_of else nullcontext()
        with torch.no_grad(), switch:
            logits = last_logits(model, ids, chunk).float()
        logprobs.append(torch.log_softmax(logits[label_ids], dim=-1).tolist())
    raw = [max(range(len(LABELS)), key=lp.__getitem__) for lp in logprobs]
    calibrated = calibrate(logprobs)
    row = {
        "n": len(items),
        "acc": accuracy(items, raw),
        "acc_calibrated": accuracy(items, calibrated),
        "picked": dict(sorted(Counter(LABELS[i] for i in raw).items())),
        "picked_calibrated": dict(sorted(Counter(LABELS[i] for i in calibrated).items())),
        "prompt_tokens_median": sorted(tokens)[len(tokens) // 2],
        "minutes": round((time.perf_counter() - start) / 60, 1),
    }
    return row, logprobs


def run_name(row: dict) -> str:
    model = row["model"].split("/")[-1] + "-" + row["quant"]
    if row.get("experts"):
        model += f"+experts.{row['route']}"
    elif row.get("adapter"):
        model += "+" + Path(row["adapter"]).parent.name.split("__", 1)[-1].replace("__", ".")
    elif row.get("double_quant"):
        model += "-dq"
    return f"{model}__{row['context']}" + (f"-k{row['k']}" if row["k"] else "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--adapter", help="LoRA adapter directory from mrl.train.sft")
    ap.add_argument("--double-quant", action="store_true", help="NF4 with double quantization")
    ap.add_argument(
        "--experts",
        help="adapter directory with {domain}, one per domain; --adapter serves unrouted items",
    )
    ap.add_argument("--route", choices=["oracle", "vote"], default="oracle")
    ap.add_argument("--set", default="dev")
    ap.add_argument(
        "--context",
        default="none",
        help="comma-separated: none and/or retriever names from ctx_<set>.jsonl; all = every one",
    )
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--prefill-chunk", type=int, default=0, help="feed long prompts in pieces")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", type=Path, default=Path("reports/exams/scores.jsonl"))
    args = ap.parse_args()

    import torch

    data = Path("data/exams")
    with (data / f"law_{args.set}.jsonl").open(encoding="utf-8") as f:
        items = [json.loads(line) for line in f][: args.limit]
    contexts = args.context.split(",")
    runs, text_of = {}, {}
    if contexts != ["none"] or (args.experts and args.route == "vote"):
        with (data / f"ctx_{args.set}.jsonl").open(encoding="utf-8") as f:
            runs = {r["id"]: r["runs"] for r in map(json.loads, f)}
        if contexts == ["all"]:
            contexts = ["none", *runs[items[0]["id"]]]
        for date in {it["date"] for it in items}:
            with Path(f"data/index/chunks_{date}.jsonl").open(encoding="utf-8") as f:
                text_of[date] = {c["id"]: c["text"] for c in map(json.loads, f)}

    double_quant = args.double_quant or bool(args.adapter or args.experts)
    experts = {d: args.experts.format(domain=d) for d in DOMAINS} if args.experts else None
    model, tok = load_model(args.model, args.load_in_4bit, args.adapter, double_quant, experts)
    adapter_of, routed = None, None
    if experts:
        fallback = "main" if args.adapter else None
        if args.route == "oracle":
            route = {it["id"]: exam_domain(it) or fallback for it in items}
        else:
            domain_of = {}
            for date in {it["date"] for it in items}:
                with Path(f"data/index/chunks_{date}.jsonl").open(encoding="utf-8") as f:
                    domain_of[date] = {c["id"]: c["domain"] for c in map(json.loads, f)}
            route = {
                it["id"]: vote(runs[it["id"]]["bm25+bge-m3"], domain_of[it["date"]]) for it in items
            }
        routed = dict(sorted(Counter(str(v) for v in route.values()).items()))

        def adapter_of(it):
            return route[it["id"]]

    label_ids = [tok.encode(x, add_special_tokens=False)[0] for x in LABELS]
    for name in contexts:
        torch.cuda.reset_peak_memory_stats()  # the peak of this context, weights included

        def articles_of(it, name=name):
            if name == "none":
                return []
            return [text_of[it["date"]][c] for c in runs[it["id"]][name][: args.k]]

        result, logprobs = score(
            model, tok, items, articles_of, label_ids, args.prefill_chunk, adapter_of
        )
        row = {
            "model": args.model,
            "quant": "nf4" if args.load_in_4bit else "bf16",
            "adapter": args.adapter,
            "experts": args.experts,
            "route": args.route if args.experts else None,
            "routed": routed,
            "double_quant": double_quant,
            "set": args.set,
            "context": name,
            "k": args.k if name != "none" else 0,
            **result,
            "prefill_chunk": args.prefill_chunk,
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        }
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if args.limit:
            continue
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        # per-question scores stay under data/ (they identify exam items) for paired comparisons
        preds = data / "preds" / f"{args.set}__{run_name(row)}.jsonl"
        preds.parent.mkdir(parents=True, exist_ok=True)
        with preds.open("w", encoding="utf-8") as f:
            for it, lp in zip(items, logprobs, strict=True):
                f.write(json.dumps({"id": it["id"], "logprobs": lp}) + "\n")


if __name__ == "__main__":
    from mrl.power import keep_awake

    with keep_awake():
        main()
