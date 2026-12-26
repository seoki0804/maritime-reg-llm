"""M0 check: can the laptop GPU (4 GB) run LoRA training for a candidate base model?

Trains a few steps on chunks of one law file with TRL's SFTTrainer and reports peak VRAM
and seconds per step. Windows can spill CUDA memory into shared system RAM instead of failing,
so a run that "works" but is many times slower per step does not fit.

    python scripts/smoke_lora.py --model Qwen/Qwen3.5-0.8B --seq 1024 --text law.md
"""

import argparse
import json
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainerCallback
from trl import SFTConfig, SFTTrainer

from mrl.compat import allow_explicit_head_dim, avoid_math_sdpa_for_gqa


class StepTimer(TrainerCallback):
    def __init__(self):
        self.times: list[float] = []
        self._t = 0.0

    def on_step_begin(self, args, state, control, **kw):
        torch.cuda.synchronize()
        self._t = time.perf_counter()

    def on_step_end(self, args, state, control, **kw):
        torch.cuda.synchronize()
        self.times.append(time.perf_counter() - self._t)


def _kernels() -> str:
    """Qwen3.5 gated-delta-rule kernels in use: Hub 'fla' (needs Triton) or the torch fallback."""
    import importlib.util
    import os

    hub = os.environ.get("USE_HUB_KERNELS", "YES").upper() not in ("NO", "0", "FALSE")
    return "fla" if hub and importlib.util.find_spec("triton") else "torch"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--quant", choices=["none", "4bit"], default="none")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--text", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    allow_explicit_head_dim()
    gqa_fix = avoid_math_sdpa_for_gqa()

    tok = AutoTokenizer.from_pretrained(a.model)
    ids = tok(a.text.read_text(encoding="utf-8"))["input_ids"]
    chunks = [tok.decode(ids[i : i + a.seq]) for i in range(0, len(ids) - a.seq, a.seq)]
    ds = Dataset.from_dict({"text": chunks[: a.steps * 2]})

    quant = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        if a.quant == "4bit"
        else None
    )
    model = AutoModelForCausalLM.from_pretrained(
        a.model, dtype=torch.bfloat16, quantization_config=quant, device_map={"": 0}
    )
    lora = LoraConfig(
        r=a.rank,
        lora_alpha=2 * a.rank,
        lora_dropout=0.0,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )
    cfg = SFTConfig(
        output_dir="outputs/smoke",
        max_steps=a.steps,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        gradient_checkpointing=True,
        bf16=True,
        learning_rate=1e-4,
        max_length=a.seq,
        packing=False,
        logging_steps=1,
        save_strategy="no",
        report_to=[],
        dataloader_num_workers=0,
    )
    timer = StepTimer()
    torch.cuda.reset_peak_memory_stats()
    trainer = SFTTrainer(
        model=model,
        args=cfg,
        train_dataset=ds,
        processing_class=tok,
        peft_config=lora,
        callbacks=[timer],
    )
    trainer.train()
    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    n_train = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    res = {
        "model": a.model,
        "quant": a.quant,
        "seq": a.seq,
        "lora_rank": a.rank,
        "trainable_params": n_train,
        "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2),
        # first steps include warm-up; the median of the rest is the steady state
        "sec_per_step_median": round(sorted(timer.times[2:])[len(timer.times[2:]) // 2], 2),
        "loss_first_last": [round(losses[0], 3), round(losses[-1], 3)],
        "gpu": torch.cuda.get_device_name(0),
        "linear_attn_kernels": _kernels(),
        "sdpa_gqa_repeat_kv": gqa_fix,
    }
    print(json.dumps(res, ensure_ascii=False))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with a.out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(res, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
