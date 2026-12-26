"""Fine-tune a LoRA adapter on the RAFT examples of mrl.train.data with TRL's SFTTrainer.

``train.domain=null`` trains the unified adapter on every domain; a domain name trains that
domain's expert on its questions only. One epoch each, so the five experts together take as
many steps as the unified adapter. ``train.context=none`` drops the articles (closed-book
fine-tuning, for comparison). Loss is on the answer only. Runs are logged to MLflow; a run
that stops resumes from its last checkpoint.

    python -m mrl.train.sft                                  # unified, RAFT contexts
    python -m mrl.train.sft train.domain=navigation
    python -m mrl.train.sft train.context=none
"""

import json
import os
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

from mrl.retrieval.search import read_chunks
from mrl.train.format import example, source_chunk


@contextmanager
def keep_awake():
    """Hold off idle sleep while training (Windows only). A laptop that went to sleep mid-run
    once failed to resume and lost the run (project 1)."""
    if os.name != "nt":
        yield
        return
    import ctypes

    es_continuous, es_system_required = 0x80000000, 0x00000001
    ctypes.windll.kernel32.SetThreadExecutionState(es_continuous | es_system_required)
    try:
        yield
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(es_continuous)


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True)
        return out.stdout.decode().strip()
    except OSError:
        return "unknown"


def run_name(t: DictConfig) -> str:
    base = t.base.split("/")[-1].lower()
    return f"{base}__{t.domain or 'unified'}__{t.context}__r{t.lora.r}"


def fit(item: dict, articles: list[str], keep: int, n_tokens, max_length: int):
    """The example with its lowest-ranked articles dropped until it fits max_length tokens,
    and how many were dropped. The article at index ``keep`` (the source chunk) stays."""
    articles, dropped = list(articles), 0
    ex = example(item, articles)
    while n_tokens(ex) > max_length:
        others = [i for i in range(len(articles)) if i != keep]
        if not others:
            break
        i = others[-1]
        articles.pop(i)
        dropped += 1
        keep -= keep > i
        ex = example(item, articles)
    return ex, dropped


def load_examples(path: Path, t: DictConfig, text_of: dict, n_tokens) -> tuple[list, dict]:
    with path.open(encoding="utf-8") as f:
        items = [json.loads(line) for line in f]
    if t.domain:
        items = [it for it in items if it["domain"] == t.domain]
    rows, trimmed = [], 0
    for it in items:
        ids = it["context"] if t.context == "raft" else []
        gold = source_chunk(it)
        keep = ids.index(gold) if gold in ids else -1
        ex, dropped = fit(it, [text_of[c] for c in ids], keep, n_tokens, t.max_length)
        trimmed += dropped > 0
        rows.append(ex)
    return rows, {"n": len(items), "trimmed": trimmed}


@hydra.main(config_path="../../../conf", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    import mlflow
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    from mrl.compat import allow_explicit_head_dim, avoid_math_sdpa_for_gqa

    root = Path(hydra.utils.get_original_cwd())
    t = cfg.train
    name = run_name(t)
    out_dir = root / t.output_dir / name
    allow_explicit_head_dim()
    avoid_math_sdpa_for_gqa()

    tok = AutoTokenizer.from_pretrained(t.base)
    template_kwargs = {"enable_thinking": False} if "enable_thinking" in (
        tok.chat_template or ""
    ) else {}  # fmt: skip

    def n_tokens(ex: dict) -> int:
        msgs = ex["prompt"] + ex["completion"]
        return len(tok.apply_chat_template(msgs, tokenize=True, **template_kwargs)["input_ids"])

    chunks = read_chunks(root / cfg.retrieval.index_dir, cfg.corpus.train_snapshot)
    text_of = {c["id"]: c["text"] for c in chunks}
    data_dir = root / cfg.sft.data_dir
    train_rows, train_stats = load_examples(data_dir / "train.jsonl", t, text_of, n_tokens)
    dev_rows, dev_stats = load_examples(data_dir / "dev.jsonl", t, text_of, n_tokens)
    if template_kwargs:
        for ex in train_rows + dev_rows:
            ex["chat_template_kwargs"] = template_kwargs
    print(f"{name}: train {train_stats}, dev {dev_stats}")

    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    ) if t.quant == "4bit" else None  # fmt: skip
    model = AutoModelForCausalLM.from_pretrained(
        t.base, dtype=torch.bfloat16, quantization_config=quant, device_map={"": 0}
    )
    lora = LoraConfig(
        r=t.lora.r,
        lora_alpha=t.lora.alpha,
        lora_dropout=t.lora.dropout,
        target_modules=t.lora.targets,
        task_type="CAUSAL_LM",
    )
    args = SFTConfig(
        output_dir=str(out_dir),
        num_train_epochs=t.epochs,
        max_steps=t.max_steps,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=t.grad_accum,
        learning_rate=t.lr,
        lr_scheduler_type="cosine",
        warmup_steps=t.warmup_ratio,  # a float below 1 is a share of the steps
        weight_decay=0.0,
        gradient_checkpointing=True,
        bf16=True,
        max_length=t.max_length,
        packing=False,
        logging_steps=t.logging_steps,
        eval_strategy="steps",
        eval_steps=t.eval_steps,
        save_strategy="steps",
        save_steps=t.save_steps,
        save_total_limit=2,
        seed=t.seed,
        report_to=["mlflow"],
        run_name=name,
        dataloader_num_workers=0,
    )
    uri = f"sqlite:///{(root / 'mlflow.db').as_posix()}"
    os.environ.setdefault("MLFLOW_TRACKING_URI", uri)
    os.environ.setdefault("MLFLOW_EXPERIMENT_NAME", t.experiment)
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    mlflow.set_experiment(os.environ["MLFLOW_EXPERIMENT_NAME"])
    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_list(train_rows),
        eval_dataset=Dataset.from_list(dev_rows),
        processing_class=tok,
        peft_config=lora,
    )
    resume = any(out_dir.glob("checkpoint-*"))
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    # the run is opened here, so the Trainer's MLflow callback logs into it and leaves it open
    with keep_awake(), mlflow.start_run(run_name=name):
        mlflow.set_tags({"git_commit": git_commit(), "domain": t.domain or "unified",
                         "context": t.context, "resumed": str(resume)})  # fmt: skip
        mlflow.log_dict(OmegaConf.to_container(t, resolve=True), "train_config.json")
        mlflow.log_dict({"train": train_stats, "dev": dev_stats}, "data_stats.json")
        result = trainer.train(resume_from_checkpoint=resume or None)
        metrics = trainer.evaluate()
        adapter = out_dir / "adapter"
        trainer.save_model(str(adapter))
        row = {
            "run": name,
            "base": t.base,
            "quant": t.quant,
            "domain": t.domain,
            "context": t.context,
            "lora_r": t.lora.r,
            "train": train_stats,
            "dev": dev_stats,
            "steps": result.global_step,
            "train_loss": round(result.training_loss, 4),
            "eval_loss": round(metrics["eval_loss"], 4),
            "hours": round((time.perf_counter() - start) / 3600, 2),
            "resumed": resume,
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "commit": git_commit(),
        }
        mlflow.log_metrics({"hours": row["hours"], "peak_vram_gb": row["peak_vram_gb"]})
    report = root / cfg.paths.reports / "sft" / "runs.jsonl"
    with report.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
