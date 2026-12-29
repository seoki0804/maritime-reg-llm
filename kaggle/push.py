"""Build the private Kaggle dataset the teacher reads, push the teacher script as a private GPU
script kernel (T4 x2), and fetch its output when it is done.

The dataset holds only public-domain law text (chunks and changed articles), this package's
source and, for the judge stage, data/judge/jobs.jsonl (synthetic questions and model answers;
no exam item). The token is read by the Kaggle CLI from ~/.kaggle/access_token.

    python kaggle/push.py push --stages smoke
    python kaggle/push.py push --stages questions,review,fresh --resume
    python kaggle/push.py status
    python kaggle/push.py fetch        # to data/synth/
    python kaggle/push.py push --stages judge
    python kaggle/push.py fetch --dest data/judge
"""

import argparse
import json
import re
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "data" / "kaggle"
DATASET = "mrl-teacher-input"
KERNEL = "mrl-teacher"
INPUT_FILES = [
    ROOT / "data" / "index" / "chunks_2025-12-31.jsonl",
    ROOT / "data" / "corpus" / "changed_2025-12-31_2026-12-23.jsonl",
]


def api():
    from kaggle.api.kaggle_api_extended import KaggleApi

    a = KaggleApi()
    a.authenticate()
    return a, a.get_config_value("username")


JUDGE_JOBS = ROOT / "data" / "judge" / "jobs.jsonl"


def build_dataset(user: str, stages: list[str]) -> Path:
    out = BUILD / DATASET
    if out.exists():
        shutil.rmtree(out)
    (out / "src").mkdir(parents=True)
    for f in INPUT_FILES + ([JUDGE_JOBS] if "judge" in stages else []):
        shutil.copy2(f, out / f.name)
    shutil.copytree(
        ROOT / "src" / "mrl", out / "src" / "mrl", ignore=shutil.ignore_patterns("__pycache__")
    )
    meta = {"title": DATASET, "id": f"{user}/{DATASET}", "licenses": [{"name": "other"}]}
    (out / "dataset-metadata.json").write_text(json.dumps(meta, indent=1), "utf-8")
    return out


def build_kernel(user: str, stages: list[str], resume: bool) -> Path:
    out = BUILD / KERNEL
    out.mkdir(parents=True, exist_ok=True)
    code = (ROOT / "kaggle" / "teacher" / "run.py").read_text("utf-8")
    code, n = re.subn(r"^STAGES = .*$", f"STAGES = {stages!r}", code, count=1, flags=re.M)
    if n != 1:
        raise RuntimeError("STAGES line not found in run.py")
    (out / "run.py").write_text(code, "utf-8")
    meta = {
        "id": f"{user}/{KERNEL}",
        "title": KERNEL,
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [f"{user}/{DATASET}"],
        "kernel_sources": [f"{user}/{KERNEL}"] if resume else [],
    }
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), "utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["push", "status", "fetch"])
    ap.add_argument("--stages", default="smoke")
    ap.add_argument("--resume", action="store_true", help="attach the last run's output")
    ap.add_argument("--keep-dataset", action="store_true", help="push the kernel only")
    ap.add_argument("--dest", type=Path, default=ROOT / "data" / "synth", help="fetch target")
    args = ap.parse_args()

    a, user = api()
    if args.cmd == "status":
        print(a.kernels_status(f"{user}/{KERNEL}"))
        return
    if args.cmd == "fetch":
        dest = args.dest
        dest.mkdir(parents=True, exist_ok=True)
        a.kernels_output(f"{user}/{KERNEL}", str(dest), force=True)
        print("fetched to", dest)
        return

    if not args.keep_dataset:
        folder = build_dataset(user, args.stages.split(","))
        try:
            a.dataset_status(f"{user}/{DATASET}")
            a.dataset_create_version(str(folder), "update", dir_mode="zip")
        except Exception:
            a.dataset_create_new(str(folder), public=False, dir_mode="zip")
    wait_ready(a, f"{user}/{DATASET}")
    kernel = build_kernel(user, args.stages.split(","), args.resume)
    result = a.kernels_push(str(kernel))
    print(result)
    bad = getattr(result, "invalid_dataset_sources", None) or getattr(
        result, "invalidDatasetSources", None
    )
    if bad:
        raise SystemExit(f"kernel pushed without its dataset: {bad}")


def wait_ready(a, ref: str, minutes: int = 15) -> None:
    """A new dataset version is processed for a while; a kernel pushed before then runs without
    it (invalidDatasetSources)."""
    for _ in range(minutes * 6):
        status = str(a.dataset_status(ref)).lower()
        if "ready" in status:
            return
        print("dataset", status, flush=True)
        time.sleep(10)
    raise TimeoutError(f"{ref} not ready after {minutes} minutes")


if __name__ == "__main__":
    main()
