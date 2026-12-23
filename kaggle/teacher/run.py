"""Kaggle GPU script (T4 x2): serve the teacher model with llama.cpp and write synthetic
questions to /kaggle/working.

Inputs come from a private Kaggle dataset (``mrl-teacher-input``) holding the chunk files, the
changed-articles file and the ``mrl`` package source; kaggle/push.py builds it and sets STAGES.
A Kaggle session stops after 12 hours: attach the previous run's output as a kernel source and
this run picks up the finished replies from it.
"""

import os
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

LLAMA_BUILD = "b13666"  # llama.cpp release, 2026-12-23
LLAMA_URL = (
    "https://github.com/ggml-org/llama.cpp/releases/download/"
    f"{LLAMA_BUILD}/llama-{LLAMA_BUILD}-bin-ubuntu-cuda-12.8-x64.tar.gz"
)
CUDART_URL = (
    "https://github.com/ggml-org/llama.cpp/releases/download/"
    f"{LLAMA_BUILD}/cudart-llama-{LLAMA_BUILD}-bin-ubuntu-cuda-12.8-x64.tar.gz"
)
MODEL_REPO = "ggml-org/Qwen3.6-35B-A3B-GGUF"
MODEL_FILE = "Qwen3.6-35B-A3B-Q4_K_M.gguf"
SLOTS = 8  # parallel sequences in llama-server
CTX_PER_SLOT = 4096
STAGES = ["smoke"]  # any of: smoke, questions, review, fresh (kaggle/push.py sets this)

INPUT = next(Path("/kaggle/input").glob("*mrl-teacher-input*"), Path("/kaggle/input"))
WORK = Path("/kaggle/working")
TMP = Path("/kaggle/tmp") if Path("/kaggle/tmp").exists() else Path("/tmp")


def sh(cmd: str) -> None:
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


def fetch(url: str, dest: Path) -> Path:
    if not dest.exists():
        print("download", url, flush=True)
        urllib.request.urlretrieve(url, dest)
    return dest


def setup_llama() -> Path:
    root = TMP / "llama"
    root.mkdir(parents=True, exist_ok=True)
    for url in (LLAMA_URL, CUDART_URL):
        tar = fetch(url, TMP / url.rsplit("/", 1)[1])
        with tarfile.open(tar) as t:
            t.extractall(root, filter="data")
    server = next(root.rglob("llama-server"))
    server.chmod(0o755)
    return server


def setup_model() -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(MODEL_REPO, MODEL_FILE, local_dir=TMP / "model"))


def start_server(server: Path, model: Path) -> subprocess.Popen:
    env = dict(
        os.environ, LD_LIBRARY_PATH=f"{server.parent}:{os.environ.get('LD_LIBRARY_PATH', '')}"
    )
    cmd = [
        str(server), "-m", str(model), "--host", "127.0.0.1", "--port", "8080",
        "-ngl", "999", "--split-mode", "layer", "--tensor-split", "1,1",
        "-c", str(SLOTS * CTX_PER_SLOT), "-np", str(SLOTS), "--jinja", "-fa", "auto",
        "--alias", "teacher", "--metrics",
    ]  # fmt: skip
    log = open(WORK / "llama-server.log", "w")  # noqa: SIM115
    proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    import requests

    for _ in range(180):
        try:
            if requests.get("http://127.0.0.1:8080/health", timeout=5).status_code == 200:
                print("server ready", flush=True)
                return proc
        except requests.RequestException:
            pass
        if proc.poll() is not None:
            raise RuntimeError("llama-server exited; see llama-server.log")
        time.sleep(10)
    raise TimeoutError("llama-server did not become ready")


def resume() -> None:
    """Copy replies from an earlier run (attached under /kaggle/input) into the working dir."""
    for name in ("raw.jsonl", "reviewed.jsonl", "fresh_raw.jsonl"):
        dest = WORK / name
        prev = [p for p in Path("/kaggle/input").rglob(name) if INPUT not in p.parents]
        if prev and not dest.exists():
            dest.write_bytes(max(prev, key=lambda p: p.stat().st_size).read_bytes())
            print("resumed", name, "from", prev[0], flush=True)


def main() -> None:
    resume()
    sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv")
    server = setup_llama()
    model = setup_model()
    proc = start_server(server, model)
    gen = [sys.executable, "-m", "mrl.synth.generate", "--workers", str(SLOTS)]
    env = dict(os.environ, PYTHONPATH=str(INPUT / "src"))
    snapshot = INPUT / "chunks_2025-12-31.jsonl"
    try:
        if "smoke" in STAGES:
            run = [*gen, "--chunks", str(snapshot), "--out", str(WORK / "smoke.jsonl")]
            subprocess.run([*run, "--limit", "40"], env=env, check=True)
        if "questions" in STAGES:
            run = [*gen, "--chunks", str(snapshot), "--out", str(WORK / "raw.jsonl")]
            subprocess.run(run, env=env, check=True)
        if "review" in STAGES:
            run = [*gen, "--stage", "review", "--chunks", str(snapshot)]
            run += ["--raw", str(WORK / "raw.jsonl"), "--out", str(WORK / "reviewed.jsonl")]
            subprocess.run(run, env=env, check=True)
        if "fresh" in STAGES:
            changed = INPUT / "changed_2025-12-31_2026-12-23.jsonl"
            run = [*gen, "--stage", "fresh", "--chunks", str(changed)]
            subprocess.run([*run, "--out", str(WORK / "fresh_raw.jsonl")], env=env, check=True)
    finally:
        proc.terminate()


if __name__ == "__main__":
    main()
