"""Kaggle GPU script (T4 x2): serve the teacher model with llama.cpp and write synthetic
questions to /kaggle/working.

Inputs come from a private Kaggle dataset (``mrl-teacher-input``) holding the chunk files, the
changed-articles file and the ``mrl`` package source; kaggle/push.py builds it and sets STAGES.
A Kaggle session stops after 12 hours: attach the previous run's output as a kernel source and
this run picks up the finished replies from it.
"""

import os
import shutil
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
STAGES = ["smoke"]  # any of: smoke, questions, review, fresh, judge (kaggle/push.py sets this)

WORK = Path("/kaggle/working")
TMP = Path("/kaggle/tmp") if Path("/kaggle/tmp").exists() else Path("/tmp")


def find_input() -> Path:
    """The dataset folder: wherever Kaggle mounts it, it holds the chunk file."""
    hits = sorted(Path("/kaggle/input").rglob("chunks_2025-12-31.jsonl"))
    if not hits:
        raise FileNotFoundError("chunks_2025-12-31.jsonl not under /kaggle/input")
    return hits[0].parent


def find_package(root: Path) -> Path:
    """The folder to put on PYTHONPATH: it holds mrl/ (unzipped if the upload zipped src/)."""
    for init in sorted(root.rglob("mrl/__init__.py")):
        return init.parent.parent
    for z in sorted(root.rglob("src*.zip")):
        dest = TMP / "src"
        shutil.unpack_archive(z, dest)
        for init in sorted(dest.rglob("mrl/__init__.py")):
            return init.parent.parent
    raise FileNotFoundError("mrl package not in the dataset")


INPUT = find_input()


def say(*parts: object) -> None:
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


def sh(cmd: str) -> None:
    say("+", cmd)
    subprocess.run(cmd, shell=True, check=True)


def fetch(url: str, dest: Path) -> Path:
    if not dest.exists():
        say("download", url)
        urllib.request.urlretrieve(url, dest)
    return dest


def setup_llama() -> Path:
    root = TMP / "llama"
    root.mkdir(parents=True, exist_ok=True)
    for url in (LLAMA_URL, CUDART_URL):
        tar = fetch(url, TMP / url.rsplit("/", 1)[1])
        with tarfile.open(tar) as t:
            try:
                t.extractall(root, filter="data")
            except TypeError:  # Python without extraction filters
                t.extractall(root)  # noqa: S202 (release archive from ggml-org)
    server = next(root.rglob("llama-server"))
    server.chmod(0o755)
    return server


def build_llama() -> Path:
    """Fallback when the prebuilt server does not run on the T4 (sm_75) or its driver."""
    src = TMP / "llama-src"
    if not src.exists():
        repo = "https://github.com/ggml-org/llama.cpp"
        sh(f"git clone --depth 1 --branch {LLAMA_BUILD} {repo} {src}")
    sh(f"cmake -S {src} -B {src}/build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 "
       "-DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release")  # fmt: skip
    sh(f"cmake --build {src}/build --target llama-server -j {os.cpu_count()}")
    return next((src / "build").rglob("llama-server"))


def setup_model() -> Path:
    # more parallel chunks for the ~20 GB file
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(MODEL_REPO, MODEL_FILE, local_dir=TMP / "model"))


def gpu_mib() -> int:
    """Memory in use over all GPUs, in MiB."""
    query = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    out = subprocess.run(query, capture_output=True, text=True, check=True).stdout
    return sum(int(x) for x in out.split())


def start_server(server: Path, model: Path) -> subprocess.Popen:
    libs = {str(server.parent)}
    if TMP / "llama" in server.parents:  # the CUDA runtime tarball may unpack beside bin/
        libs |= {str(p.parent) for p in (TMP / "llama").rglob("lib*.so*")}
    path = ":".join([*sorted(libs), os.environ.get("LD_LIBRARY_PATH", "")])
    env = dict(os.environ, LD_LIBRARY_PATH=path)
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
                used = gpu_mib()
                say("server ready,", used, "MiB used on the GPUs")
                for line in (WORK / "llama-server.log").read_text(errors="replace").splitlines():
                    if any(k in line for k in ("CUDA", "offloaded", "buffer size")):
                        print("  ", line.strip(), flush=True)
                if used < 8 * 1024:  # the weights alone take several GiB per GPU
                    proc.terminate()
                    proc.wait(timeout=60)
                    raise RuntimeError("llama-server came up on the CPU")
                return proc
        except requests.RequestException:
            pass
        if proc.poll() is not None:
            raise RuntimeError("llama-server exited; see llama-server.log")
        time.sleep(10)
    raise TimeoutError("llama-server did not become ready")


def check_machine() -> None:
    """Stop early with a clear message when the session has no GPU or no internet."""
    try:
        urllib.request.urlopen("https://github.com", timeout=20)
        print("internet ok", flush=True)
    except OSError as e:
        print("no internet:", e, flush=True)
    if shutil.which("nvidia-smi") is None:
        raise SystemExit("no GPU in this session (accelerator not granted)")
    sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv")


def resume() -> None:
    """Copy replies from an earlier run (attached under /kaggle/input) into the working dir."""
    for name in ("raw.jsonl", "reviewed.jsonl", "fresh_raw.jsonl", "judged.jsonl"):
        dest = WORK / name
        prev = [p for p in Path("/kaggle/input").rglob(name) if INPUT not in p.parents]
        if prev and not dest.exists():
            dest.write_bytes(max(prev, key=lambda p: p.stat().st_size).read_bytes())
            print("resumed", name, "from", prev[0], flush=True)


def main() -> None:
    resume()
    check_machine()
    print("input", INPUT, sorted(p.name for p in INPUT.iterdir()), flush=True)
    package = find_package(INPUT)
    model = setup_model()
    say("model", model.name, f"{model.stat().st_size / 2**30:.1f} GiB")
    try:
        proc = start_server(setup_llama(), model)
    except RuntimeError:
        print((WORK / "llama-server.log").read_text()[-3000:], flush=True)
        print("prebuilt llama-server failed; building for sm_75", flush=True)
        proc = start_server(build_llama(), model)
    gen = [sys.executable, "-m", "mrl.synth.generate", "--workers", str(SLOTS)]
    env = dict(os.environ, PYTHONPATH=str(package), PYTHONUNBUFFERED="1")  # progress in the log
    snapshot = INPUT / "chunks_2025-12-31.jsonl"
    try:
        if "smoke" in STAGES:  # every stage on a few inputs: speed and drop rates
            run = [*gen, "--chunks", str(snapshot), "--out", str(WORK / "smoke.jsonl")]
            subprocess.run([*run, "--limit", "40"], env=env, check=True)
            run = [*gen, "--stage", "review", "--chunks", str(snapshot)]
            run += ["--raw", str(WORK / "smoke.jsonl"), "--out", str(WORK / "smoke_reviewed.jsonl")]
            subprocess.run(run, env=env, check=True)
            changed = INPUT / "changed_2025-12-31_2026-12-23.jsonl"
            run = [*gen, "--stage", "fresh", "--chunks", str(changed), "--limit", "16"]
            subprocess.run([*run, "--out", str(WORK / "smoke_fresh.jsonl")], env=env, check=True)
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
        if "judge" in STAGES:  # verdicts on model answers (mrl.judge), temperature 0
            run = [sys.executable, "-m", "mrl.judge", "judge", "--workers", str(SLOTS)]
            run += ["--jobs", str(INPUT / "jobs.jsonl"), "--out", str(WORK / "judged.jsonl")]
            subprocess.run(run, env=env, check=True)
    finally:
        proc.terminate()


if __name__ == "__main__":
    main()
