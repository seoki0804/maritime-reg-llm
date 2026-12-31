#!/bin/bash
# vLLM OpenAI-compatible server for M7, run inside WSL2 (vLLM supports Linux only).
# The base model's linear layers are quantized to 4-bit NVFP4 at load (vLLM 0.36 dropped
# bitsandbytes; the LoRAs were trained on a 4-bit NF4 base) and the unified and five domain
# LoRAs are served by name, one per request.
#
#   wsl -d Ubuntu-24.04 -u root -- bash scripts/serve_vllm.sh            # base + 6 LoRAs
#   MERGED=models/<merged dir> wsl ... bash scripts/serve_vllm.sh        # a merged model alone
#
# The base model is read from a copy on the WSL disk (BASE_DIR): through the Windows mount (9P)
# vLLM read the checkpoint at about 2 MB/s.
#
# Environment: VLLM (venv, default /root/vllm), BASE_DIR (/root/models/<base>), HF_HOME (set it
# to the Windows Hugging Face cache, /mnt/c/Users/<user>/.cache/huggingface, if BASE_DIR is missing),
# QUANT (default nvfp4_weight_only), KV_MEM (KV cache bytes, default 700000000: about 5,300
# tokens; vLLM's suggestion for this GPU after the model, activations and CUDA graphs),
# GPU_UTIL (0.78: the start-up check of free memory; Windows keeps about 0.8 GB), MAX_LEN (4800:
# the longest synthetic prompt with five chunks is 4,430 tokens, plus 256 new tokens),
# MAX_SEQS (8 concurrent sequences: fewer CUDA graphs to capture), MAX_BATCHED (2048 tokens a
# step), MAX_LORAS (6), EXTRA (more flags).
set -euo pipefail
cd "$(dirname "$0")/.."
VLLM=${VLLM:-/root/vllm}
export HF_HUB_OFFLINE=1
# Kanana config fix (mrl.compat) in every vLLM process
export PYTHONPATH="$PWD/scripts/vllm_site:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
BASE=kakaocorp/kanana-1.5-2.1b-instruct-2505
BASE_DIR=${BASE_DIR:-/root/models/${BASE#*/}}
[ -d "$BASE_DIR" ] && BASE=$BASE_DIR
COMMON=(--quantization "${QUANT:-nvfp4_weight_only}" --max-model-len "${MAX_LEN:-4800}"
        --gpu-memory-utilization "${GPU_UTIL:-0.78}" --kv-cache-memory "${KV_MEM:-700000000}"
        --max-num-seqs "${MAX_SEQS:-8}"
        --max-num-batched-tokens "${MAX_BATCHED:-2048}" --port 8000 --seed 0)
if [ -n "${MERGED:-}" ]; then
  exec "$VLLM/bin/vllm" serve "$MERGED" --served-model-name merged --tokenizer "$BASE" \
    "${COMMON[@]}" ${EXTRA:-}
fi
LORAS=(unified="models/kanana-1.5-2.1b-instruct-2505__unified__raft__r16/adapter")
for d in navigation ship_safety environment seafarers shipping_port; do
  LORAS+=("$d=models/kanana-1.5-2.1b-instruct-2505__${d}__raft__r16/adapter")
done
exec "$VLLM/bin/vllm" serve "$BASE" --served-model-name kanana "${COMMON[@]}" \
  --enable-lora --max-lora-rank 16 --max-loras "${MAX_LORAS:-6}" \
  --lora-modules "${LORAS[@]}" ${EXTRA:-}
