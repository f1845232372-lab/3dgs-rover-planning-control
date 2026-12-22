#!/usr/bin/env bash
# M4-2 Remote RTX 4090 Launcher: Serve Qwen2.5-VL-7B-Instruct (BF16) via OpenAI-compatible vLLM API
set -euo pipefail

MODEL_ID="${MODEL_ID:-Qwen/Qwen2.5-VL-7B-Instruct}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
GPU_UTIL="${GPU_UTIL:-0.78}"
MAX_LEN="${MAX_LEN:-4096}"
LORA_PATH="${LORA_PATH:-}"

echo "================================================================"
echo " Launching Qwen2.5-VL Slow-System Server on RTX 4090"
echo "   Model        : ${MODEL_ID}"
echo "   Endpoint     : http://${HOST}:${PORT}/v1/chat/completions"
echo "   GPU Util Cap : ${GPU_UTIL} (leaves VRAM headroom for gsplat)"
echo "   LoRA Adapter : ${LORA_PATH:-<none (Zero-Shot)>}"
echo "----------------------------------------------------------------"
echo " On local Windows PowerShell, forward port via SSH:"
echo "   ssh -N -L ${PORT}:127.0.0.1:${PORT} <user>@<4090-host>"
echo " Then run locally:"
echo "   python v4_closed_loop.py --vla-backend remote_api --vla-url http://127.0.0.1:${PORT}/v1/chat/completions"
echo "================================================================"

EXTRA_ARGS=()
if [[ -n "${LORA_PATH}" ]]; then
    EXTRA_ARGS+=(--enable-lora --lora-modules "rover-vla=${LORA_PATH}")
fi

exec vllm serve "${MODEL_ID}" \
    --host "${HOST}" \
    --port "${PORT}" \
    --dtype bfloat16 \
    --max-model-len "${MAX_LEN}" \
    --gpu-memory-utilization "${GPU_UTIL}" \
    --limit-mm-per-prompt '{"image": 2}' \
    "${EXTRA_ARGS[@]}"
