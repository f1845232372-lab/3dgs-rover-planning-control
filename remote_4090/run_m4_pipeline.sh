#!/usr/bin/env bash
# One-command resumable M4 end-to-end pipeline for remote Linux RTX 4090 (24 GB).
# Runs: Zero-Shot Baseline -> Expert Data Collection -> LoRA SFT + Eval ->
#       DAgger Round 1 + LoRA Continuation -> Final Single-Variable Ablation + Report.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export CUDA_VISIBLE_DEVICES="${GPU_ID:-0}"

MODEL_ID="${MODEL_ID:-Qwen/Qwen2.5-VL-3B-Instruct}"
ENV_NAME="${ENV_NAME:-rover3dgs_v4}"
RENDERER="${RENDERER:-auto}"
EXPERT_EPS="${EXPERT_EPS:-40}"
DAGGER_EPS="${DAGGER_EPS:-16}"
MC_EPS="${MC_EPS:-8}"
SFT_EPOCHS="${SFT_EPOCHS:-2}"
DAGGER_EPOCHS="${DAGGER_EPOCHS:-2}"
RUN_TAG="${RUN_TAG:-}"
FORCE="${FORCE:-0}"

if [[ -n "${RUN_TAG}" ]]; then
    DATA_DIR="data/vla_dataset_${RUN_TAG}"
    SFT_CKPT="checkpoints/vla_sft_lora_${RUN_TAG}"
    DAG_CKPT="checkpoints/vla_dagger_r1_lora_${RUN_TAG}"
    ABL_DIR="outputs/m4_ablation_${RUN_TAG}"
else
    DATA_DIR="data/vla_dataset"
    SFT_CKPT="checkpoints/vla_sft_lora"
    DAG_CKPT="checkpoints/vla_dagger_r1_lora"
    ABL_DIR="outputs/m4_ablation"
fi

if command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
    if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
        conda activate "${ENV_NAME}"
    fi
fi

mkdir -p "${DATA_DIR}" checkpoints "${ABL_DIR}"

echo "================================================================"
echo " V4 / M4 One-Command End-to-End Pipeline (RTX 4090 / Colab L4)"
echo "   Repo Root      : ${REPO_ROOT}"
echo "   Model          : ${MODEL_ID}"
echo "   Run Tag        : ${RUN_TAG:-<default>}"
echo "   Data / Abl Dir : ${DATA_DIR}  |  ${ABL_DIR}"
echo "   Renderer       : ${RENDERER}"
echo "   CUDA Device    : ${CUDA_VISIBLE_DEVICES}"
echo "   HF Endpoint    : ${HF_ENDPOINT}"
echo "   Expert/DAgger  : ${EXPERT_EPS} / ${DAGGER_EPS} episodes"
echo "   Monte-Carlo    : ${MC_EPS} episodes per ablation group"
echo "   Epochs SFT/DAG : ${SFT_EPOCHS} / ${DAGGER_EPOCHS}"
echo "   Force Rerun    : ${FORCE}"
echo "================================================================"

# Stage 1: Zero-Shot Baseline Monte-Carlo
if [[ "${FORCE}" == "1" || ! -f "${ABL_DIR}/zero_shot/v4_monte_carlo_summary.json" ]]; then
    echo ">>> [Stage 1/5] Zero-Shot VLM Baseline (Monte-Carlo x${MC_EPS})"
    python -u v4_closed_loop.py \
        --vla-backend local_hf \
        --vla-model "${MODEL_ID}" \
        --renderer "${RENDERER}" \
        --async-mode sim_delayed \
        --sim-latency 0.80 \
        --monte-carlo "${MC_EPS}" \
        --dynamic-obstacles \
        --out-dir "${ABL_DIR}/zero_shot"
else
    echo ">>> [Stage 1/5] Skipping Zero-Shot Baseline (already exists; set FORCE=1 to rerun)"
fi

# Stage 2: Automated Expert Dataset Collection
if [[ "${FORCE}" == "1" || ! -f "${DATA_DIR}/train.jsonl" ]]; then
    echo ">>> [Stage 2/5] Automated Expert Trajectory Collection (${EXPERT_EPS} episodes)"
    python -u collect_expert_data.py \
        --mode expert \
        --num-episodes "${EXPERT_EPS}" \
        --scenes warehouse courtyard \
        --renderer "${RENDERER}" \
        --out-dir "${DATA_DIR}"
else
    echo ">>> [Stage 2/5] Skipping Expert Collection (${DATA_DIR}/train.jsonl exists)"
fi

# Stage 3: LoRA SFT + Offline Validation + SFT-VLA Monte-Carlo
if [[ "${FORCE}" == "1" || ! -f "${SFT_CKPT}/adapter_config.json" ]]; then
    echo ">>> [Stage 3a/5] Dataset Dry-Run Validation & LoRA SFT Training"
    python -u remote_4090/train_vla_lora.py --dry-run \
        --data-root "${DATA_DIR}" \
        --train-jsonl "${DATA_DIR}/train.jsonl" \
        --val-jsonl "${DATA_DIR}/val.jsonl"
    python -u remote_4090/train_vla_lora.py \
        --model-id "${MODEL_ID}" \
        --data-root "${DATA_DIR}" \
        --train-jsonl "${DATA_DIR}/train.jsonl" \
        --val-jsonl "${DATA_DIR}/val.jsonl" \
        --epochs "${SFT_EPOCHS}" \
        --out-dir "${SFT_CKPT}"
else
    echo ">>> [Stage 3a/5] Skipping LoRA SFT Training (${SFT_CKPT} exists)"
fi

if [[ "${FORCE}" == "1" || ! -f "${ABL_DIR}/sft_vla/v4_monte_carlo_summary.json" ]]; then
    echo ">>> [Stage 3b/5] SFT-VLA Closed-Loop Evaluation (Monte-Carlo x${MC_EPS})"
    python -u v4_closed_loop.py \
        --vla-backend local_hf \
        --vla-model "${MODEL_ID}" \
        --lora-path "${SFT_CKPT}" \
        --renderer "${RENDERER}" \
        --async-mode sim_delayed \
        --sim-latency 0.80 \
        --monte-carlo "${MC_EPS}" \
        --dynamic-obstacles \
        --out-dir "${ABL_DIR}/sft_vla"
else
    echo ">>> [Stage 3b/5] Skipping SFT-VLA Monte-Carlo (already exists)"
fi

# Stage 4: DAgger Round 1 Corrective Collection + LoRA Continuation
if [[ "${FORCE}" == "1" || ! -f "${DATA_DIR}/train_dagger_r1.jsonl" ]]; then
    echo ">>> [Stage 4a/5] DAgger Round 1 Collection (${DAGGER_EPS} episodes under CBF-QP shield + sim_delayed)"
    python -u collect_expert_data.py \
        --mode dagger \
        --dagger-round 1 \
        --num-episodes "${DAGGER_EPS}" \
        --scenes warehouse courtyard \
        --vla-backend local_hf \
        --vla-model "${MODEL_ID}" \
        --lora-path "${SFT_CKPT}" \
        --renderer "${RENDERER}" \
        --sim-latency 0.64 \
        --max-unmapped 1 \
        --out-dir "${DATA_DIR}"
else
    echo ">>> [Stage 4a/5] Skipping DAgger Round 1 Collection (${DATA_DIR}/train_dagger_r1.jsonl exists)"
fi

if [[ "${FORCE}" == "1" || ! -f "${DAG_CKPT}/adapter_config.json" ]]; then
    echo ">>> [Stage 4b/5] DAgger Round 1 LoRA Continuation Training (lr=5e-5)"
    python -u remote_4090/train_vla_lora.py \
        --model-id "${MODEL_ID}" \
        --resume-lora "${SFT_CKPT}" \
        --data-root "${DATA_DIR}" \
        --train-jsonl "${DATA_DIR}/train_dagger_r1.jsonl" \
        --val-jsonl "${DATA_DIR}/val.jsonl" \
        --epochs "${DAGGER_EPOCHS}" \
        --lr 5e-5 \
        --out-dir "${DAG_CKPT}"
else
    echo ">>> [Stage 4b/5] Skipping DAgger Round 1 Training (${DAG_CKPT} exists)"
fi

# Stage 5: Final Single-Variable Safety Ablation (CBF ON vs OFF) + Summary Report
if [[ "${FORCE}" == "1" || ! -f "${ABL_DIR}/dagger_vla_cbf_on/v4_monte_carlo_summary.json" ]]; then
    echo ">>> [Stage 5a/5] DAgger-VLA + CBF-QP ON (Monte-Carlo x${MC_EPS})"
    python -u v4_closed_loop.py \
        --vla-backend local_hf \
        --vla-model "${MODEL_ID}" \
        --lora-path "${DAG_CKPT}" \
        --renderer "${RENDERER}" \
        --async-mode sim_delayed \
        --sim-latency 0.80 \
        --monte-carlo "${MC_EPS}" \
        --dynamic-obstacles \
        --out-dir "${ABL_DIR}/dagger_vla_cbf_on"
else
    echo ">>> [Stage 5a/5] Skipping DAgger-VLA + CBF ON (already exists)"
fi

if [[ "${FORCE}" == "1" || ! -f "${ABL_DIR}/dagger_vla_cbf_off/v4_monte_carlo_summary.json" ]]; then
    echo ">>> [Stage 5b/5] DAgger-VLA + CBF-QP OFF (Monte-Carlo x${MC_EPS})"
    python -u v4_closed_loop.py \
        --vla-backend local_hf \
        --vla-model "${MODEL_ID}" \
        --lora-path "${DAG_CKPT}" \
        --renderer "${RENDERER}" \
        --async-mode sim_delayed \
        --sim-latency 0.80 \
        --monte-carlo "${MC_EPS}" \
        --dynamic-obstacles \
        --no-cbf \
        --out-dir "${ABL_DIR}/dagger_vla_cbf_off"
else
    echo ">>> [Stage 5b/5] Skipping DAgger-VLA + CBF OFF (already exists)"
fi

echo ">>> [Stage 5c/5] Generating Final Ablation Report & Comparison Chart"
python -u remote_4090/summarize_m4_ablation.py \
    --ablation-dir "${ABL_DIR}" \
    --sft-eval "${SFT_CKPT}/eval_metrics.json" \
    --dagger-eval "${DAG_CKPT}/eval_metrics.json"

echo "================================================================"
echo " Pipeline Complete!"
echo "   Report : ${ABL_DIR}/M4_FINAL_REPORT.md"
echo "   Chart  : ${ABL_DIR}/m4_ablation_comparison.png"
echo "   LoRA   : ${SFT_CKPT}  |  ${DAG_CKPT}"
echo "================================================================"
