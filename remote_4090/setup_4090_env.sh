#!/usr/bin/env bash
# Remote Linux RTX 4090 (24 GB) Environment Setup for V4 (M4-1 gsplat + M4-2/3 Qwen2.5-VL)
set -euo pipefail

echo "=== [1/4] Checking GPU & CUDA ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

ENV_NAME="${ENV_NAME:-rover3dgs_v4}"
PYTHON_VER="${PYTHON_VER:-3.10}"

if command -v conda >/dev/null 2>&1; then
    echo "=== [2/4] Creating/updating Conda env: ${ENV_NAME} (Python ${PYTHON_VER}) ==="
    eval "$(conda shell.bash hook)"
    if ! conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
        conda create -y -n "${ENV_NAME}" "python=${PYTHON_VER}"
    fi
    conda activate "${ENV_NAME}"
else
    echo "=== [2/4] Conda not found; using python3 venv ./.venv_v4 ==="
    python3 -m venv .venv_v4
    source .venv_v4/bin/activate
fi

echo "=== [3/4] Installing PyTorch (cu124), gsplat, and Qwen2.5-VL / LoRA stack ==="
pip install --upgrade pip wheel setuptools
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install numpy scipy matplotlib pillow requests tqdm pyyaml

# M4-1: Real 3DGS high-throughput CUDA tile rasterizer (500k~1.5M+ splats @ 100+ FPS)
pip install gsplat

# Optional Nerfstudio Splatfacto trainer for one-command COLMAP -> .ply training
if [[ "${INSTALL_NERFSTUDIO:-0}" == "1" ]]; then
    pip install nerfstudio
fi

# M4-2 / M4-3: Qwen2.5-VL-7B serving (vLLM) + HuggingFace Transformers + LoRA SFT (PEFT)
pip install "transformers>=4.49.0" "accelerate>=0.34.0" "peft>=0.13.0" qwen-vl-utils
if [[ "${INSTALL_VLLM:-1}" == "1" ]]; then
    pip install vllm
fi

echo "=== [4/4] Verifying installations ==="
python -c "
import torch
print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0))
import gsplat
print('gsplat:', getattr(gsplat, '__version__', 'installed'))
import transformers, peft
print('transformers:', transformers.__version__, 'peft:', peft.__version__)
"
echo "Done! Ready for M4-1 (3DGS training/rendering) and M4-2/M4-3 (Qwen2.5-VL-7B)."
