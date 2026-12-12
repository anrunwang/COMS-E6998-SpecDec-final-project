#!/bin/bash
#SBATCH --job-name=e3_batch_sweep
#SBATCH --time=0-04:00
#SBATCH --mem=48G
#SBATCH --cpus-per-gpu=4
#SBATCH --gres=gpu:A6000:1
#SBATCH --exclude=ins046,ins047,ins058,ins082,ins085,ins089
#SBATCH --output=logs/e3_%j.out
#SBATCH --error=logs/e3_%j.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

mkdir -p logs results/batch_sweep

SHARED_DIR="/insomnia001/depts/edu/COMSE6998_006_2026_3/aw3813/COMS-E6998-SpecDec-final-project"

ENV_DIR="$PWD/.vllm-env-cu129"
SHARED_PYTHON="$SHARED_DIR/.conda-env/bin/python"

# Reuse Anthony's cached model weights.
export HF_HUB_CACHE="$SHARED_DIR/.hf_cache/hub"
export HF_HOME="$PWD/.hf_cache"
export HF_HUB_OFFLINE=0

test -d "$HF_HUB_CACHE" || {
    echo "ERROR: Shared model cache not found"
    exit 1
}

export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false

echo "Node: $(hostname)"
echo "Started: $(date)"
echo "Shared model cache: $HF_HUB_CACHE"

nvidia-smi
df -h .

# Create an isolated environment.
if [ ! -x "$ENV_DIR/bin/python" ]; then
    "$SHARED_PYTHON" -m venv "$ENV_DIR"
fi

PYTHON="$ENV_DIR/bin/python"

# Install dependencies without retaining pip's download cache.
if ! "$PYTHON" -c "import vllm, datasets, tqdm" 2>/dev/null; then
    "$PYTHON" -m pip install --no-cache-dir uv

    "$PYTHON" -m uv pip install \
        --python "$PYTHON" \
        --no-cache \
        "vllm==0.32.0" datasets tqdm \
        --extra-index-url https://wheels.vllm.ai/0.32.0/cu129 \
        --torch-backend=cu129
fi

"$PYTHON" -m pip check

# Verify the environment and GPU.
"$PYTHON" -c "
import torch
import transformers
import vllm

print('PyTorch:', torch.__version__)
print('Transformers:', transformers.__version__)
print('vLLM:', vllm.__version__)
print('CUDA available:', torch.cuda.is_available())

assert torch.cuda.is_available()
"

# Record installed dependencies for reproducibility.
"$PYTHON" -m pip freeze > results/batch_sweep/environment.txt

MODE="${1:-smoke}"

if [ "$MODE" = "smoke" ]; then

    echo "Running baseline smoke test"

    "$PYTHON" batch_sweep.py \
        --batch-size 2 \
        --subset 4 \
        --max-new-tokens 16 \
        --output-dir results/batch_sweep/smoke

    echo "Running speculative smoke test"

    "$PYTHON" batch_sweep.py \
        --batch-size 2 \
        --speculative \
        --gamma 3 \
        --subset 4 \
        --max-new-tokens 16 \
        --output-dir results/batch_sweep/smoke

elif [ "$MODE" = "full" ]; then

    for B in 1 2 4 8 16 32; do

        echo "Running baseline: batch size $B"

        "$PYTHON" batch_sweep.py \
            --batch-size "$B"

        echo "Running speculative: batch size $B"

        "$PYTHON" batch_sweep.py \
            --batch-size "$B" \
            --speculative \
            --gamma 3

    done

else
    echo "Unknown mode: $MODE"
    exit 1
fi

echo "Finished: $(date)"