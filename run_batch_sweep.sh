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

ENV_DIR="/insomnia001/depts/edu/COMSE6998_006_2026_3/rs3166/COMS-E6998-SpecDec-final-project/.vllm-env-cu129"
SHARED_PYTHON="$SHARED_DIR/.conda-env/bin/python"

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

# Create isolated environment.
if [ ! -x "$ENV_DIR/bin/python" ]; then
    "$SHARED_PYTHON" -m venv "$ENV_DIR"
fi

PYTHON="$ENV_DIR/bin/python"

# Install dependencies if needed.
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

# Verify environment and GPU.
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

"$PYTHON" -m pip freeze > results/batch_sweep/environment.txt

MODE="${1:-smoke}"

run_pair() {
    local B="$1"
    local OUT="results/batch_sweep/full/b${B}"

    mkdir -p "$OUT"

    echo "========================================"
    echo "Full SPEED-Bench sweep: batch size $B"
    echo "Output directory: $OUT"
    echo "Started: $(date)"
    echo "========================================"

    echo "Running baseline B=$B"

    "$PYTHON" batch_sweep.py \
        --mode full \
        --batch-size "$B" \
        --output-dir "$OUT"

    echo "Running speculative B=$B"

    "$PYTHON" batch_sweep.py \
        --mode full \
        --batch-size "$B" \
        --speculative \
        --gamma 3 \
        --output-dir "$OUT"

    echo "Completed B=$B at $(date)"
}

if [ "$MODE" = "smoke" ]; then

    echo "Running baseline smoke test"

    "$PYTHON" batch_sweep.py \
        --mode smoke \
        --batch-size 2 \
        --subset 4 \
        --max-new-tokens 16 \
        --output-dir results/batch_sweep/smoke

    echo "Running speculative smoke test"

    "$PYTHON" batch_sweep.py \
        --mode smoke \
        --batch-size 2 \
        --speculative \
        --gamma 3 \
        --subset 4 \
        --max-new-tokens 16 \
        --output-dir results/batch_sweep/smoke

elif [ "$MODE" = "full" ]; then

    if [ "$#" -lt 2 ]; then
        echo "ERROR: Specify one batch size for a full run."
        echo "Usage: sbatch run_batch_sweep.sh full <1|2|4|8|16|32>"
        exit 1
    fi

    B="$2"

    case "$B" in
        1|2|4|8|16|32)
            run_pair "$B"
            ;;
        *)
            echo "ERROR: Unsupported batch size: $B"
            exit 1
            ;;
    esac

else
    echo "Unknown mode: $MODE"
    echo "Usage: sbatch run_batch_sweep.sh smoke"
    echo "   or: sbatch run_batch_sweep.sh full <1|2|4|8|16|32>"
    exit 1
fi

echo "Finished: $(date)"
