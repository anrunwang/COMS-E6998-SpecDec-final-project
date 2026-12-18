#!/bin/bash
#SBATCH --job-name=e3_batch_sweep
#SBATCH --time=0-04:00
#SBATCH --mem=48G
#SBATCH --cpus-per-gpu=4
#SBATCH --gres=gpu:A6000:1
#SBATCH --exclude=ins046,ins047,ins058,ins082,ins085,ins089
#SBATCH --output=results/logs/e3_%j.out
#SBATCH --error=results/logs/e3_%j.err

# E3: vLLM batch-size sweep, 8B alone vs 1B -> 8B at gamma 3 (src/specdec/batch_sweep.py).
# vLLM needs a newer torch than requirements.txt, so this job keeps its own environment
# (VLLM_ENV_DIR, built on first use). From the repo root:
#   sbatch -A <account> -p <partition> scripts/run_batch_sweep.sh smoke
#   sbatch -A <account> -p <partition> scripts/run_batch_sweep.sh full <1|2|4|8|16|32>
# Settings: VLLM_ENV_DIR (default $BASE/.vllm-env-cu129), HF_HUB_CACHE, SPEEDBENCH_DIR, WORK, SHARED_DIR.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}" && source scripts/common.sh
base_dirs
export TOKENIZERS_PARALLELISM=false

MODE="${1:-smoke}"
VLLM_ENV_DIR="${VLLM_ENV_DIR:-$BASE/.vllm-env-cu129}"
PYTHON="$VLLM_ENV_DIR/bin/python"
mkdir -p results/batch_sweep

if [[ ! -x "$PYTHON" ]]; then
    echo "[setup] Creating the vLLM environment at $VLLM_ENV_DIR"
    # Python 3.11 from the main environment (setup_env.sh) when there is one
    SEED_PYTHON="$BASE/.conda-env/bin/python"
    [[ -x "$SEED_PYTHON" ]] || SEED_PYTHON=python3.11
    "$SEED_PYTHON" -m venv "$VLLM_ENV_DIR"
fi
if ! "$PYTHON" -c "import vllm, datasets, tqdm" 2>/dev/null; then
    "$PYTHON" -m pip install --no-cache-dir uv
    "$PYTHON" -m uv pip install --python "$PYTHON" --no-cache \
        "vllm==0.32.0" datasets tqdm \
        --extra-index-url https://wheels.vllm.ai/0.32.0/cu129 --torch-backend=cu129
fi
"$PYTHON" -m pip check
"$PYTHON" -c "import torch, transformers, vllm; print('PyTorch', torch.__version__, '| transformers', transformers.__version__, '| vLLM', vllm.__version__)"
check_gpu
"$PYTHON" -m pip freeze > results/batch_sweep/environment.txt

run_pair() {
    local B="$1" OUT="results/batch_sweep/full/b$1"
    mkdir -p "$OUT"
    echo "Batch size $B -> $OUT ($(date))"
    "$PYTHON" -m specdec.batch_sweep --mode full --batch-size "$B" --output-dir "$OUT"
    "$PYTHON" -m specdec.batch_sweep --mode full --batch-size "$B" --speculative --gamma 3 --output-dir "$OUT"
}

case "$MODE" in
    smoke)
        for spec in "" "--speculative --gamma 3"; do
            # shellcheck disable=SC2086
            "$PYTHON" -m specdec.batch_sweep --mode smoke --batch-size 2 --subset 4 --max-new-tokens 16 \
                --output-dir results/batch_sweep/smoke $spec
        done ;;
    full)
        case "${2:-}" in
            1|2|4|8|16|32) run_pair "$2" ;;
            *) echo "ERROR: give one batch size: scripts/run_batch_sweep.sh full <1|2|4|8|16|32>" >&2; exit 1 ;;
        esac ;;
    *) echo "ERROR: MODE must be smoke or full" >&2; exit 1 ;;
esac
echo "Finished: $(date)"
