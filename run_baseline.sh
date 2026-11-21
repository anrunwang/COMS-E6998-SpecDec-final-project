#!/bin/bash
#SBATCH --job-name=specdec_baseline
#SBATCH --time=0-4:00
#SBATCH --mem=64G
#SBATCH --cpus-per-gpu=4
#SBATCH --gres=gpu:A6000:1
#SBATCH --exclude=ins046,ins047,ins058,ins082,ins085
#SBATCH --output=logs/baseline_%j.out
#SBATCH --error=logs/baseline_%j.err

set -euo pipefail

# Account and partition are not hard-coded so anyone on the team can submit.
# Pass them on the command line from the repo root, e.g.:
#   sbatch -A edu -p short run_baseline.sh [MODEL] [smoke|full]
#   sbatch -A pmg run_baseline.sh [MODEL] [smoke|full]

# Run from the directory the job was submitted from (the repo root)
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

echo "Working directory: $(pwd)"
test -f baseline.py || { echo "ERROR: baseline.py not found; submit from the repo root"; exit 1; }
mkdir -p logs results/baseline

# Project Python environment: override with PYTHON=/path/to/python, otherwise
# use the python on PATH (activate the hpml-llm conda env before sbatch).
PYTHON="${PYTHON:-python}"
echo "Python: $(command -v "$PYTHON")"

# Hugging Face model cache: honor an existing HF_HUB_CACHE/HF_HOME, else HF default
if [[ -n "${HF_HUB_CACHE:-}" ]]; then
    mkdir -p "$HF_HUB_CACHE"
fi

# Avoid excessive CPU threading
export OMP_NUM_THREADS=4

# PT change 1: Allow the model and benchmark mode to be chosen when submitting the job
MODEL="${1:-meta-llama/Llama-3.1-8B-Instruct}"
MODE="${2:-smoke}"

if [[ "$MODE" != "smoke" && "$MODE" != "full" ]]; then
    echo "ERROR: Mode must be smoke or full"
    exit 1
fi

# PT change 1: Use shorter benchmark settings for smoke tests
if [[ "$MODE" == "smoke" ]]; then
    MAX_NEW_TOKENS=16
    WARMUP_RUNS=1
    MEASURED_RUNS=1
else
    MAX_NEW_TOKENS=256
    WARMUP_RUNS=5
    MEASURED_RUNS=1
fi

# PT change 1: Give each model and job its own output file
MODEL_NAME="${MODEL##*/}"
OUTPUT="results/baseline/${MODEL_NAME}_${MODE}_${SLURM_JOB_ID}.json"

# Print job information
echo "========================================"
echo "Speculative Decoding Baseline"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Start time: $(date)"
echo "Model: $MODEL"
echo "Mode: $MODE"
echo "Maximum new tokens: $MAX_NEW_TOKENS"
echo "Warmup runs: $WARMUP_RUNS"
echo "Measured runs: $MEASURED_RUNS"
echo "========================================"

# Verify GPU allocation
nvidia-smi

# Verify CUDA and GPU type
"$PYTHON" -c "
import torch

assert torch.cuda.is_available(), 'CUDA is unavailable'

gpu_name = torch.cuda.get_device_name(0)
gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3

print('PyTorch:', torch.__version__)
print('GPU:', gpu_name)
print('GPU memory (GiB):', round(gpu_memory, 2))

assert 'A6000' in gpu_name.upper(), f'Expected A6000, received {gpu_name}'
"

# PT change 1: Run the benchmark with configurable settings and W&B logging
"$PYTHON" baseline.py \
    --model "$MODEL" \
    --mode "$MODE" \
    --max-new-tokens "$MAX_NEW_TOKENS" \
    --warmup-runs "$WARMUP_RUNS" \
    --measured-runs "$MEASURED_RUNS" \
    --output "$OUTPUT" \
    --wandb

echo "========================================"
echo "Baseline completed successfully"
echo "End time: $(date)"
echo "Results: $OUTPUT"
echo "========================================"
