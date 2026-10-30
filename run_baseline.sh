#!/bin/bash
#SBATCH --job-name=specdec_baseline
#SBATCH --account=pmg
#SBATCH --time=0-4:00
#SBATCH --mem=64G
#SBATCH --cpus-per-gpu=4
#SBATCH --gres=gpu:A6000:1
#SBATCH --exclude=ins046,ins047,ins058,ins082,ins085
#SBATCH --output=logs/baseline_%j.out
#SBATCH --error=logs/baseline_%j.err

set -euo pipefail

# Move to the project repository
cd "/insomnia001/depts/pmg/users/pmt2117/pkgs/COMS-E6998-SpecDec-final-project"

echo "Working directory: $(pwd)"
test -f baseline.py || { echo "ERROR: baseline.py not found"; exit 1; }

# Project Python environment
PYTHON="/insomnia001/depts/pmg/users/pmt2117/miniforge3/envs/hpml-llm/bin/python"

# Hugging Face model cache
export HF_HUB_CACHE="/insomnia001/depts/pmg/users/pmt2117/huggingface_cache/hub"
mkdir -p "$HF_HUB_CACHE"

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
