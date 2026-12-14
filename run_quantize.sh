#!/bin/bash
#SBATCH --job-name=specdec_gptq
#SBATCH --time=0-02:00
#SBATCH --mem=48G
#SBATCH --cpus-per-gpu=4
#SBATCH --gres=gpu:A6000:1
#SBATCH --exclude=ins046,ins047,ins058,ins082,ins085,ins089
#SBATCH --output=logs/gptq_%j.out
#SBATCH --error=logs/gptq_%j.err

set -euo pipefail

# GPTQ W4A16 checkpoint of the target, calibrated on SPEED-Bench throughput_1k.
# From the repo root:
#   sbatch -A edu -p short run_quantize.sh [MODEL]
# Output: models/<model>-GPTQ-4bit-<job>/ (benchmark it with run_baseline.sh <that path> full).
# Optional: SAMPLES (default 256), SHARED_DIR / WORK / ENV_DIR / PYTHON (see setup_env.sh).

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
test -f quantize_gptq.py || { echo "ERROR: quantize_gptq.py not found; submit from the repo root"; exit 1; }
mkdir -p logs models

export OMP_NUM_THREADS=4
MODEL="${1:-meta-llama/Llama-3.1-8B-Instruct}"
SAMPLES="${SAMPLES:-256}"
OUTPUT="models/${MODEL##*/}-GPTQ-4bit-${SLURM_JOB_ID:-local}"

MODELS=("$MODEL")
source ./setup_env.sh

echo "Job $SLURM_JOB_ID on $(hostname), $(date)"
echo "Model: $MODEL -> $OUTPUT (calibration samples: $SAMPLES)"
nvidia-smi --query-gpu=name,memory.total --format=csv

"$PYTHON" quantize_gptq.py --model "$MODEL" --output "$OUTPUT" --samples "$SAMPLES"
echo "Done: $OUTPUT ($(date))"
