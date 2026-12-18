#!/bin/bash
#SBATCH --job-name=specdec_gptq
#SBATCH --time=0-02:00
#SBATCH --mem=48G
#SBATCH --cpus-per-gpu=4
#SBATCH --gres=gpu:A6000:1
#SBATCH --exclude=ins046,ins047,ins058,ins082,ins085,ins089
#SBATCH --output=results/logs/gptq_%j.out
#SBATCH --error=results/logs/gptq_%j.err

# GPTQ W4A16 checkpoint of the target (src/specdec/quantize_gptq.py), calibrated on
# SPEED-Bench throughput_1k. From the repo root:
#   sbatch -A <account> -p <partition> scripts/run_quantize.sh [MODEL]
# Output: models/<model>-GPTQ-4bit-<job>/; benchmark it with MODEL=<that path> (configs/gptq_sweep.env).
# Settings: SAMPLES (calibration prompts, default 256) and setup_env.sh's variables.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}" && source scripts/common.sh

MODEL="${1:-${MODEL:-meta-llama/Llama-3.1-8B-Instruct}}"
SAMPLES="${SAMPLES:-256}"
OUTPUT="models/${MODEL##*/}-GPTQ-4bit-${JOB_ID}"
mkdir -p models

setup_env "$MODEL"
echo "GPTQ: $MODEL -> $OUTPUT (calibration samples: $SAMPLES) | job $JOB_ID on $(hostname) | $(date)"
check_gpu
"$PYTHON" -m specdec.quantize_gptq --model "$MODEL" --output "$OUTPUT" --samples "$SAMPLES"
echo "Done ($(date)): $OUTPUT"
