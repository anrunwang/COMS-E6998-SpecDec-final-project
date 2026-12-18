#!/bin/bash
#SBATCH --job-name=specdec_tinygemm
#SBATCH --time=0-04:00
#SBATCH --mem=32G
#SBATCH --cpus-per-gpu=4
#SBATCH --gres=gpu:A6000:1
#SBATCH --exclude=ins046,ins047,ins058,ins082,ins085,ins089
#SBATCH --output=results/logs/tinygemm_%j.out
#SBATCH --error=results/logs/tinygemm_%j.err

# TorchAO INT4 weight-only checkpoint with TinyGEMM qparams (src/specdec/quantize_tinygemm.py).
# From the repo root:
#   sbatch -A <account> -p <partition> scripts/run_quantize_tinygemm.sh [MODEL] [OUTPUT_DIR]
# Settings: GROUP_SIZE (default 128) and setup_env.sh's variables.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}" && source scripts/common.sh

MODEL="${1:-${MODEL:-meta-llama/Llama-3.1-8B-Instruct}}"
OUTPUT_DIR="${2:-models/${MODEL##*/}-tinygemm-W4A16}"
GROUP_SIZE="${GROUP_SIZE:-128}"

setup_env "$MODEL"
echo "TinyGEMM INT4: $MODEL -> $OUTPUT_DIR (group size $GROUP_SIZE) | job $JOB_ID on $(hostname) | $(date)"
check_gpu
"$PYTHON" -c "import torch; assert torch.cuda.is_bf16_supported(), 'BF16 is unavailable on this GPU'"
"$PYTHON" -m specdec.quantize_tinygemm --model "$MODEL" --output-dir "$OUTPUT_DIR" --group-size "$GROUP_SIZE"
echo "Done ($(date)): $OUTPUT_DIR"
