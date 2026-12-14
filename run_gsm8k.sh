#!/bin/bash
#SBATCH --job-name=specdec_gsm8k
#SBATCH --time=0-06:00
#SBATCH --mem=32G
#SBATCH --cpus-per-gpu=4
#SBATCH --gres=gpu:A6000:1
#SBATCH --exclude=ins046,ins047,ins058,ins082,ins085,ins089
#SBATCH --output=logs/gsm8k_%j.out
#SBATCH --error=logs/gsm8k_%j.err

set -euo pipefail

# CUDA compiler for GPTQModel Marlin JIT extensions
export CUDA_HOME="$PWD/.conda-env"
export PATH="$CUDA_HOME/bin:$PATH"

# GSM8K accuracy (eval_gsm8k.py) of a Hub model or a GPTQ checkpoint directory.
# From the repo root:
#   sbatch -A edu -p short run_gsm8k.sh [MODEL]
#   DRAFT=meta-llama/Llama-3.2-1B-Instruct GAMMA=3 sbatch -A edu -p short run_gsm8k.sh [MODEL]
# Optional: LIMIT (first N problems), SHARED_DIR / WORK / ENV_DIR / PYTHON (see setup_env.sh).

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
test -f eval_gsm8k.py || { echo "ERROR: eval_gsm8k.py not found; submit from the repo root"; exit 1; }
mkdir -p logs results/gsm8k

export OMP_NUM_THREADS=4
MODEL="${1:-meta-llama/Llama-3.1-8B-Instruct}"
DRAFT="${DRAFT:-}"
GAMMA="${GAMMA:-3}"
LIMIT="${LIMIT:-}"
JOB_ID="${SLURM_JOB_ID:-local}"

MODELS=("$MODEL")
[[ -n "$DRAFT" ]] && MODELS+=("$DRAFT")
source ./setup_env.sh

NAME="${MODEL%/}"; NAME="${NAME##*/}"
ARGS=(--model "$MODEL")
if [[ -n "$DRAFT" ]]; then
    NAME="${DRAFT##*/}-to-${NAME}-g${GAMMA}"
    ARGS+=(--draft "$DRAFT" --gamma "$GAMMA")
fi
[[ -n "$LIMIT" ]] && ARGS+=(--limit "$LIMIT")

echo "Job $JOB_ID on $(hostname), $(date): GSM8K $NAME"
"$PYTHON" eval_gsm8k.py "${ARGS[@]}" --output "results/gsm8k/gsm8k_${NAME}_${JOB_ID}.json"
echo "Done ($(date))"
