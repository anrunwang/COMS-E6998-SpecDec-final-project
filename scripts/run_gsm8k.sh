#!/bin/bash
#SBATCH --job-name=specdec_gsm8k
#SBATCH --time=0-08:00
#SBATCH --mem=32G
#SBATCH --cpus-per-gpu=4
#SBATCH --gres=gpu:A6000:1
#SBATCH --exclude=ins046,ins047,ins058,ins082,ins085,ins089
#SBATCH --output=results/logs/gsm8k_%j.out
#SBATCH --error=results/logs/gsm8k_%j.err

# GSM8K accuracy (src/specdec/eval_gsm8k.py) of a Hub model or a GPTQ checkpoint directory,
# alone or with a draft. From the repo root:
#   sbatch -A <account> -p <partition> scripts/run_gsm8k.sh [MODEL]
#   DRAFT=meta-llama/Llama-3.2-1B-Instruct GAMMA=3 DRAFT_OPT=draft-compile sbatch ... scripts/run_gsm8k.sh
# Settings: MODEL, DRAFT, GAMMA (default 3), DRAFT_OPT (eager | draft-compile | ...; needs DRAFT),
# DTYPE (bf16), LIMIT (first N problems), WANDB (1 logs to W&B), and setup_env.sh's variables.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}" && source scripts/common.sh

MODEL="${1:-${MODEL:-meta-llama/Llama-3.1-8B-Instruct}}"
DRAFT="${DRAFT:-}"
GAMMA="${GAMMA:-3}"
DRAFT_OPT="${DRAFT_OPT:-}"
DTYPE="${DTYPE:-bf16}"
LIMIT="${LIMIT:-}"
WANDB="${WANDB:-0}"

require_wandb_login
if [[ -n "$DRAFT" ]]; then setup_env "$MODEL" "$DRAFT"; else setup_env "$MODEL"; fi

NAME="${MODEL%/}"; NAME="${NAME##*/}"
ARGS=(--model "$MODEL" --dtype "$DTYPE")
if [[ -n "$DRAFT" ]]; then
    NAME="${DRAFT##*/}-to-${NAME}-g${GAMMA}"
    ARGS+=(--draft "$DRAFT" --gamma "$GAMMA")
    if [[ -n "$DRAFT_OPT" ]]; then
        [[ "$DRAFT_OPT" != "eager" ]] && NAME+="-${DRAFT_OPT}"
        ARGS+=(--draft-optimization "$DRAFT_OPT")
    fi
fi
[[ -n "$LIMIT" ]] && ARGS+=(--limit "$LIMIT")
[[ "$WANDB" == "1" ]] && ARGS+=(--wandb)

echo "GSM8K $NAME | job $JOB_ID on $(hostname) | $(date)"
check_gpu
"$PYTHON" -m specdec.eval_gsm8k "${ARGS[@]}" --output "results/gsm8k/gsm8k_${NAME}_${JOB_ID}.json"
echo "Done ($(date))"
