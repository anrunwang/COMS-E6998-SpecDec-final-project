#!/bin/bash
#SBATCH --job-name=gptq_gsm8k
#SBATCH --time=08:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:A6000:1
#SBATCH --output=logs/gptq_gsm8k_%j.out
#SBATCH --error=logs/gptq_gsm8k_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

EDU_DIR="/insomnia001/depts/edu/COMSE6998_006_2026_3/$USER"
PMG_DIR="/insomnia001/depts/pmg/users/$USER"
PYTHON="$EDU_DIR/miniforge_envs/hpml-gptq/bin/python"
export HF_HUB_CACHE="$PMG_DIR/huggingface_cache/hub"
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false

TARGET="$(pwd)/models/Llama-3.1-8B-Instruct-GPTQ-4bit-14375834"
DRAFT="meta-llama/Llama-3.2-1B-Instruct"
MODE="${1:-alone}"
[[ "$MODE" == alone || "$MODE" == spec ]] || { echo "Usage: sbatch run_gptq_gsm8k.sh alone|spec"; exit 2; }
[[ -f "$TARGET/gptq_manifest.json" ]] || { echo "Missing GPTQ target: $TARGET"; exit 2; }
mkdir -p logs results/gsm8k

"$PYTHON" -c 'import lm_eval; from lm_eval.models.huggingface import HFLM; print("lm-eval available:", lm_eval.__version__)'
ARGS=(--model "$TARGET" --batch-size 1 --max-gen-toks 1024 --output "results/gsm8k/GPTQ4_8B_${MODE}_gsm8k_${SLURM_JOB_ID}.json")
if [[ "$MODE" == spec ]]; then
    ARGS+=(--draft "$DRAFT" --gamma 3)
fi

echo "Starting full GSM8K evaluation: mode=$MODE target=$TARGET"
"$PYTHON" eval_gsm8k_pt_quant.py "${ARGS[@]}"
echo "Completed GSM8K: mode=$MODE"
