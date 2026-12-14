#!/bin/bash
#SBATCH --job-name=e4_gsm8k
#SBATCH --time=08:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:A6000:1
#SBATCH --output=logs/e4_gsm8k_%j.out
#SBATCH --error=logs/e4_gsm8k_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs results/gsm8k

EDU_DIR="/insomnia001/depts/edu/COMSE6998_006_2026_3/$USER"
PMG_DIR="/insomnia001/depts/pmg/users/$USER"
PYTHON="${PYTHON:-$EDU_DIR/specdec-final-reruns/.conda-env/bin/python}"
export HF_HUB_CACHE="$PMG_DIR/huggingface_cache/hub"
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
export TORCH_LOGS="recompiles,graph_breaks"

MODE="${1:-draft-compile}"
if [[ "$MODE" != "draft-compile" && "$MODE" != "eager" ]]; then
    echo "Usage: sbatch -A pmg run_e4_gsm8k.sh draft-compile|eager" >&2
    exit 2
fi

"$PYTHON" -c 'import lm_eval; from lm_eval.models.huggingface import HFLM; print("lm-eval:", lm_eval.__version__)'
"$PYTHON" eval_gsm8k_e4.py \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --draft meta-llama/Llama-3.2-1B-Instruct \
    --gamma 3 \
    --draft-optimization "$MODE" \
    --batch-size 1 \
    --max-gen-toks 1024 \
    --output "results/gsm8k/E4_1B_g3_${MODE}_${SLURM_JOB_ID}.json"
