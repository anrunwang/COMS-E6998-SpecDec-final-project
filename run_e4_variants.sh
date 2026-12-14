#!/bin/bash
#SBATCH --job-name=e4_variant
#SBATCH --time=08:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:A6000:1
#SBATCH --output=logs/e4_variant_%j.out
#SBATCH --error=logs/e4_variant_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs results/baseline

VARIANT="${1:-}"
SCOPE="${2:-full}"
case "$VARIANT" in
    draft-reduce-overhead|target-compile) ;;
    *) echo "Usage: sbatch -A pmg run_e4_variants.sh draft-reduce-overhead|target-compile full|test" >&2; exit 2 ;;
esac
case "$SCOPE" in
    full|test) ;;
    *) echo "SCOPE must be full or test" >&2; exit 2 ;;
esac

EDU_DIR="/insomnia001/depts/edu/COMSE6998_006_2026_3/$USER"
PMG_DIR="/insomnia001/depts/pmg/users/$USER"
PYTHON="${PYTHON:-$EDU_DIR/specdec-final-reruns/.conda-env/bin/python}"

export HF_HUB_CACHE="$PMG_DIR/huggingface_cache/hub"
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
export TORCH_LOGS="recompiles,graph_breaks"

[[ -f e4_speculative_variants.py ]] || { echo "Missing e4_speculative_variants.py" >&2; exit 1; }
[[ -f specdec_metrics.py ]] || { echo "Missing specdec_metrics.py" >&2; exit 1; }

EXTRA=()
WARMUP=5
if [[ "$SCOPE" == "test" ]]; then
    EXTRA+=(--subset 5)
    WARMUP=2
fi

OUTPUT="results/baseline/E4_1B_g3_${VARIANT}_${SCOPE}_${SLURM_JOB_ID}.json"

echo "E4 variant: $VARIANT; scope: $SCOPE; output: $OUTPUT"
echo "Python: $PYTHON"
nvidia-smi

"$PYTHON" e4_speculative_variants.py \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --draft meta-llama/Llama-3.2-1B-Instruct \
    --gamma 3 \
    --draft-optimization "$VARIANT" \
    --mode full \
    --max-new-tokens 256 \
    --warmup-runs "$WARMUP" \
    --measured-runs 1 \
    --output "$OUTPUT" \
    "${EXTRA[@]}"

echo "Completed E4 $VARIANT ($SCOPE); results: $OUTPUT"
