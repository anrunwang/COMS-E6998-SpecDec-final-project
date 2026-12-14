#!/bin/bash
#SBATCH --job-name=e6_quant_comp
#SBATCH --time=04:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:A6000:1
#SBATCH --output=logs/e6_%j.out
#SBATCH --error=logs/e6_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs results/e6

SCOPE="${1:-test}"
case "$SCOPE" in
  test) SUBSET=5; WARMUPS=2 ;;
  full) SUBSET=0; WARMUPS=5 ;;
  *) echo "Usage: sbatch run_e6.sh test|full" >&2; exit 2 ;;
esac

EDU_DIR="/insomnia001/depts/edu/COMSE6998_006_2026_3/$USER"
PMG_DIR="/insomnia001/depts/pmg/users/$USER"
RERUN_REPO="$EDU_DIR/specdec-final-reruns"
ENV_DIR="$RERUN_REPO/.conda-env"
PYTHON="$ENV_DIR/bin/python"
GPTQ_TARGET="$RERUN_REPO/models/Llama-3.1-8B-Instruct-GPTQ-4bit-14408045"

export HF_HUB_CACHE="$PMG_DIR/huggingface_cache/hub"
export SPEEDBENCH_DIR="$RERUN_REPO/data/speed_bench"
export CUDA_HOME="$ENV_DIR"
export PATH="$CUDA_HOME/bin:$PATH"
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false

test -x "$PYTHON" || { echo "Missing E2 Python: $PYTHON" >&2; exit 1; }
test -f "$GPTQ_TARGET/gptq_manifest.json" || { echo "Missing GPTQ checkpoint: $GPTQ_TARGET" >&2; exit 1; }
test -f "$SPEEDBENCH_DIR/qualitative.jsonl" || { echo "Missing corrected SPEED-Bench data: $SPEEDBENCH_DIR" >&2; exit 1; }
test -f e6_quantized_compiled_specdec.py || { echo "Missing E6 Python script" >&2; exit 1; }
test -f specdec_metrics.py || { echo "Missing specdec_metrics.py" >&2; exit 1; }

ARGS=()
if [[ "$SUBSET" -gt 0 ]]; then ARGS+=(--subset "$SUBSET"); fi

OUTPUT="results/e6/e6_compiled_1B_to_8B_GPTQ_g3_${SCOPE}_${SLURM_JOB_ID}.json"
echo "E6 $SCOPE | GPU $(hostname) | output $OUTPUT"
"$PYTHON" -c 'import torch, transformers; print("torch", torch.__version__, "transformers", transformers.__version__, "CUDA", torch.version.cuda)'
nvidia-smi

"$PYTHON" e6_quantized_compiled_specdec.py \
  --model "$GPTQ_TARGET" \
  --draft meta-llama/Llama-3.2-1B-Instruct \
  --gamma 3 \
  --compile-draft \
  --mode full \
  --max-new-tokens 256 \
  --warmup-runs "$WARMUPS" \
  --measured-runs 1 \
  --output "$OUTPUT" \
  "${ARGS[@]}"

echo "E6 completed: $OUTPUT"
