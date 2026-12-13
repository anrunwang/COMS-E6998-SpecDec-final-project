#!/bin/bash
#SBATCH --job-name=gptq_benchmark
#SBATCH --time=04:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:A6000:1
#SBATCH --output=logs/gptq_bench_%j.out
#SBATCH --error=logs/gptq_bench_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

# GPTQ BENCHMARK CHANGE: reuse the already-working GPTQ environment; skip setup_env.sh,
# which mistakes local checkpoint paths for Hub repositories.
EDU_DIR="/insomnia001/depts/edu/COMSE6998_006_2026_3/$USER"
PMG_DIR="/insomnia001/depts/pmg/users/$USER"
PYTHON="$EDU_DIR/miniforge_envs/hpml-gptq/bin/python"
export HF_HUB_CACHE="$PMG_DIR/huggingface_cache/hub"
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false

TARGET="$(pwd)/models/Llama-3.1-8B-Instruct-GPTQ-4bit-14375834"
DRAFT="meta-llama/Llama-3.2-1B-Instruct"
MODE="${1:-alone}"
[[ "$MODE" == "alone" || "$MODE" == "spec" ]] || { echo 'Usage: sbatch ... run_gptq_benchmark.sh alone|spec'; exit 2; }
[[ -f "$TARGET/gptq_manifest.json" ]] || { echo "Missing checkpoint at $TARGET"; exit 2; }
[[ -x "$PYTHON" ]] || { echo "Missing Python: $PYTHON"; exit 2; }
mkdir -p logs results/baseline

ARGS=(--model "$TARGET" --mode full --max-new-tokens 256 --warmup-runs 5 --measured-runs 1 --profile none)
if [[ "$MODE" == spec ]]; then
  ARGS+=(--draft "$DRAFT" --gamma 3)
fi
OUTPUT="results/baseline/GPTQ4_8B_${MODE}_full_${SLURM_JOB_ID}.json"

echo "GPU: $(hostname); mode=$MODE; target=$TARGET; Python=$PYTHON"
nvidia-smi
# GPTQ BENCHMARK CHANGE: failure here is reported early rather than after loading.
"$PYTHON" -c 'import torch, datasets, tqdm, transformers, optimum.gptq, gptqmodel; print("Dependencies OK",torch.__version__,transformers.__version__)'
"$PYTHON" baseline.py "${ARGS[@]}" --output "$OUTPUT"
echo "Finished benchmark: $OUTPUT"
