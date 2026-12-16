#!/bin/bash
#SBATCH --job-name=specdec_compile
#SBATCH --time=0-04:00
#SBATCH --mem=32G
#SBATCH --cpus-per-gpu=4
#SBATCH --gres=gpu:A6000:1
#SBATCH --exclude=ins046,ins047,ins058,ins082,ins085,ins089
#SBATCH --output=logs/compile_%j.out
#SBATCH --error=logs/compile_%j.err

set -euo pipefail

# Compilation benchmark (bench_compile.py): eager vs torch.compile / CUDA graphs with the
# custom engine. From the repo root:
#   DRAFT=meta-llama/Llama-3.2-1B-Instruct SMOKE=1 sbatch -A edu -p short run_compile_bench.sh [MODEL]
#   DRAFT=meta-llama/Llama-3.2-1B-Instruct TARGET_ALONE=1 sbatch -A edu -p short run_compile_bench.sh [MODEL]
# The default configs with TARGET_ALONE=1 take ~2.5 h (estimate); the 4 h limit leaves room.
#
# Optional environment variables:
#   DRAFT          draft model; unset = target alone only
#   GAMMA          draft tokens per round (default 4)
#   DTYPE          fp16 (default) | bf16  (MODEL may be a GPTQ checkpoint directory)
#   PER_CATEGORY   prompts per SPEED-Bench category (default 2 -> 22 prompts)
#   MAX_NEW_TOKENS new tokens per generation (default 256)
#   RUNS           measured runs per prompt (default 3)
#   CONFIGS        comma-separated configs (default: hf, eager-dynamic, eager-static,
#                  compile-default, compile-reduce-overhead; see bench_compile.py)
#   FULLGRAPH      1 compiles with fullgraph=True (graph breaks become errors)
#   TARGET_ALONE   1 also runs every config without the draft
#   SMOKE          1 runs a quick check (3 prompts, 32 tokens, 1 run, eager vs compiled)
#   WANDB          1 logs the summary table to W&B (default 0)
#   SHARED_DIR, WORK, ENV_DIR, HF_HUB_CACHE, PYTHON: see setup_env.sh

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
test -f bench_compile.py || { echo "ERROR: bench_compile.py not found; submit from the repo root"; exit 1; }
mkdir -p logs results/compile
export OMP_NUM_THREADS=4

MODEL="${1:-meta-llama/Llama-3.1-8B-Instruct}"
DRAFT="${DRAFT:-}"
JOB_ID="${SLURM_JOB_ID:-local}"

if [[ "${WANDB:-0}" == "1" && -z "${WANDB_API_KEY:-}" ]] && ! grep -qs "api.wandb.ai" ~/.netrc; then
    echo "ERROR: W&B is not logged in. Run 'wandb login' once on the login node, or submit with WANDB=0."
    exit 1
fi

MODELS=("$MODEL")
[[ -n "$DRAFT" ]] && MODELS+=("$DRAFT")
source ./setup_env.sh
# Inductor's compile cache defaults to node-local /tmp; keep it with the job's other caches
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$WORK/.inductor_cache}"
# gptqmodel builds its Marlin kernel with torch's cpp_extension, which finds nvcc through
# CUDA_HOME: use the environment's own CUDA toolkit when it has one (as gptq-native runs do)
if [[ -z "${CUDA_HOME:-}" && -x "$(dirname "$PYTHON")/nvcc" ]]; then
    export CUDA_HOME="$(dirname "$(dirname "$PYTHON")")"
fi

ARGS=(--model "$MODEL" --gamma "${GAMMA:-4}" --dtype "${DTYPE:-fp16}")
[[ -n "$DRAFT" ]] && ARGS+=(--draft "$DRAFT")
[[ -n "${PER_CATEGORY:-}" ]] && ARGS+=(--per-category "$PER_CATEGORY")
[[ -n "${MAX_NEW_TOKENS:-}" ]] && ARGS+=(--max-new-tokens "$MAX_NEW_TOKENS")
[[ -n "${RUNS:-}" ]] && ARGS+=(--runs "$RUNS")
[[ -n "${CONFIGS:-}" ]] && ARGS+=(--configs "$CONFIGS")
[[ "${FULLGRAPH:-0}" == "1" ]] && ARGS+=(--fullgraph)
[[ "${TARGET_ALONE:-0}" == "1" ]] && ARGS+=(--target-alone)
[[ "${SMOKE:-0}" == "1" ]] && ARGS+=(--smoke)
[[ "${WANDB:-0}" == "1" ]] && ARGS+=(--wandb)

echo "========================================"
echo "Compilation benchmark"
echo "Job ID: $JOB_ID   Node: $(hostname)   Start: $(date)"
echo "Python: $PYTHON"
echo "Inductor cache: $TORCHINDUCTOR_CACHE_DIR"
echo "Arguments: ${ARGS[*]}"
echo "========================================"
nvidia-smi
"$PYTHON" -c "
import torch
assert torch.cuda.is_available(), 'CUDA is unavailable'
name = torch.cuda.get_device_name(0)
print('PyTorch:', torch.__version__, 'GPU:', name)
assert 'A6000' in name.upper(), f'Expected A6000, received {name}'
"

"$PYTHON" bench_compile.py "${ARGS[@]}"

echo "========================================"
echo "Compilation benchmark completed: $(date)"
echo "========================================"
