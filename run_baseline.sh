#!/bin/bash
#SBATCH --job-name=specdec_baseline
#SBATCH --time=0-04:00
#SBATCH --mem=32G
#SBATCH --cpus-per-gpu=4
#SBATCH --gres=gpu:A6000:1
#SBATCH --exclude=ins046,ins047,ins058,ins082,ins085,ins089
#SBATCH --output=logs/baseline_%j.out
#SBATCH --error=logs/baseline_%j.err

set -euo pipefail

# Account and partition are not hard-coded so anyone on the team can submit.
# Pass them on the command line from the repo root, e.g.:
#   sbatch -A edu -p short run_baseline.sh [MODEL] [smoke|full]
#   sbatch -A pmg run_baseline.sh [MODEL] [smoke|full]
#
# Optional environment variables (pass them before sbatch, e.g. DRAFT=... sbatch ...):
#   DRAFT    draft model for speculative decoding (R2); unset = model alone (R0/R1)
#   GAMMA    speculation length with DRAFT (default 4)
#   DTYPE    fp16 (default) | bf16  (a GPTQ checkpoint directory as MODEL runs with Marlin)
#   ENGINE   hf (default: transformers generate) | custom (specdec_engine.py, same tokens)
#   CACHE    dynamic (default) | static  (ENGINE=custom only)
#   MAX_CACHE_LEN  static cache size in tokens (default: longest prompt + max new tokens)
#   COMPILE  torch.compile mode for decode steps: default | reduce-overhead | max-autotune |
#            max-autotune-no-cudagraphs  (ENGINE=custom CACHE=static only; unset = eager)
#   SUBSET   keep only the first N prompts (e.g. 100 for variance repeats)
#   RUNS     measured runs per prompt (default: 5 in full, 1 in smoke)
#   PROFILE  none | torch | nsys  (profiling pass on a few prompts before the measured runs)
#   WANDB    1 (default) logs to W&B; 0 skips it
#   WANDB_GROUP    W&B group, a descriptive study name (default baselines; e.g. gamma-sweep)
#   WANDB_PROJECT  W&B project (default hpml-specdec for full, hpml-specdec-dev for smoke)
#   WANDB_TAGS     comma-separated W&B tags (e.g. variance-check,rerun)
#   WORK, ENV_DIR, HF_HUB_CACHE, PYTHON: see setup_env.sh
#
# The job builds the environment and downloads the models itself on first use
# (setup_env.sh), so no interactive node is needed. One-time, on the login node:
# `hf auth login` and `wandb login`.

# Run from the directory the job was submitted from (the repo root)
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

echo "Working directory: $(pwd)"
test -f baseline.py || { echo "ERROR: baseline.py not found; submit from the repo root"; exit 1; }
mkdir -p logs results/baseline

# Avoid excessive CPU threading
export OMP_NUM_THREADS=4

# PT change 1: Allow the model and benchmark mode to be chosen when submitting the job
MODEL="${1:-meta-llama/Llama-3.1-8B-Instruct}"
MODE="${2:-smoke}"

if [[ "$MODE" != "smoke" && "$MODE" != "full" ]]; then
    echo "ERROR: Mode must be smoke or full"
    exit 1
fi

# PT change 1: Use shorter benchmark settings for smoke tests
if [[ "$MODE" == "smoke" ]]; then
    MAX_NEW_TOKENS=16
    WARMUP_RUNS=1
    MEASURED_RUNS=1
else
    MAX_NEW_TOKENS=256
    WARMUP_RUNS=5
    MEASURED_RUNS=5
fi
RUNS="${RUNS:-}"
if [[ -n "$RUNS" ]]; then
    MEASURED_RUNS="$RUNS"
fi

DRAFT="${DRAFT:-}"
GAMMA="${GAMMA:-4}"
DTYPE="${DTYPE:-fp16}"
ENGINE="${ENGINE:-hf}"
CACHE="${CACHE:-dynamic}"
MAX_CACHE_LEN="${MAX_CACHE_LEN:-}"
COMPILE="${COMPILE:-}"
SUBSET="${SUBSET:-}"
PROFILE="${PROFILE:-none}"
WANDB="${WANDB:-1}"
JOB_ID="${SLURM_JOB_ID:-local}"

# Fail fast, before any setup, if W&B logging is on but this account never logged in
if [[ "$WANDB" == "1" && -z "${WANDB_API_KEY:-}" ]] && ! grep -qs "api.wandb.ai" ~/.netrc; then
    echo "ERROR: W&B is not logged in. Run 'wandb login' once on the login node, or submit with WANDB=0."
    exit 1
fi

# Environment and models (skipped when already done)
MODELS=("$MODEL")
[[ -n "$DRAFT" ]] && MODELS+=("$DRAFT")
source ./setup_env.sh
echo "Python: $PYTHON"
# gptqmodel builds its Marlin kernel with torch's cpp_extension, which finds nvcc through
# CUDA_HOME: use the environment's own CUDA toolkit when it has one (as gptq-native runs do)
if [[ -z "${CUDA_HOME:-}" && -x "$(dirname "$PYTHON")/nvcc" ]]; then
    export CUDA_HOME="$(dirname "$(dirname "$PYTHON")")"
fi
echo "Model cache: $HF_HUB_CACHE"

# PT change 1: Give each model and job its own output file
MODEL_NAME="${MODEL%/}"; MODEL_NAME="${MODEL_NAME##*/}"
RUN_NAME="$MODEL_NAME"
EXTRA_ARGS=()
if [[ -n "$DRAFT" ]]; then
    RUN_NAME="${DRAFT##*/}-to-${MODEL_NAME}-g${GAMMA}"
    EXTRA_ARGS+=(--draft "$DRAFT" --gamma "$GAMMA")
fi
# Always passed, so baseline.py rejects CACHE=static with ENGINE=hf instead of ignoring it
EXTRA_ARGS+=(--dtype "$DTYPE" --engine "$ENGINE" --cache "$CACHE")
if [[ "$DTYPE" != "fp16" ]]; then
    RUN_NAME="${RUN_NAME}-${DTYPE}"
fi
if [[ -n "$MAX_CACHE_LEN" ]]; then
    EXTRA_ARGS+=(--max-cache-len "$MAX_CACHE_LEN")
fi
if [[ -n "$COMPILE" ]]; then
    EXTRA_ARGS+=(--compile "$COMPILE")
fi
if [[ "$ENGINE" != "hf" ]]; then
    RUN_NAME="${RUN_NAME}-${ENGINE}"
    if [[ "$CACHE" != "dynamic" ]]; then
        RUN_NAME="${RUN_NAME}-${CACHE}"
    fi
    if [[ -n "$COMPILE" ]]; then
        RUN_NAME="${RUN_NAME}-c${COMPILE}"
    fi
fi
# Inductor's compile cache defaults to node-local /tmp; keep it with the job's other caches
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-${WORK:-$(pwd)}/.inductor_cache}"
if [[ -n "$SUBSET" ]]; then
    RUN_NAME="${RUN_NAME}-sub${SUBSET}"
    EXTRA_ARGS+=(--subset "$SUBSET")
fi
if [[ -n "$RUNS" ]]; then
    RUN_NAME="${RUN_NAME}-r${RUNS}"
fi
if [[ "$PROFILE" != "none" ]]; then
    RUN_NAME="${RUN_NAME}-prof-${PROFILE}"
fi
EXTRA_ARGS+=(--profile "$PROFILE")
if [[ "$WANDB" == "1" ]]; then
    EXTRA_ARGS+=(--wandb --wandb-group "${WANDB_GROUP:-baselines}" --wandb-tags "${WANDB_TAGS:-}")
    if [[ -n "${WANDB_PROJECT:-}" ]]; then
        EXTRA_ARGS+=(--wandb-project "$WANDB_PROJECT")
    fi
fi
OUTPUT="results/baseline/${RUN_NAME}_${MODE}_${JOB_ID}.json"

# Nsight Systems: capture only the profiling pass (cudaProfilerApi range in baseline.py)
LAUNCH=("$PYTHON")
if [[ "$PROFILE" == "nsys" ]]; then
    if ! command -v nsys >/dev/null; then
        # module scripts can read unset variables, which `set -u` would turn into a job exit
        set +u
        module load cuda 2>/dev/null || true
        set -u
    fi
    command -v nsys >/dev/null || { echo "ERROR: nsys not found (try: module load cuda)"; exit 1; }
    mkdir -p results/profiles
    LAUNCH=(nsys profile -t cuda,nvtx,osrt --capture-range=cudaProfilerApi --capture-range-end=stop
            -o "results/profiles/${RUN_NAME}_${MODE}_${JOB_ID}" "$PYTHON")
fi

# Print job information
echo "========================================"
echo "Speculative Decoding Baseline"
echo "Job ID: $JOB_ID"
echo "Node: $(hostname)"
echo "Start time: $(date)"
echo "Model: $MODEL"
echo "Draft: ${DRAFT:-none} (gamma=$GAMMA)"
echo "Precision: $DTYPE"
echo "Engine: $ENGINE (cache=$CACHE${MAX_CACHE_LEN:+, max_cache_len=$MAX_CACHE_LEN}${COMPILE:+, compile=$COMPILE})"
echo "Subset: ${SUBSET:-all}"
echo "Profile: $PROFILE"
echo "Mode: $MODE"
echo "Maximum new tokens: $MAX_NEW_TOKENS"
echo "Warmup runs: $WARMUP_RUNS"
echo "Measured runs: $MEASURED_RUNS"
echo "========================================"

# Verify GPU allocation
nvidia-smi

# Verify CUDA and GPU type
"$PYTHON" -c "
import torch

assert torch.cuda.is_available(), 'CUDA is unavailable'

gpu_name = torch.cuda.get_device_name(0)
gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3

print('PyTorch:', torch.__version__)
print('GPU:', gpu_name)
print('GPU memory (GiB):', round(gpu_memory, 2))

assert 'A6000' in gpu_name.upper(), f'Expected A6000, received {gpu_name}'
"

# PT change 1: Run the benchmark with configurable settings and W&B logging
"${LAUNCH[@]}" baseline.py \
    --model "$MODEL" \
    --mode "$MODE" \
    --max-new-tokens "$MAX_NEW_TOKENS" \
    --warmup-runs "$WARMUP_RUNS" \
    --measured-runs "$MEASURED_RUNS" \
    --output "$OUTPUT" \
    "${EXTRA_ARGS[@]}"

echo "========================================"
echo "Baseline completed successfully"
echo "End time: $(date)"
echo "Results: $OUTPUT"
echo "========================================"
