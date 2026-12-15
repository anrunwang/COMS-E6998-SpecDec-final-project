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
#change in how peter accesses W&B
export WANDB_BASE_URL="https://api.forge.coreweave.com"

# Use locally installed Nsight Systems
NSYS_BIN="/insomnia001/depts/edu/COMSE6998_006_2026_3/pmt2117/tools/nsight-systems/extracted/opt/nvidia/nsight-systems-cli/2026.6.1/target-linux-x64"
export PATH="$NSYS_BIN:$PATH"

# Account and partition are not hard-coded so anyone on the team can submit.
# Pass them on the command line from the repo root, e.g.:
#   sbatch -A edu -p short run_baseline.sh [MODEL] [smoke|full]
#   sbatch -A pmg run_baseline.sh [MODEL] [smoke|full]
#
# Optional environment variables (pass them before sbatch, e.g. DRAFT=... sbatch ...):
#   DRAFT    draft model for speculative decoding (R2); unset = model alone (R0/R1)
#   GAMMA    speculation length with DRAFT (default 4)
#   SUBSET   keep only the first N prompts (e.g. 100 for variance repeats)
#   RUNS     measured runs per prompt (default: 5 in full, 1 in smoke)
#   PROFILE  none | torch | nsys  (profiling pass on a few prompts before the measured runs)
#   WANDB    1 (default) logs to W&B; 0 skips it
#   WORK, ENV_DIR, HF_HUB_CACHE, PYTHON: see setup_env.sh
#
# The job builds the environment and downloads the models itself on first use
# (setup_env.sh), so no interactive node is needed. One-time, on the login node:
# `hf auth login` and `wandb login`.

# Run from the directory the job was submitted from (the repo root)
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

echo "Working directory: $(pwd)"

#change for e4 since python file name changed
test -f e4_compile_graph_optim.py || {
    echo "ERROR: e4_compile_graph_optim.py not found"
    exit 1
}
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
SUBSET="${SUBSET:-}"
PROFILE="${PROFILE:-none}"
WANDB="${WANDB:-1}"
JOB_ID="${SLURM_JOB_ID:-local}"

# argument for e4
E4_OPT="${E4_OPT:-eager}"

# new add for e4 so that we get detailed logs with graph breaks
if [[ "$E4_OPT" == "compile" || "$E4_OPT" == "compile-dynamic" ]]; then
    export TORCH_LOGS="recompiles,graph_breaks"
    echo "PyTorch compilation diagnostics enabled: $TORCH_LOGS"
else
    unset TORCH_LOGS
fi

# Fail fast, before any setup, if W&B logging is on but this account never logged in
#change in how peter accesses W&B
if [[ "$WANDB" == "1" && -z "${WANDB_API_KEY:-}" ]] && \
   ! grep -Eq 'api\.wandb\.ai|api\.forge\.coreweave\.com' ~/.netrc; then    
    echo "ERROR: W&B is not logged in. Run 'wandb login' once on the login node, or submit with WANDB=0."
    exit 1
fi

# Environment and models (skipped when already done)
MODELS=("$MODEL")
[[ -n "$DRAFT" ]] && MODELS+=("$DRAFT")
# Reuse the working E0/E2 environment instead of reinstalling packages.
EDU_DIR="/insomnia001/depts/edu/COMSE6998_006_2026_3/$USER"
PMG_DIR="/insomnia001/depts/pmg/users/$USER"
RERUN_REPO="$EDU_DIR/specdec-final-reruns"

PYTHON="$RERUN_REPO/.conda-env/bin/python"
export HF_HUB_CACHE="$PMG_DIR/huggingface_cache/hub"
export SPEEDBENCH_DIR="$RERUN_REPO/data/speed_bench"
export TOKENIZERS_PARALLELISM=false

[[ -x "$PYTHON" ]] || { echo "ERROR: Existing Python environment missing" >&2; exit 1; }
[[ -f "$SPEEDBENCH_DIR/qualitative.jsonl" ]] || { echo "ERROR: SPEED-Bench dataset missing" >&2; exit 1; }

echo "Python: $PYTHON"
echo "Model cache: $HF_HUB_CACHE"

# PT change 1: Give each model and job its own output file
MODEL_NAME="${MODEL##*/}"

#unique run name for e4
RUN_NAME="${MODEL_NAME}-e4-${E4_OPT}"

EXTRA_ARGS=()
if [[ -n "$DRAFT" ]]; then
#update to have run name have e4 argument added 
    RUN_NAME="${DRAFT##*/}-to-${MODEL_NAME}-g${GAMMA}-e4-${E4_OPT}"
    EXTRA_ARGS+=(--draft "$DRAFT" --gamma "$GAMMA")
fi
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
#add the arguments for e4
EXTRA_ARGS+=(--draft-optimization "$E4_OPT")
[[ "$WANDB" == "1" ]] && EXTRA_ARGS+=(--wandb)
# Write benchmark results to compute-node-local storage first.
OUTPUT="/tmp/e4_${USER}_${JOB_ID}_${RUN_NAME}_${MODE}.json"
PERSIST="results/baseline/${RUN_NAME}_${MODE}_${JOB_ID}.json.gz"

save_e4_results() {
    local status=$?

    if [[ -s "$OUTPUT" ]]; then
        echo "Local benchmark JSON: $OUTPUT"

        if gzip -c "$OUTPUT" > "$PERSIST" && gzip -t "$PERSIST"; then
            echo "Saved compressed benchmark: $PERSIST"
            rm -f "$OUTPUT"
        else
            rm -f "$PERSIST"
            echo "WARNING: Could not copy results to shared storage." >&2
            echo "RECOVERY NODE: $(hostname)" >&2
            echo "RECOVERY FILE: $OUTPUT" >&2
            echo "Do not delete the local file." >&2
            status=1
        fi
    else
        echo "WARNING: No nonempty benchmark JSON produced." >&2
        status=1
    fi

    trap - EXIT
    exit "$status"
}
trap save_e4_results EXIT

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
#new adds to print the e4 specific info
echo "E4 optimization: $E4_OPT"
echo "TORCH_LOGS: ${TORCH_LOGS:-disabled}"
echo "Draft: ${DRAFT:-none} (gamma=$GAMMA)"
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
#e4 change the py file name
"${LAUNCH[@]}" e4_compile_graph_optim.py \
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
