#!/bin/bash
#SBATCH --job-name=specdec_baseline
#SBATCH --time=0-04:00
#SBATCH --mem=32G
#SBATCH --cpus-per-gpu=4
#SBATCH --gres=gpu:A6000:1
#SBATCH --exclude=ins046,ins047,ins058,ins082,ins085,ins089
#SBATCH --output=results/logs/baseline_%j.out
#SBATCH --error=results/logs/baseline_%j.err

# One SPEED-Bench benchmark (src/specdec/baseline.py). From the repo root:
#   sbatch -A <account> -p <partition> scripts/run_baseline.sh [MODEL] [smoke|full]
#   DRAFT=meta-llama/Llama-3.2-1B-Instruct GAMMA=3 sbatch ... scripts/run_baseline.sh meta-llama/Llama-3.1-8B-Instruct full
# Sweeps submit it once per configuration: scripts/submit.sh <experiment> (see configs/).
#
# Settings (environment variables; MODEL and MODE may also be the two arguments):
#   MODEL     model whose output we keep (default meta-llama/Llama-3.1-8B-Instruct; a GPTQ
#             checkpoint directory runs with the Marlin kernel)
#   MODE      smoke (16 tokens, 1 warm-up, 1 run) | full (256 tokens, 5 warm-ups, 5 runs)
#   DRAFT     draft model for speculative decoding; unset = model alone
#   GAMMA     draft tokens per round with DRAFT (default 4)
#   DTYPE     bf16 (default) | fp16
#   DRAFT_OPT E4 mode: eager, draft-compile, draft-reduce-overhead, target-compile (with DRAFT);
#             eager, static, compile, compile-dynamic (model alone). Unset = plain HF generate.
#   SUBSET    keep only the first N prompts
#   RUNS      measured runs per prompt (overrides the mode's default)
#   PROFILE   none | torch | nsys (profiling pass on a few prompts before the measured runs)
#   WANDB     1 (default) logs to W&B; 0 skips it. WANDB_GROUP, WANDB_PROJECT, WANDB_TAGS as in baseline.py
#   NSYS      path to nsys, when it is neither on PATH nor in the cuda module
#   WORK, SHARED_DIR, ENV_DIR, HF_HUB_CACHE, PYTHON: see scripts/setup_env.sh
# One-time, on the login node: `hf auth login` and `wandb login`.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}" && source scripts/common.sh

MODEL="${1:-${MODEL:-meta-llama/Llama-3.1-8B-Instruct}}"
MODE="${2:-${MODE:-smoke}}"
DRAFT="${DRAFT:-}"
GAMMA="${GAMMA:-4}"
DTYPE="${DTYPE:-bf16}"
DRAFT_OPT="${DRAFT_OPT:-}"
SUBSET="${SUBSET:-}"
RUNS="${RUNS:-}"
PROFILE="${PROFILE:-none}"
WANDB="${WANDB:-1}"

case "$MODE" in
    smoke) MAX_NEW_TOKENS=16;  WARMUP_RUNS=1; MEASURED_RUNS=1 ;;
    full)  MAX_NEW_TOKENS=256; WARMUP_RUNS=5; MEASURED_RUNS=5 ;;
    *) echo "ERROR: MODE must be smoke or full" >&2; exit 1 ;;
esac
[[ -n "$RUNS" ]] && MEASURED_RUNS="$RUNS"

require_wandb_login
if [[ -n "$DRAFT" ]]; then setup_env "$MODEL" "$DRAFT"; else setup_env "$MODEL"; fi

# Output file: one per model, settings and job
RUN_NAME="${MODEL%/}"; RUN_NAME="${RUN_NAME##*/}"
ARGS=(--model "$MODEL" --mode "$MODE" --dtype "$DTYPE" --profile "$PROFILE"
      --max-new-tokens "$MAX_NEW_TOKENS" --warmup-runs "$WARMUP_RUNS" --measured-runs "$MEASURED_RUNS")
if [[ -n "$DRAFT" ]]; then
    RUN_NAME="${DRAFT##*/}-to-${RUN_NAME}-g${GAMMA}"
    ARGS+=(--draft "$DRAFT" --gamma "$GAMMA")
fi
if [[ -n "$DRAFT_OPT" ]]; then
    [[ "$DRAFT_OPT" != "eager" ]] && RUN_NAME+="-${DRAFT_OPT}"
    ARGS+=(--draft-optimization "$DRAFT_OPT")
fi
[[ "$DTYPE" != "bf16" ]] && RUN_NAME+="-${DTYPE}"
[[ -n "$SUBSET" ]] && { RUN_NAME+="-sub${SUBSET}"; ARGS+=(--subset "$SUBSET"); }
[[ -n "$RUNS" ]] && RUN_NAME+="-r${RUNS}"
[[ "$PROFILE" != "none" ]] && RUN_NAME+="-prof-${PROFILE}"
if [[ "$WANDB" == "1" ]]; then
    ARGS+=(--wandb --wandb-group "${WANDB_GROUP:-baselines}" --wandb-tags "${WANDB_TAGS:-}")
    [[ -n "${WANDB_PROJECT:-}" ]] && ARGS+=(--wandb-project "$WANDB_PROJECT")
fi
OUTPUT="results/baseline/${RUN_NAME}_${MODE}_${JOB_ID}.json"
ARGS+=(--output "$OUTPUT")

# Nsight Systems captures only the profiling pass (a cudaProfilerApi range in baseline.py)
LAUNCH=("$PYTHON")
if [[ "$PROFILE" == "nsys" ]]; then
    find_nsys
    mkdir -p results/profiles
    LAUNCH=(nsys profile -t cuda,nvtx,osrt --capture-range=cudaProfilerApi --capture-range-end=stop
            -o "results/profiles/${RUN_NAME}_${MODE}_${JOB_ID}" "$PYTHON")
fi

echo "========================================"
echo "SPEED-Bench benchmark | job $JOB_ID on $(hostname) | $(date)"
echo "Model: $MODEL | draft: ${DRAFT:-none} (gamma $GAMMA) | optimization: ${DRAFT_OPT:-none} | $DTYPE"
echo "Mode: $MODE | subset: ${SUBSET:-all} | tokens $MAX_NEW_TOKENS | warm-up $WARMUP_RUNS | runs $MEASURED_RUNS | profile $PROFILE"
echo "========================================"
check_gpu

"${LAUNCH[@]}" -m specdec.baseline "${ARGS[@]}"
echo "Done ($(date)): $OUTPUT"
