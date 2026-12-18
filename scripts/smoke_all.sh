#!/bin/bash
#SBATCH --job-name=specdec_smoke_all
#SBATCH --time=0-06:00
#SBATCH --mem=48G
#SBATCH --cpus-per-gpu=4
#SBATCH --gres=gpu:A6000:1
#SBATCH --exclude=ins046,ins047,ins058,ins082,ins085,ins089
#SBATCH --output=results/logs/smoke_all_%j.out
#SBATCH --error=results/logs/smoke_all_%j.err

# One GPU job that runs a short version of every experiment and reports which steps pass.
# From the repo root, after scripts/prepare_speedbench.sh has built SPEED-Bench once:
#   sbatch -A <account> -p <partition> scripts/smoke_all.sh
#   GPTQ_MODEL=models/<checkpoint> sbatch ... scripts/smoke_all.sh   # reuse a GPTQ checkpoint
# Without GPTQ_MODEL it quantizes the 8B target with 16 calibration prompts first (smoke quality).
# Settings: SKIP (space-separated step names to leave out, e.g. "e3 tinygemm"), setup_env.sh's variables.
# Smoke results go to results/smoke/<job id>/ and stay out of results/baseline.

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}" && source scripts/common.sh
export WANDB=0 MODE=smoke
OUT="results/smoke/$JOB_ID"
mkdir -p "$OUT"
T=meta-llama/Llama-3.1-8B-Instruct
D=meta-llama/Llama-3.2-1B-Instruct
SKIP=" ${SKIP:-} "
PASSED=() FAILED=()

step() {  # step <name> <command...>: run one check, log it, keep going on failure
    local name="$1"; shift
    if [[ "$SKIP" == *" $name "* ]]; then echo "--- skip $name"; return; fi
    echo; echo "=================== $name ($(date +%T))"
    if "$@" > "$OUT/$name.log" 2>&1; then PASSED+=("$name"); echo "PASS $name"
    else FAILED+=("$name"); echo "FAIL $name (see $OUT/$name.log)"; tail -20 "$OUT/$name.log"; fi
}
bench() {  # bench <name> <settings...>: scripts/run_baseline.sh in smoke mode, output under $OUT
    local name="$1"; shift
    step "$name" env "$@" bash -c 'bash scripts/run_baseline.sh && { mv results/baseline/*_smoke_'"$JOB_ID"'.json '"$OUT"'/ 2>/dev/null || true; }'
}

setup_env "$T" "$D"
check_gpu
test -f "$SPEEDBENCH_DIR/qualitative.jsonl" || { echo "ERROR: run scripts/prepare_speedbench.sh first" >&2; exit 1; }

# E0 / E1: model alone and speculative decoding
bench target_alone     MODEL=$T
bench draft_alone      MODEL=$D
bench speculative_g3   MODEL=$T DRAFT=$D GAMMA=3
bench fp16_speculative MODEL=$T DRAFT=$D GAMMA=3 DTYPE=fp16
bench profile_torch    MODEL=$T DRAFT=$D GAMMA=3 PROFILE=torch
bench profile_nsys     MODEL=$T DRAFT=$D GAMMA=3 PROFILE=nsys

# E4: launch-overhead modes
for m in eager static compile compile-dynamic; do bench "e4_1B_$m" MODEL=$D DRAFT_OPT=$m; done
for m in eager draft-compile draft-reduce-overhead target-compile; do bench "e4_spec_$m" MODEL=$T DRAFT=$D GAMMA=3 DRAFT_OPT=$m; done

# E2 / E6: GPTQ target (Marlin), alone, with the draft, and with the compiled draft
if [[ -z "${GPTQ_MODEL:-}" ]]; then
    GPTQ_MODEL="models/Llama-3.1-8B-Instruct-GPTQ-4bit-$JOB_ID"
    step gptq_quantize env SAMPLES=16 bash scripts/run_quantize.sh "$T"
fi
if [[ -d "$GPTQ_MODEL" ]]; then
    bench gptq_alone      MODEL="$GPTQ_MODEL"
    bench gptq_spec       MODEL="$GPTQ_MODEL" DRAFT=$D GAMMA=3
    bench e6_combined     MODEL="$GPTQ_MODEL" DRAFT=$D GAMMA=3 DRAFT_OPT=draft-compile
fi

# GSM8K (first 5 problems) and the verify-cost curve
step gsm8k_compiled_draft env LIMIT=5 MODEL=$T DRAFT=$D GAMMA=3 DRAFT_OPT=draft-compile bash scripts/run_gsm8k.sh
[[ -d "$GPTQ_MODEL" ]] && step gsm8k_gptq env LIMIT=5 bash scripts/run_gsm8k.sh "$GPTQ_MODEL"
step verify_cost "$PYTHON" -m specdec.verify_cost --model $T --max-m 4 --repeats 10 --output "$OUT/verify_cost.json"

# TinyGEMM INT4 checkpoint and E3 (vLLM, its own environment)
step tinygemm bash scripts/run_quantize_tinygemm.sh $T "models/smoke-tinygemm-$JOB_ID"
step e3 bash scripts/run_batch_sweep.sh smoke

echo; echo "=================== Summary ($(date))"
echo "PASSED (${#PASSED[@]}): ${PASSED[*]:-}"
echo "FAILED (${#FAILED[@]}): ${FAILED[*]:-}"
echo "Logs and smoke results: $OUT"
[[ ${#FAILED[@]} -eq 0 ]]
