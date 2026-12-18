#!/bin/bash
# Submit every job of one experiment, as listed in configs/<experiment>.env. Run it on the
# login node from the repo root; sbatch options pass through:
#   scripts/submit.sh gamma_sweep -A <account> -p <partition>
#   DRY_RUN=1 scripts/submit.sh gamma_sweep -A <account> -p <partition>   # print the sbatch commands only
# Experiments: baselines, gamma_sweep, gptq_sweep, launch_overhead, combined, optimized, gsm8k, batch_sweep.
#
# A config sets SCRIPT (the job script in scripts/), COMMON (settings for every job) and JOBS, one
# string per job of KEY=value settings; NAME (job name), TIME (time limit) and ARGS (comma-separated
# arguments to the script) are read here, the rest is passed to the job as environment variables.
# Each job reads src/ when it starts, so leave this checkout unchanged until every job has started.

set -euo pipefail
EXPERIMENT="${1:-}"
CONFIG="configs/${EXPERIMENT}.env"
[[ -n "$EXPERIMENT" && -f "$CONFIG" ]] || {
    echo "Usage: $0 <experiment> [sbatch options]; experiments: $(cd configs && ls *.env | sed 's/\.env//' | tr '\n' ' ')" >&2
    exit 1
}
shift
test -f src/specdec/baseline.py || { echo "ERROR: run from the repo root" >&2; exit 1; }
mkdir -p results/logs

source "$CONFIG"
echo "Experiment $EXPERIMENT: ${#JOBS[@]} jobs of scripts/$SCRIPT | commit $(git rev-parse --short HEAD 2>/dev/null || echo none)"
i=0
for job in "${JOBS[@]}"; do
    i=$((i + 1))
    name="${EXPERIMENT}_$i" time="04:00:00" args=() envs=()
    for word in $job; do
        case "$word" in
            NAME=*) name="${word#NAME=}" ;;
            TIME=*) time="${word#TIME=}" ;;
            ARGS=*) IFS=, read -ra args <<< "${word#ARGS=}" ;;
            *) envs+=("$word") ;;
        esac
    done
    cmd=(env ${COMMON[@]+"${COMMON[@]}"} ${envs[@]+"${envs[@]}"} sbatch "$@" -t "$time" --job-name="$name" "scripts/$SCRIPT" ${args[@]+"${args[@]}"})
    if [[ "${DRY_RUN:-0}" == "1" ]]; then
        echo "${cmd[*]}"
    else
        printf "%s: " "$name"
        "${cmd[@]}"
    fi
done
