#!/bin/bash
# Submit the gamma sweep: the 8B target with the 1B and 3B drafts, one Slurm job per
# (draft, gamma). Each job is run_baseline.sh in full mode, logged to the W&B group
# gamma-sweep. Run on the login node from the repo root; sbatch options pass through:
#   ./run_gamma_sweep.sh -A edu -p short
#   ./run_gamma_sweep.sh -A pmg -p pmg1,short
#
# Optional environment variables:
#   GAMMAS_1B  gammas for the 1B draft (default "1 2 3 5 6 7 8"; gamma 4 is already done)
#   GAMMAS_3B  gammas for the 3B draft (default "1 2 3 4 5 6 7 8")
#   RUNS       measured runs per prompt (default 1, to match the existing results)
#   DRY_RUN    1 prints the sbatch commands without submitting
#   SHARED_DIR and the other run_baseline.sh settings are passed through to every job.
#
# Each job reads baseline.py when it starts, not when it is submitted, so leave this
# checkout unchanged (no pull or branch switch) until every job has finished.

set -euo pipefail

if [[ $# -eq 0 ]]; then
    echo "Usage: $0 <sbatch options, e.g. -A edu -p short>" >&2
    exit 1
fi
test -f run_baseline.sh || { echo "ERROR: run from the repo root" >&2; exit 1; }
mkdir -p logs

TARGET=meta-llama/Llama-3.1-8B-Instruct
GAMMAS_1B="${GAMMAS_1B-1 2 3 5 6 7 8}"
GAMMAS_3B="${GAMMAS_3B-1 2 3 4 5 6 7 8}"
export RUNS="${RUNS:-1}"
export WANDB_GROUP=gamma-sweep

echo "Commit: $(git rev-parse --short HEAD) ($(git branch --show-current))"
for D in 1B 3B; do
    GAMMAS="GAMMAS_$D"
    for G in ${!GAMMAS}; do
        # Time limits from the 1B gamma-4 run (1h21m); the 3B draft at high gamma is slowest.
        T=03:00:00
        [[ "$D" == 3B && "$G" -ge 5 ]] && T=04:00:00
        CMD=(sbatch "$@" -t "$T" --job-name="gamma_${D}_g${G}" run_baseline.sh "$TARGET" full)
        printf "%s g%s: " "$D" "$G"
        if [[ "${DRY_RUN:-0}" == "1" ]]; then
            echo "RUNS=$RUNS WANDB_GROUP=$WANDB_GROUP DRAFT=meta-llama/Llama-3.2-$D-Instruct GAMMA=$G ${CMD[*]}"
        else
            DRAFT="meta-llama/Llama-3.2-$D-Instruct" GAMMA="$G" "${CMD[@]}"
        fi
    done
done
