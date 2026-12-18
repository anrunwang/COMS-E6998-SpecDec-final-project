#!/bin/bash
#SBATCH --job-name=specdec_optimized
#SBATCH --time=0-03:00
#SBATCH --mem=32G
#SBATCH --cpus-per-gpu=4
#SBATCH --gres=gpu:A6000:1
#SBATCH --exclude=ins046,ins047,ins058,ins082,ins085,ins089
#SBATCH --output=results/logs/optimized_%j.out
#SBATCH --error=results/logs/optimized_%j.err

# The headline (optimized) configuration, from configs/optimized.env: compiled 1B draft -> BF16 8B
# target at gamma 3 on full SPEED-Bench. From the repo root:
#   sbatch -A <account> -p <partition> scripts/run_optimized.sh
# Compare with the same run on an eager draft (DRAFT_OPT=eager) and the 8B alone (scripts/run_baseline.sh).

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source configs/optimized.env
export "${COMMON[@]}"
for word in ${JOBS[0]}; do
    case "$word" in NAME=*|TIME=*) ;; *) export "$word" ;; esac
done
exec bash scripts/run_baseline.sh
