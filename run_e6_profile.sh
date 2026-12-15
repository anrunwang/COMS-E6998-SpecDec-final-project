#!/bin/bash
#SBATCH --job-name=e6_profile
#SBATCH --time=02:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:A6000:1
#SBATCH --output=logs/e6_profile_%j.out
#SBATCH --error=logs/e6_profile_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

EDU_DIR="/insomnia001/depts/edu/COMSE6998_006_2026_3/$USER"
RERUN_REPO="$EDU_DIR/specdec-final-reruns"

export HF_HUB_CACHE="/insomnia001/depts/pmg/users/$USER/huggingface_cache/hub"
export SPEEDBENCH_DIR="$RERUN_REPO/data/speed_bench"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4

PYTHON="$RERUN_REPO/.conda-env/bin/python"
export PATH="$RERUN_REPO/.conda-env/bin:$PATH"
GPTQ="$RERUN_REPO/models/Llama-3.1-8B-Instruct-GPTQ-4bit-14408045"

NSYS_BIN="$EDU_DIR/tools/nsight-systems/extracted/opt/nvidia/nsight-systems-cli/2026.6.1/target-linux-x64"
export PATH="$NSYS_BIN:$PATH"

mkdir -p logs results/e6 results/profiles

SCRATCH="/tmp/e6_profile_${SLURM_JOB_ID}"
mkdir -p "$SCRATCH"

nsys profile -t cuda,nvtx,osrt \
  --capture-range=cudaProfilerApi \
  --capture-range-end=stop \
  -o "$SCRATCH/e6_profile" \
  "$PYTHON" e6_quantized_compiled_specdec.py \
    --model "$GPTQ" \
    --draft meta-llama/Llama-3.2-1B-Instruct \
    --gamma 3 \
    --compile-draft \
    --profile nsys \
    --subset 8 \
    --mode full \
    --max-new-tokens 256 \
    --warmup-runs 5 \
    --measured-runs 1 \
    --output "results/e6/e6_profile_${SLURM_JOB_ID}.json"

cp "$SCRATCH/e6_profile.nsys-rep" \
   "results/profiles/e6_${SLURM_JOB_ID}.nsys-rep"

echo "Profile complete: results/profiles/e6_${SLURM_JOB_ID}.nsys-rep"
