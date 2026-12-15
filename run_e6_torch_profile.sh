#!/bin/bash
#SBATCH --job-name=e6_torch_prof
#SBATCH --time=02:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:A6000:1
#SBATCH --output=logs/e6_torch_profile_%j.out
#SBATCH --error=logs/e6_torch_profile_%j.err

set -euo pipefail

EDU_DIR="/insomnia001/depts/edu/COMSE6998_006_2026_3/$USER"
RERUN_REPO="$EDU_DIR/specdec-final-reruns"
E6_REPO="$EDU_DIR/specdec-e6-reruns"

export HF_HUB_CACHE="/insomnia001/depts/pmg/users/$USER/huggingface_cache/hub"
export SPEEDBENCH_DIR="$RERUN_REPO/data/speed_bench"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4

PYTHON="$RERUN_REPO/.conda-env/bin/python"
export PATH="$RERUN_REPO/.conda-env/bin:$PATH"
GPTQ="$RERUN_REPO/models/Llama-3.1-8B-Instruct-GPTQ-4bit-14408045"

SCRATCH="/tmp/e6_torch_profile_${SLURM_JOB_ID}"
mkdir -p "$SCRATCH/results/e6" "$SCRATCH/results/profiles"

# Run from local scratch so relative profiler output paths
# do not fill the shared filesystem.
cd "$SCRATCH"

"$PYTHON" "$E6_REPO/e6_quantized_compiled_specdec.py" \
  --model "$GPTQ" \
  --draft meta-llama/Llama-3.2-1B-Instruct \
  --gamma 3 \
  --compile-draft \
  --profile torch \
  --subset 8 \
  --mode full \
  --max-new-tokens 256 \
  --warmup-runs 5 \
  --measured-runs 1 \
  --output "results/e6/e6_torch_profile_${SLURM_JOB_ID}.json"

echo "=== LOCAL PROFILER OUTPUTS ==="
find "$SCRATCH" -type f -printf '%p %s bytes\n'

# Copy small JSON files, but leave large traces in local scratch.
find "$SCRATCH/results" -name '*.json' -size -20M \
  -exec cp -v {} "$E6_REPO/results/e6/" \;

echo "RECOVERY NODE: $(hostname)"
echo "RECOVERY DIRECTORY: $SCRATCH"

# Preserve the full PyTorch profiler trace before Slurm releases the node.
echo "=== PRESERVING PYTORCH TRACE ==="

TRACE=$(find "$SCRATCH/results/profiles" \
  -maxdepth 1 -name '*torch_trace.json' -type f -print -quit)

if [[ -z "$TRACE" || ! -s "$TRACE" ]]; then
    echo "ERROR: PyTorch profiler trace was not found." >&2
    exit 1
fi

mkdir -p "$E6_REPO/results/profiles"

COMPRESSED="$SCRATCH/e6_torch_profile_${SLURM_JOB_ID}_torch_trace.json.gz"
DEST="$E6_REPO/results/profiles/e6_torch_profile_${SLURM_JOB_ID}_torch_trace.json.gz"

echo "Compressing $TRACE"
gzip -1 -c "$TRACE" > "$COMPRESSED"
gzip -t "$COMPRESSED"

echo "Copying compressed trace to shared storage..."
if cp "$COMPRESSED" "$DEST" && gzip -t "$DEST"; then
    echo "SUCCESS: Full PyTorch trace saved to $DEST"
    ls -lh "$DEST"
else
    rm -f "$DEST"
    echo "ERROR: Could not preserve trace on shared storage." >&2
    echo "Temporary copy: $COMPRESSED on $(hostname)" >&2
    exit 1
fi
