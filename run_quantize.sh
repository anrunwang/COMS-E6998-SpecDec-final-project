#!/bin/bash
#SBATCH --job-name=specdec_gptq
#SBATCH --time=0-04:00
#SBATCH --mem=32G
#SBATCH --cpus-per-gpu=4
#SBATCH --gres=gpu:A6000:1
#SBATCH --exclude=ins046,ins047,ins058,ins082,ins085,ins089
#SBATCH --output=logs/gptq_%j.out
#SBATCH --error=logs/gptq_%j.err

set -euo pipefail

# Run from the directory the job was submitted from (the quantization checkout).
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
echo "Working directory: $(pwd)"

# quant change - swapped file name
test -f quantize_gptq.py || {
    echo "ERROR: quantize_gptq.py not found; submit from the quantization repo root"
    exit 1
}
mkdir -p logs models

export OMP_NUM_THREADS=4

# Same model-argument pattern as run_baseline.sh.
MODEL="${1:-meta-llama/Llama-3.1-8B-Instruct}"
JOB_ID="${SLURM_JOB_ID:-local}"

# Peter quant change - swapped my python env given the different dependencies of this branch 
GPTQ_PYTHON="${GPTQ_PYTHON:-/insomnia001/depts/edu/COMSE6998_006_2026_3/${USER}/miniforge_envs/hpml-gptq/bin/python}"
test -x "$GPTQ_PYTHON" || {
    echo "ERROR: Python executable not found: $GPTQ_PYTHON"
    exit 1
}
echo "Python: $GPTQ_PYTHON"
echo "Model cache: ${HF_HUB_CACHE:-default}"

# quant change - the output is now a directory
BITS="${BITS:-4}"
GROUP_SIZE="${GROUP_SIZE:-128}"
DATASET="${DATASET:-c4}"
OUTPUT="models/${MODEL##*/}-GPTQ-${BITS}bit-${JOB_ID}"

echo "========================================"
echo "GPTQ quantization"
echo "Job ID: $JOB_ID"
echo "Node: $(hostname)"
echo "Start time: $(date)"
echo "Model: $MODEL"
echo "Dataset: $DATASET"
echo "Bits: $BITS"
echo "Group size: $GROUP_SIZE"
echo "Output: $OUTPUT"
echo "========================================"

nvidia-smi

"$GPTQ_PYTHON" -c "
import torch
import transformers
import gptqmodel
assert torch.cuda.is_available(), 'CUDA unavailable'
gpu_name = torch.cuda.get_device_name(0)
print('PyTorch:', torch.__version__)
print('Transformers:', transformers.__version__)
print('GPU:', gpu_name)
assert 'A6000' in gpu_name.upper(), f'Expected A6000, received {gpu_name}'
"

# quant change - different way to calirbate and save teh output
"$GPTQ_PYTHON" quantize_gptq.py \
    --model "$MODEL" \
    --output "$OUTPUT" \
    --dataset "$DATASET" \
    --bits "$BITS" \
    --group-size "$GROUP_SIZE"

echo "========================================"
echo "GPTQ quantization completed successfully"
echo "End time: $(date)"
echo "Checkpoint: $OUTPUT"
echo "========================================"
