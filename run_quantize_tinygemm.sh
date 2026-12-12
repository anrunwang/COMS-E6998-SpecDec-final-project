#!/bin/bash
# Quantize the target model to TorchAO INT4 weight-only with TinyGEMM on an A6000.
# Submit from the project root:
#   mkdir -p logs
#   sbatch -A edu -p short run_quantize_tinygemm.sh
#   sbatch -A edu -p short run_quantize_tinygemm.sh meta-llama/Llama-3.1-8B-Instruct checkpoints/tinygemm/my-output

#SBATCH --job-name=specdec_tinygemm
#SBATCH --time=0-04:00
#SBATCH --mem=32G
#SBATCH --cpus-per-gpu=4
#SBATCH --gres=gpu:A6000:1
#SBATCH --exclude=ins046,ins047,ins058,ins082,ins085,ins089
#SBATCH --output=logs/tinygemm_%j.out
#SBATCH --error=logs/tinygemm_%j.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
test -f quantize_tinygemm.py || { echo "ERROR: quantize_tinygemm.py not found; submit from the project root" >&2; exit 1; }
mkdir -p logs

MODEL="${1:-meta-llama/Llama-3.1-8B-Instruct}"
OUTPUT_DIR="${2:-checkpoints/tinygemm/Meta-Llama-3.1-8B-Instruct-W4A16}"
GROUP_SIZE="${GROUP_SIZE:-128}"

export OMP_NUM_THREADS=4
MODELS=("$MODEL")
source ./setup_env.sh

echo "========================================"
echo "TorchAO TinyGEMM INT4 quantization"
echo "Job ID: ${SLURM_JOB_ID:-local}"
echo "Node: $(hostname)"
echo "Model: $MODEL"
echo "Output: $OUTPUT_DIR"
echo "Group size: $GROUP_SIZE"
echo "========================================"

nvidia-smi
"$PYTHON" -c '
import torch
import transformers
from importlib.metadata import version
from transformers import TorchAoConfig
from torchao.quantization import Int4WeightOnlyConfig

assert torch.cuda.is_available(), "CUDA is unavailable"
assert torch.cuda.is_bf16_supported(), "BF16 is unavailable on this GPU"
gpu_name = torch.cuda.get_device_name(0)
print("PyTorch:", torch.__version__)
print("Transformers:", transformers.__version__)
print("TorchAO:", version("torchao"))
print("GPU:", gpu_name)
assert "A6000" in gpu_name.upper(), f"Expected A6000, received {gpu_name}"
Int4WeightOnlyConfig(group_size=128, int4_choose_qparams_algorithm="tinygemm")
TorchAoConfig(quant_type=Int4WeightOnlyConfig(group_size=128, int4_choose_qparams_algorithm="tinygemm"))
'

"$PYTHON" quantize_tinygemm.py \
    --model "$MODEL" \
    --output-dir "$OUTPUT_DIR" \
    --group-size "$GROUP_SIZE"

echo "TinyGEMM quantization completed: $OUTPUT_DIR"
