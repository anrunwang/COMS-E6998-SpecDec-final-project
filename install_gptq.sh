#!/bin/bash
#SBATCH --job-name=install_gptq
#SBATCH --time=0-02:00
#SBATCH --mem=16G
#SBATCH --cpus-per-gpu=4
#SBATCH --gres=gpu:A6000:1
#SBATCH --exclude=ins046,ins047,ins058,ins082,ins085,ins089
#SBATCH --output=logs/install_gptq_%j.out
#SBATCH --error=logs/install_gptq_%j.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

# GPTQ CHANGE: Use the persistent environment in the EDU directory.
GPTQ_PYTHON="/insomnia001/depts/edu/COMSE6998_006_2026_3/${USER}/miniforge_envs/hpml-gptq/bin/python"

echo "GPU:"
nvidia-smi

echo "Verifying PyTorch CUDA availability..."
"$GPTQ_PYTHON" -c "
import torch
print('PyTorch:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
print('GPU:', torch.cuda.get_device_name(0))
assert torch.cuda.is_available()
"

# GPTQ CHANGE: Install once into the persistent environment.
"$GPTQ_PYTHON" -m pip install \
    --no-build-isolation \
    "gptqmodel==1.6.0"

echo "Verifying GPTQModel installation..."
"$GPTQ_PYTHON" -m pip show gptqmodel

"$GPTQ_PYTHON" -c "
import torch
import transformers
import gptqmodel
from optimum.gptq import GPTQQuantizer

print('PyTorch:', torch.__version__)
print('Transformers:', transformers.__version__)
print('GPTQModel:', gptqmodel.__version__ if hasattr(gptqmodel, '__version__') else 'imported')
print('Optimum GPTQ integration imported successfully')
"

echo "GPTQModel installation completed successfully."