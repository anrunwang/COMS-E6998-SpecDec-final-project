# common.sh: shared setup for the job scripts. Every job script is submitted from the repo
# root (sbatch copies the script elsewhere, so it cannot find its own folder) and starts with
#     cd "${SLURM_SUBMIT_DIR:-$(pwd)}" && source scripts/common.sh
#
# It checks the working directory, puts src/ on PYTHONPATH and defines:
#   require_wandb_login   fail before any setup if W&B logging is on but nobody logged in
#   setup_env [MODEL...]  build or reuse the Python environment and download the models
#   check_gpu             print the GPU; warn when it is not the RTX A6000 the results used
#   find_nsys             put Nsight Systems on PATH or fail

test -f src/specdec/baseline.py || { echo "ERROR: submit from the repo root (src/specdec/baseline.py not found)" >&2; exit 1; }
mkdir -p results/logs
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"   # avoid excessive CPU threading
JOB_ID="${SLURM_JOB_ID:-local}"

require_wandb_login() {
    if [[ "${WANDB:-1}" == "1" && -z "${WANDB_API_KEY:-}" ]] && ! grep -qsE "api\.wandb\.ai|api\.forge\.coreweave\.com" ~/.netrc; then
        echo "ERROR: W&B is not logged in. Run 'wandb login' once on the login node, or submit with WANDB=0." >&2
        exit 1
    fi
}

# Base folders for the environment, model cache and SPEED-Bench data (see setup_env.sh).
base_dirs() {
    WORK="${WORK:-$(pwd)}"
    SHARED_DIR="${SHARED_DIR:-}"
    BASE="${SHARED_DIR:-$WORK}"
    export HF_HUB_CACHE="${HF_HUB_CACHE:-$BASE/.hf_cache/hub}"
    export SPEEDBENCH_DIR="${SPEEDBENCH_DIR:-$BASE/data/speed_bench}"
}

setup_env() {
    MODELS=("$@")
    source scripts/setup_env.sh
    echo "Python: $PYTHON"
    echo "Model cache: $HF_HUB_CACHE"
    # gptqmodel builds its Marlin kernel with torch's cpp_extension, which finds nvcc through
    # CUDA_HOME: use the environment's own CUDA toolkit when it has one.
    if [[ -z "${CUDA_HOME:-}" && -x "$(dirname "$PYTHON")/nvcc" ]]; then
        export CUDA_HOME="$(dirname "$(dirname "$PYTHON")")"
    fi
}

check_gpu() {
    nvidia-smi
    "${PYTHON:-python}" -c "
import torch
assert torch.cuda.is_available(), 'CUDA is unavailable'
name = torch.cuda.get_device_name(0)
print('PyTorch:', torch.__version__, '| GPU:', name, '| memory (GiB):', round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1))
if 'A6000' not in name.upper():
    print(f'WARNING: running on {name}, not an RTX A6000; timings will not match the reported results.')
"
}

find_nsys() {
    if [[ -n "${NSYS:-}" ]]; then
        export PATH="$(dirname "$NSYS"):$PATH"
    elif ! command -v nsys >/dev/null; then
        set +u   # module scripts can read unset variables
        module load cuda 2>/dev/null || true
        set -u
    fi
    command -v nsys >/dev/null || { echo "ERROR: nsys not found; set NSYS=/path/to/nsys or module load cuda" >&2; exit 1; }
}
