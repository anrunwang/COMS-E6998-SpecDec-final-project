# setup_env.sh: make the Python environment and models ready inside a job.
# Source it from a job script running in the repo root:
#     MODELS=(meta-llama/Llama-3.1-8B-Instruct) source scripts/setup_env.sh
# (scripts/common.sh's setup_env function does this).
#
# Every step is skipped when already done, so only the first job pays for it:
#   1. Environment: created at ENV_DIR with Python 3.11 if missing; packages
#      (re)installed from requirements.txt only when that file changes.
#      A lock keeps two jobs that start together from building it twice.
#   2. Models: each entry of MODELS is downloaded into HF_HUB_CACHE unless it
#      is already there (a complete cached copy needs no network and no write access).
#      Local directories (e.g. a quantized checkpoint) are used as they are.
#   3. CUDA compiler: gptqmodel compiles its Marlin kernel with nvcc the first time a
#      GPTQ model loads, so `module load cuda` runs when nvcc is not on PATH. The
#      compiled kernel is kept in TORCH_EXTENSIONS_DIR, so only the first job pays for it.
#      Build the environment inside a job: two gptqmodel dependencies (pypcre, tokenicer)
#      compile C code, and pypcre fetches PCRE2 from GitHub and builds it with cmake.
#
# Optional settings (export before sbatch; sbatch passes them to the job):
#   SHARED_DIR    a teammate's repo copy whose environment and models to reuse
#                 (read access is enough; sets the ENV_DIR and HF_HUB_CACHE defaults)
#   WORK          where the environment, caches and temp files live (default: repo root,
#                 so clone the repo into your course folder, not home)
#   ENV_DIR       environment path (default: $SHARED_DIR or $WORK, + /.conda-env)
#   HF_HUB_CACHE  model cache (default: $SHARED_DIR or $WORK, + /.hf_cache/hub)
#   PYTHON        use this interpreter as-is and skip building the environment
#   TORCH_EXTENSIONS_DIR  compiled-kernel cache (default: $WORK/.torch_extensions)
#   SPEEDBENCH_DIR  SPEED-Bench JSONL from scripts/prepare_speedbench.sh (default: $SHARED_DIR or $WORK, + /data/speed_bench)
#
# Exports: PYTHON, HF_HUB_CACHE, TMPDIR, TORCH_EXTENSIONS_DIR, SPEEDBENCH_DIR.
# One-time logins (on the login node; light): `hf auth login`, `wandb login`.

WORK="${WORK:-$(pwd)}"
SHARED_DIR="${SHARED_DIR:-}"
BASE="${SHARED_DIR:-$WORK}"
ENV_DIR="${ENV_DIR:-$BASE/.conda-env}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$BASE/.hf_cache/hub}"
# SPEED-Bench with full prompts, built once by scripts/prepare_speedbench.sh (read by specdec.data)
export SPEEDBENCH_DIR="${SPEEDBENCH_DIR:-$BASE/data/speed_bench}"
export TMPDIR="$WORK/.tmp"   # pip unpacks multi-GB wheels here; keep it off small node /tmp
export CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS:-$WORK/.conda_pkgs}"
# Per user: torch takes a lock inside this directory even when the kernel is already built.
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$WORK/.torch_extensions}"
export GPTQMODEL_TORCH_EXTENSIONS_DIR="$TORCH_EXTENSIONS_DIR"   # gptqmodel's own JIT cache (Marlin)
mkdir -p "$HF_HUB_CACHE" "$TMPDIR" "$CONDA_PKGS_DIRS" "$TORCH_EXTENSIONS_DIR"

_load_conda() {
    command -v conda >/dev/null 2>&1 && return 0
    # `module` is not always defined in non-interactive batch shells. Its init
    # scripts and `module load` can read unset variables, so relax `set -u` for both.
    set +u
    if ! type module >/dev/null 2>&1; then
        source /etc/profile.d/modules.sh 2>/dev/null || source /usr/share/lmod/lmod/init/bash 2>/dev/null || true
    fi
    module load anaconda 2>/dev/null
    set -u
    command -v conda >/dev/null 2>&1
}

_env_current() {
    [[ -x "$ENV_DIR/bin/python" && "$(cat "$ENV_DIR/.requirements.sha256" 2>/dev/null)" == "$(sha256sum requirements.txt | cut -d' ' -f1)" ]]
}

_build_env() {
    if [[ ! -x "$ENV_DIR/bin/python" ]]; then
        echo "[setup] Creating Python 3.11 environment at $ENV_DIR"
        if _load_conda; then
            conda create -y -q -p "$ENV_DIR" python=3.11 pip
        elif command -v python3.11 >/dev/null 2>&1; then
            python3.11 -m venv "$ENV_DIR"
        else
            echo "ERROR: no conda (module load anaconda) or python3.11 found to build the environment" >&2
            return 1
        fi
    fi

    if ! _env_current; then
        echo "[setup] Installing requirements.txt into $ENV_DIR"
        "$ENV_DIR/bin/python" -m pip install --no-cache-dir -q -r requirements.txt
        sha256sum requirements.txt | cut -d' ' -f1 > "$ENV_DIR/.requirements.sha256"
    fi
}

# Cross-node lock. flock does not hold across nodes on this filesystem, but mkdir
# is atomic. A job killed mid-build leaves the lock behind, so it expires after 2 h.
_lock() {
    local lock="$1" n=0
    until mkdir "$lock" 2>/dev/null; do
        if [[ -n "$(find "$lock" -maxdepth 0 -mmin +120 2>/dev/null)" ]]; then
            echo "[setup] Removing stale lock $lock"
            rmdir "$lock" 2>/dev/null || true
            continue
        fi
        (( n++ % 30 == 0 )) && echo "[setup] Waiting for another job to finish building $ENV_DIR"
        sleep 10
    done
}

if [[ -n "${PYTHON:-}" ]]; then
    echo "[setup] Using PYTHON=$PYTHON (environment build skipped)"
elif _env_current; then
    echo "[setup] Environment up to date ($ENV_DIR)"
    PYTHON="$ENV_DIR/bin/python"
else
    mkdir -p "$(dirname "$ENV_DIR")"
    if [[ ! -w "$(dirname "$ENV_DIR")" ]] || [[ -e "$ENV_DIR" && ! -w "$ENV_DIR" ]]; then
        echo "ERROR: environment at $ENV_DIR is missing or out of date with requirements.txt, and you cannot write to it." >&2
        echo "       Ask its owner to rebuild it (submit one job from their copy), or unset SHARED_DIR to build your own." >&2
        return 1
    fi
    _lock "$ENV_DIR.lockdir"
    trap 'rmdir "$ENV_DIR.lockdir" 2>/dev/null' EXIT
    _build_env
    rmdir "$ENV_DIR.lockdir" 2>/dev/null || true
    trap - EXIT
    echo "[setup] Environment ready ($ENV_DIR)"
    PYTHON="$ENV_DIR/bin/python"
fi
export PYTHON

# nvcc for gptqmodel's Marlin JIT build (GPU nodes provide it through the cuda module).
if ! command -v nvcc >/dev/null 2>&1; then
    set +u
    type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh 2>/dev/null || source /usr/share/lmod/lmod/init/bash 2>/dev/null || true
    module load cuda 2>/dev/null || true
    set -u
    command -v nvcc >/dev/null 2>&1 \
        && echo "[setup] nvcc: $(nvcc --version | grep -o 'release [0-9.]*')" \
        || echo "[setup] WARNING: no nvcc; loading a GPTQ checkpoint (Marlin) will fail" >&2
fi

# Models: a Hugging Face token with access to the gated Llama repos is required,
# also when they are already cached, since loading them checks the Hub.
if [[ -n "${MODELS+x}" && ${#MODELS[@]} -gt 0 ]]; then
    "$PYTHON" - "${MODELS[@]}" <<'PY'
import os, sys
from huggingface_hub import constants, get_token, snapshot_download

if not get_token():
    sys.exit("ERROR: no Hugging Face token. Run `hf auth login` once on the login node, or export HF_TOKEN.")
# original/ holds Meta's duplicate .pth checkpoint, which transformers never reads
IGNORE = ["original/*"]
for repo in sys.argv[1:]:
    if os.path.isdir(repo):
        print(f"[setup] Model {repo}: local directory", flush=True)
        continue
    try:
        snapshot_download(repo, ignore_patterns=IGNORE, local_files_only=True)
        print(f"[setup] Model {repo}: cached", flush=True)
        continue
    except Exception:
        pass
    if not os.access(constants.HF_HUB_CACHE, os.W_OK):
        sys.exit(f"ERROR: {repo} is not in {constants.HF_HUB_CACHE} and you cannot write there. "
                 "Ask its owner to download it (submit one job with that model), or unset SHARED_DIR.")
    print(f"[setup] Model {repo}: downloading", flush=True)
    snapshot_download(repo, ignore_patterns=IGNORE)
PY
fi
