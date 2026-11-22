# setup_env.sh: make the Python environment and models ready inside a job.
# Source it from a job script running in the repo root:
#     MODELS=(meta-llama/Llama-3.1-8B-Instruct) source setup_env.sh
#
# Every step is skipped when already done, so only the first job pays for it:
#   1. Environment: created at ENV_DIR with Python 3.11 if missing; packages
#      (re)installed from requirements.txt only when that file changes.
#      A lock keeps two jobs that start together from building it twice.
#   2. Models: each entry of MODELS is downloaded into HF_HUB_CACHE
#      (files already in the cache are skipped).
#
# Optional settings (export before sbatch; sbatch passes them to the job):
#   WORK          where the environment, caches and temp files live (default: repo root,
#                 so clone the repo into your course folder, not home)
#   ENV_DIR       environment path (default: $WORK/.conda-env)
#   HF_HUB_CACHE  model cache (default: $WORK/.hf_cache/hub)
#   PYTHON        use this interpreter as-is and skip building the environment
#
# Exports: PYTHON, HF_HUB_CACHE, TMPDIR.
# One-time logins (on the login node; light): `hf auth login`, `wandb login`.

WORK="${WORK:-$(pwd)}"
ENV_DIR="${ENV_DIR:-$WORK/.conda-env}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$WORK/.hf_cache/hub}"
export TMPDIR="$WORK/.tmp"   # pip unpacks multi-GB wheels here; keep it off small node /tmp
export CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS:-$WORK/.conda_pkgs}"
mkdir -p "$HF_HUB_CACHE" "$TMPDIR" "$CONDA_PKGS_DIRS"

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

    local stamp="$ENV_DIR/.requirements.sha256"
    local want
    want="$(sha256sum requirements.txt | cut -d' ' -f1)"
    if [[ ! -f "$stamp" || "$(cat "$stamp")" != "$want" ]]; then
        echo "[setup] Installing requirements.txt into $ENV_DIR"
        "$ENV_DIR/bin/python" -m pip install --no-cache-dir -q -r requirements.txt
        echo "$want" > "$stamp"
    else
        echo "[setup] Environment up to date ($ENV_DIR)"
    fi
}

if [[ -n "${PYTHON:-}" ]]; then
    echo "[setup] Using PYTHON=$PYTHON (environment build skipped)"
else
    mkdir -p "$(dirname "$ENV_DIR")"
    exec 9>"$ENV_DIR.lock"
    flock 9
    _build_env
    flock -u 9
    exec 9>&-
    PYTHON="$ENV_DIR/bin/python"
fi
export PYTHON

# Models: needs a Hugging Face token with access to the gated Llama repos.
if [[ -n "${MODELS+x}" && ${#MODELS[@]} -gt 0 ]]; then
    "$PYTHON" - "${MODELS[@]}" <<'PY'
import sys
from huggingface_hub import get_token, snapshot_download

if not get_token():
    sys.exit("ERROR: no Hugging Face token. Run `hf auth login` once on the login node, or export HF_TOKEN.")
for repo in sys.argv[1:]:
    print(f"[setup] Model {repo}", flush=True)
    # original/ holds Meta's duplicate .pth checkpoint, which transformers never reads
    snapshot_download(repo, ignore_patterns=["original/*"])
PY
fi
