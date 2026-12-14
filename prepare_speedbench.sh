#!/bin/bash
#SBATCH --job-name=speedbench_prep
#SBATCH --time=0-02:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/speedbench_prep_%j.out
#SBATCH --error=logs/speedbench_prep_%j.err

set -euo pipefail

# Builds SPEED-Bench v1.1 with the real prompt text. The Hub copy replaces licensed
# prompts with a placeholder (494 of the 880 qualitative prompts); NVIDIA's
# speed_bench_prepare.py fetches each from its source dataset and fills it in.
# One time, from the repo root (no GPU needed):
#   sbatch -A edu -p short prepare_speedbench.sh
# Output: $SPEEDBENCH_DIR/{qualitative,throughput_1k}.jsonl (default data/speed_bench/,
# or the SHARED_DIR copy). Needs a Hugging Face token with access to cais/hle (gated:
# accept its terms on the Hub first). Each source's license applies to its prompts,
# so the files stay out of git.

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
test -f speed_bench_prepare.py || { echo "ERROR: submit from the repo root"; exit 1; }
mkdir -p logs

source ./setup_env.sh

# HLE is gated; without access the build fails midway, so check first.
"$PYTHON" -c "from huggingface_hub import HfApi; HfApi().auth_check('cais/hle', repo_type='dataset')" 2>/dev/null || {
    echo "ERROR: your Hugging Face token has no access to cais/hle. Open https://huggingface.co/datasets/cais/hle," >&2
    echo "       log in with the account of your token, accept the terms, wait for approval, then resubmit." >&2
    exit 1
}
echo "cais/hle: access OK"
mkdir -p "$SPEEDBENCH_DIR"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$(dirname "$HF_HUB_CACHE")/datasets}"

for config in qualitative throughput_1k; do
    "$PYTHON" speed_bench_prepare.py --config "$config" --dataset-revision v1.1 --format raw --output-dir "$SPEEDBENCH_DIR"
done

"$PYTHON" - "$SPEEDBENCH_DIR" <<'PY'
import json, sys
from collections import Counter
from pathlib import Path
for config in ("qualitative", "throughput_1k"):
    rows = [json.loads(line) for line in (Path(sys.argv[1]) / f"{config}.jsonl").open()]
    left = sum("FULL BENCHMARK DATA SHOULD BE FETCHED" in m["content"] for r in rows for m in r["messages"])
    print(f"{config}: {len(rows)} rows, placeholders left: {left}, categories: {dict(Counter(r['category'] for r in rows))}")
    assert left == 0
PY
echo "SPEED-Bench ready in $SPEEDBENCH_DIR"
