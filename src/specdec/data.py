"""SPEED-Bench prompts: load the prepared JSONL and select the prompts a run uses."""

import json
import os
from collections import Counter
from pathlib import Path

from specdec.config import NUM_TESTS_PER_CATEGORY, SPEEDBENCH_PLACEHOLDER, SPEEDBENCH_REVISION


def load_speedbench(config="qualitative"):
    """Rows of a SPEED-Bench config built by prepare_speedbench.sh, in Hub order.

    The Hub copy replaces licensed prompts with a placeholder; the prepared JSONL has
    the real text fetched from each source. Each row keeps the Hub fields, with
    `messages` (the user turns) in place of `turns`.
    """
    path = Path(os.environ.get("SPEEDBENCH_DIR", "data/speed_bench")) / f"{config}.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing. Build it once: sbatch scripts/prepare_speedbench.sh")
    rows = [json.loads(line) for line in path.open(encoding="utf-8")]
    if any(SPEEDBENCH_PLACEHOLDER in m["content"] for row in rows for m in row["messages"]):
        raise ValueError(f"{path} still contains placeholder prompts; rebuild it with prepare_speedbench.sh")
    return rows


def select_prompts(rows, mode, subset=None):
    """First user turn of each usable row: every row in full mode, the first
    NUM_TESTS_PER_CATEGORY per category in smoke mode; then the first `subset`."""
    prompts = []
    selected = Counter()
    for row in rows:
        category = row["category"]
        turns = [m["content"] for m in row["messages"]]
        if mode == "smoke" and selected[category] >= NUM_TESTS_PER_CATEGORY:
            continue
        if not turns or not isinstance(turns[0], str) or not turns[0].strip():
            continue
        prompts.append({"question_id": row["question_id"], "category": category, "prompt": turns[0]})
        selected[category] += 1
    return prompts if subset is None else prompts[:subset]


def load_prompts(mode, subset=None):
    print(f"Loading SPEED-Bench qualitative ({SPEEDBENCH_REVISION}, full prompts)...", flush=True)
    rows = load_speedbench("qualitative")
    print(f"Dataset examples: {len(rows)}")
    print("Category counts:", dict(Counter(row["category"] for row in rows)), flush=True)

    prompts = select_prompts(rows, mode, subset)

    print(f"\nSelected {len(prompts)} prompts")
    for category, count in sorted(Counter(p["category"] for p in prompts).items()):
        print(f"  {category}: {count}")
    print("\nPrompt preview:")
    for item in prompts[:3]:
        print(f"\n[{item['category']}] {item['question_id']}")
        print(item["prompt"][:200].replace("\n", " "))
    return prompts
