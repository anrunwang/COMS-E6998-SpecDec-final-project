"""Lossless check: compare a speculative run's tokens with its target running alone.

With greedy decoding, speculative decoding should reproduce the target's tokens.
Rare late mismatches from FP16 rounding at near-ties are expected; many early
mismatches mean a bug. The same check compares ENGINE=hf with ENGINE=custom runs.

    python compare_outputs.py results/baseline/<R0>.json results/baseline/<R2>.json
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def first_mismatch(a, b):
    """Index of the first differing token, len(shorter) if one is a prefix of the other, None if equal."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def rows_by_key(path):
    return {(row["question_id"], row["trial"]): row for row in json.loads(Path(path).read_text())["runs"]}


def compare(reference_path, candidate_path, early_threshold=32):
    ref = rows_by_key(reference_path)
    cand = rows_by_key(candidate_path)

    pairs = []
    for key, c_row in cand.items():
        # Greedy target output is the same in every trial; fall back to trial 1.
        r_row = ref.get(key) or ref.get((key[0], 1))
        if r_row is None:
            continue
        idx = first_mismatch(r_row["token_list"], c_row["token_list"])
        pairs.append({
            "question_id": key[0],
            "trial": key[1],
            "category": c_row["category"],
            "exact": idx is None,
            "first_mismatch": idx,
            "reference_len": len(r_row["token_list"]),
            "candidate_len": len(c_row["token_list"]),
        })

    if not pairs:
        raise SystemExit("No matching (question_id, trial) pairs between the two files.")

    num_exact = sum(p["exact"] for p in pairs)
    mismatches = [p["first_mismatch"] for p in pairs if not p["exact"]]
    by_category = defaultdict(list)
    for p in pairs:
        by_category[p["category"]].append(p["exact"])

    summary = {
        "reference": str(reference_path),
        "candidate": str(candidate_path),
        "num_pairs": len(pairs),
        "num_exact": num_exact,
        "exact_fraction": num_exact / len(pairs),
        "num_mismatched": len(mismatches),
        "median_first_mismatch": float(np.median(mismatches)) if mismatches else None,
        "min_first_mismatch": min(mismatches) if mismatches else None,
        f"num_early_mismatches_lt_{early_threshold}": sum(m < early_threshold for m in mismatches),
        "exact_fraction_by_category": {c: sum(v) / len(v) for c, v in sorted(by_category.items())},
    }
    return summary, pairs


def main():
    parser = argparse.ArgumentParser(description="Compare token outputs of two baseline result files.")
    parser.add_argument("reference", type=Path, help="Target-alone results JSON (e.g. R0).")
    parser.add_argument("candidate", type=Path, help="Speculative results JSON with the same target (e.g. R2).")
    parser.add_argument("--early-threshold", type=int, default=32, help="Mismatches before this token index count as early.")
    parser.add_argument("--output", type=Path, help="Optional JSON path for the summary and per-pair results.")
    args = parser.parse_args()

    summary, pairs = compare(args.reference, args.candidate, args.early_threshold)
    print(json.dumps(summary, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"summary": summary, "pairs": pairs}, indent=2))


if __name__ == "__main__":
    main()
