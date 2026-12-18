#!/usr/bin/env python3
"""Plot E4 inference results and compare greedy generated token IDs.

Usage:
    python -m specdec.analysis.analyze_e4 --results e4_results.zip --outdir plots/e4

--results accepts a ZIP of benchmark JSONs or a directory of JSONs.
Requires: matplotlib (no GPU or Hugging Face dependencies).

Outputs:
    e4_performance.png      Performance metrics for 4 configurations
    e4_diagnostics.png      Prompt-latency traces and equal-output subset
    e4_summary.csv          Overall metrics
    token_agreement.csv     Pairwise exact-sequence / prefix comparison
    per_prompt_agreement.csv Per-prompt agreement versus eager
    first_divergence.png    First-difference location for each mode vs eager

This checks token-level equivalence, NOT semantic answer quality or logits.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import zipfile
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODES = ["eager", "static", "compile", "compile-dynamic"]
LABELS = {"eager": "Eager", "static": "Static KV", "compile": "Compile", "compile-dynamic": "Compile dynamic"}
COLORS = {"eager": "#2764ad", "static": "#dc8a1d", "compile": "#278657", "compile-dynamic": "#a35fb0"}


def read_jsons(path: Path):
    if path.is_dir():
        for file in sorted(path.rglob("*.json")):
            yield file.name, json.loads(file.read_text(encoding="utf-8"))
    elif zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            for name in sorted(archive.namelist()):
                if name.endswith(".json") and not name.endswith("/"):
                    yield Path(name).name, json.loads(archive.read(name))
    else:
        raise ValueError(f"Expected a directory or ZIP of JSONs: {path}")


def record_key(row):
    return str(row["question_id"]), int(row.get("trial", 1))


def prefix_length(left, right):
    for i, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return i
    return min(len(left), len(right))


def aggregate_throughput(runs):
    t = sum(r["latency_s"] for r in runs)
    return sum(r["generated_tokens"] for r in runs) / t if t else float("nan")


def write_csv(path: Path, rows: list[dict], fieldnames=None):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames or list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--outdir", type=Path, default=Path("plots/e4"))
    args = p.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    data_by_mode = {}
    for name, data in read_jsons(args.results):
        mode = data.get("summary", {}).get("draft_optimization")
        if mode not in MODES:
            continue
        if mode in data_by_mode:
            raise ValueError(f"Multiple runs for {mode}: {name}")
        data_by_mode[mode] = data
    missing = set(MODES) - set(data_by_mode)
    if missing:
        raise ValueError(f"Missing E4 modes: {sorted(missing)}")

    indexed = {}
    for mode in MODES:
        runs = data_by_mode[mode]["runs"]
        by_key = {record_key(r): r for r in runs}
        if len(by_key) != len(runs):
            raise ValueError(f"Duplicate question ID/trial in {mode}")
        indexed[mode] = by_key
    keys = list(indexed["eager"].keys())
    for mode in MODES[1:]:
        if set(indexed[mode]) != set(keys):
            raise ValueError(f"Prompt/trial keys differ for {mode}; compare only aligned runs")

    summary = []
    for mode in MODES:
        s = data_by_mode[mode]["summary"]
        runs = data_by_mode[mode]["runs"]
        summary.append({
            "mode": mode,
            "num_generations": len(runs),
            "mean_tokens_per_sec": s["mean_tokens_per_sec"],
            "aggregate_tokens_per_sec": aggregate_throughput(runs),
            "mean_tpot_ms": 1000 * s["mean_tpot_s"],
            "mean_ttft_ms": 1000 * s["mean_ttft_s"],
            "mean_latency_s": s["mean_latency_s"],
            "p95_latency_s": s["p95_latency_s"],
            "mean_peak_memory_gib": s["mean_peak_memory_gib"],
            "total_generated_tokens": sum(r["generated_tokens"] for r in runs),
        })
    write_csv(args.outdir / "e4_summary.csv", summary)

    # Compare token IDs, not decoded strings. A strict prefix is NOT full agreement.
    pairs = []
    for a, b in combinations(MODES, 2):
        first_positions = []
        exact = 0
        same_length = 0
        all_left_tokens = 0
        all_prefix_tokens = 0
        for key in keys:
            left = indexed[a][key]["token_list"]
            right = indexed[b][key]["token_list"]
            pref = prefix_length(left, right)
            first_positions.append(pref if left != right else None)
            exact += int(left == right)
            same_length += int(len(left) == len(right))
            all_left_tokens += len(left)
            all_prefix_tokens += pref
        divergent = [x for x in first_positions if x is not None]
        pairs.append({
            "mode_a": a,
            "mode_b": b,
            "prompts": len(keys),
            "exact_matches": exact,
            "exact_match_pct": 100 * exact / len(keys),
            "same_length_pct": 100 * same_length / len(keys),
            "mean_matching_prefix_tokens": statistics.mean(
                prefix_length(indexed[a][k]["token_list"], indexed[b][k]["token_list"])
                for k in keys
            ),
            "matching_prefix_tokens_pct_of_mode_a": 100 * all_prefix_tokens / all_left_tokens,
            "median_first_divergence_index_if_diverged": statistics.median(divergent) if divergent else None,
        })
    write_csv(args.outdir / "token_agreement.csv", pairs)

    # Each request vs eager: absolute zero-based first divergent position. None if identical.
    per_prompt = []
    for key in keys:
        ref = indexed["eager"][key]
        for mode in MODES[1:]:
            row = indexed[mode][key]
            left, right = ref["token_list"], row["token_list"]
            prefix = prefix_length(left, right)
            per_prompt.append({
                "question_id": key[0],
                "trial": key[1],
                "category": ref["category"],
                "comparison": f"eager_vs_{mode}",
                "exact_match": left == right,
                "same_length": len(left) == len(right),
                "eager_generated_tokens": len(left),
                "other_generated_tokens": len(right),
                "matching_prefix_tokens": prefix,
                "first_divergence_index_zero_based": prefix if left != right else "",
                "eager_latency_s": ref["latency_s"],
                "other_latency_s": row["latency_s"],
                "eager_tokens_per_sec": ref["tokens_per_sec"],
                "other_tokens_per_sec": row["tokens_per_sec"],
            })
    write_csv(args.outdir / "per_prompt_agreement.csv", per_prompt)

    # 2x2 performance overview
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    specs = [
        ("mean_tokens_per_sec", "Mean throughput", "tokens/sec"),
        ("aggregate_tokens_per_sec", "Aggregate throughput", "tokens/sec"),
        ("mean_tpot_ms", "Mean TPOT", "ms"),
        ("mean_latency_s", "Mean latency", "seconds"),
    ]
    for ax, (metric, title, units) in zip(axes.flat, specs):
        ax.bar([LABELS[m] for m in MODES], [next(r[metric] for r in summary if r["mode"] == m) for m in MODES],
               color=[COLORS[m] for m in MODES])
        ax.set_title(title)
        ax.set_ylabel(units)
        ax.tick_params(axis="x", labelrotation=15)
        ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(args.outdir / "e4_performance.png", dpi=180)
    plt.close(fig)

    # Per-prompt generation latencies, maintaining identical question order
    fig, axes = plt.subplots(2, 1, figsize=(13, 9))
    for mode in MODES:
        axes[0].plot(range(len(keys)), [indexed[mode][k]["latency_s"] for k in keys],
                     label=LABELS[mode], color=COLORS[mode], alpha=0.8, linewidth=1)
    axes[0].set_title("Generation latency in benchmark prompt order")
    axes[0].set_xlabel("Prompt index")
    axes[0].set_ylabel("Seconds")
    axes[0].grid(alpha=0.2)
    axes[0].legend(ncol=4, fontsize=9)

    matched_keys = [k for k in keys if indexed["eager"][k]["token_list"] == indexed["compile"][k]["token_list"]]
    throughput = [aggregate_throughput([indexed[mode][k] for k in matched_keys]) for mode in MODES]
    axes[1].bar([LABELS[m] for m in MODES], throughput, color=[COLORS[m] for m in MODES])
    axes[1].set_title(f"Aggregate throughput on exact eager–compile matching prompts (n={len(matched_keys)})")
    axes[1].set_ylabel("tokens/sec")
    axes[1].grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(args.outdir / "e4_diagnostics.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    for mode in MODES[1:]:
        first = [prefix_length(indexed["eager"][k]["token_list"], indexed[mode][k]["token_list"])
                 for k in keys if indexed["eager"][k]["token_list"] != indexed[mode][k]["token_list"]]
        if first:
            ax.hist(first, bins=25, histtype="step", linewidth=2,
                    label=f"Eager vs {LABELS[mode]} (n={len(first)})", color=COLORS[mode])
    ax.set_title("First differing output-token position (diverging requests only)")
    ax.set_xlabel("Zero-based token index")
    ax.set_ylabel("Number of requests")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(args.outdir / "first_divergence.png", dpi=180)
    plt.close(fig)

    print("\nOverall performance:")
    for r in summary:
        print(f"{r['mode']:16s}: mean={r['mean_tokens_per_sec']:.2f} tok/s, "
              f"aggregate={r['aggregate_tokens_per_sec']:.2f} tok/s, "
              f"generated={r['total_generated_tokens']}")
    print("\nExact token agreement:")
    for r in pairs:
        print(f"{r['mode_a']:16s} vs {r['mode_b']:16s}: "
              f"{r['exact_matches']}/{r['prompts']} = {r['exact_match_pct']:.1f}% "
              f"(mean matched prefix {r['mean_matching_prefix_tokens']:.1f} tokens)")
    print(f"\nSaved plots and CSV files to {args.outdir}")
    print("NOTE: exact tokens disagreeing does not prove lower answer quality; "
          "inspect first differences and check logits/quality separately.")


if __name__ == "__main__":
    main()
