#!/usr/bin/env python3
"""Plot SPEED-Bench speculative-decoding gamma sweeps.

Usage:
    python -m specdec.analysis.plot_gamma_sweep --results gamma_sweep_results.zip \
      --baseline Llama-3.1-8B-Instruct-r1_full_14056141.json \
      --outdir plots/gamma

--results may be a ZIP of benchmark JSON files or a directory of JSON files.
Requires: matplotlib (no GPU or Hugging Face dependencies).
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

METRICS = [
    ("throughput", "Average Throughput (tokens/sec)"),
    ("tpot_ms", "Average TPOT (ms)"),
    ("ttft_ms", "Average TTFT (ms)"),
    ("memory_gib", "Average Peak memory (GiB)"),
    ("latency_s", "Mean latency (s)"),
    ("acceptance_pct", "Acceptance rate (%)"),
    ("tau", "Accepted tokens per round (τ)"),
]
STYLES = {"1B": {"color": "#2676b8"}, "3B": {"color": "#e76f1f"}}


def read_jsons(path: Path):
    """Yield (filename, parsed JSON) from a directory or zip archive."""
    if path.is_dir():
        files = sorted(path.rglob("*.json"))
        for file in files:
            yield file.name, json.loads(file.read_text(encoding="utf-8"))
    elif zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            for name in sorted(archive.namelist()):
                if name.endswith(".json") and not name.endswith("/"):
                    yield Path(name).name, json.loads(archive.read(name))
    else:
        raise ValueError(f"Expected a directory or ZIP of JSONs: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, help="8B-only full benchmark JSON")
    parser.add_argument("--outdir", type=Path, default=Path("plots/gamma"))
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    rows = []
    for filename, data in read_jsons(args.results):
        s = data.get("summary", {})
        draft = s.get("draft")
        gamma = s.get("gamma")
        if not draft or gamma is None:
            continue
        m = re.search(r"Llama-3\.2-(1B|3B)-Instruct", str(draft))
        if not m:
            continue
        size = m.group(1)
        rows.append({
            "draft": size,
            "gamma": int(gamma),
            "filename": filename,
            "num_generations": s.get("num_generations"),
            "throughput": s["mean_tokens_per_sec"],
            "tpot_ms": s["mean_tpot_s"] * 1000,
            "ttft_ms": s["mean_ttft_s"] * 1000,
            "memory_gib": s["mean_peak_memory_gib"],
            "latency_s": s["mean_latency_s"],
            # Preserve the report's run-wide acceptance metric rather than the
            # arithmetic mean of request-level acceptance rates.
            "acceptance_pct": s["alpha"] * 100,
            "tau": s["tau"],
        })
    rows.sort(key=lambda r: (r["draft"], r["gamma"]))
    if len({(r['draft'], r['gamma']) for r in rows}) != len(rows):
        raise ValueError("Duplicate draft/gamma configurations in results")
    if not rows:
        raise ValueError("No matching 1B/3B speculative-decoding results found")
    if len(rows) != 16:
        print(f"NOTE: found {len(rows)} gamma configurations; expected 16 for complete sweep")

    baseline = {}
    if args.baseline:
        data = json.loads(args.baseline.read_text(encoding="utf-8"))
        s = data["summary"]
        if s.get("draft") is not None:
            raise ValueError("Baseline JSON must be a target-only run")
        baseline = {
            "throughput": s["mean_tokens_per_sec"],
            "tpot_ms": s["mean_tpot_s"] * 1000,
            "ttft_ms": s["mean_ttft_s"] * 1000,
            "memory_gib": s["mean_peak_memory_gib"],
            "latency_s": s["mean_latency_s"],
        }

    def draw(ax, key, title):
        for size in ("1B", "3B"):
            pts = [r for r in rows if r["draft"] == size]
            if pts:
                ax.plot([r["gamma"] for r in pts], [r[key] for r in pts],
                        marker="o", label=f"{size} draft", **STYLES[size])
        if key in baseline:
            ax.axhline(baseline[key], linestyle="--", linewidth=1.6,
                       color="gray", label="8B only baseline")
        ax.set_title(title)
        ax.set_xlabel("Gamma (γ)")
        ax.set_xticks(range(1, 9))
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    for key, title in METRICS:
        fig, ax = plt.subplots(figsize=(7, 5))
        draw(ax, key, title)
        fig.tight_layout()
        fig.savefig(args.outdir / f"{key}.png", dpi=180)
        plt.close(fig)

    fig, axes = plt.subplots(4, 2, figsize=(14, 16))
    flat = list(axes.flat)
    for ax, (key, title) in zip(flat, METRICS):
        draw(ax, key, title)
    flat[-1].set_visible(False)
    fig.suptitle("Gamma sweep: 1B vs 3B drafts and 8B-only baseline", fontsize=16)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(args.outdir / "gamma_sweep_overview.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    with (args.outdir / "gamma_sweep_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(METRICS)} charts, overview, and CSV to {args.outdir}")
    if baseline:
        print("8B-only baseline:", baseline)


if __name__ == "__main__":
    main()
