
import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

RESULTS_DIR = Path("results/baseline")
OUTPUT_DIR = Path("results/sweep_analysis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "meta-llama/Llama-3.1-8B-Instruct"

# Load benchmark results.
experiments = []

for path in RESULTS_DIR.glob("*.json"):
    with path.open() as f:
        data = json.load(f)

    summary = data["summary"]

    if summary.get("model") != TARGET:
        continue

    if summary.get("mode") != "full":
        continue

    experiments.append((path, data))

# Identify target-only baseline.
baselines = [
    (path, data)
    for path, data in experiments
    if not data["summary"].get("draft")
]

if len(baselines) != 1:
    raise ValueError(
        "Expected exactly one target-only baseline. "
        "Select the appropriate baseline file."
    )

baseline_path, baseline = baselines[0]

rows = []
category_rows = []

def prompt_keys(data):
    return {
        (r["category"], r["question_id"])
        for r in data["runs"]
    }

for path, data in experiments:
    s = data["summary"]

    if not s.get("draft"):
        continue

    b = baseline["summary"]

    # Prevent comparisons across incompatible workloads.
    settings = ["dataset", "max_new_tokens", "seed"]

    if any(s.get(k) != b.get(k) for k in settings):
        print(f"Skipping incompatible run: {path.name}")
        continue

    if prompt_keys(data) != prompt_keys(baseline):
        print(f"Skipping different prompt set: {path.name}")
        continue

    env_keys = [
        "gpu_name",
        "model_precision",
        "pytorch_ver",
        "transformers_ver",
        "cuda_ver",
    ]

    if any(
        data["environment"].get(k)
        != baseline["environment"].get(k)
        for k in env_keys
    ):
        print(f"Skipping different environment: {path.name}")
        continue

    draft = s["draft"].split("/")[-1]
    gamma = s["gamma"]

    rows.append({
        "draft": draft,
        "gamma": gamma,
        "alpha": s["alpha"],
        "tau": s["tau"],
        "throughput": s["mean_tokens_per_sec"],
        "speedup": (
            b["mean_latency_s"] / s["mean_latency_s"]
        ),
        "throughput_ratio": (
            s["mean_tokens_per_sec"]
            / b["mean_tokens_per_sec"]
        ),
        "ttft": s["median_ttft_s"],
        "tpot": s["median_tpot_s"],
        "memory_gib": s["mean_peak_memory_gib"],
        "num_prompts": s["num_prompts"],
        "measured_runs": s["measured_runs_per_prompt"],
        "source": path.name,
    })

    for category, metrics in data["category_summary"].items():
        base_metrics = baseline["category_summary"][category]

        category_rows.append({
            "draft": draft,
            "gamma": gamma,
            "category": category,
            "alpha": metrics["alpha"],
            "tau": metrics["tau"],
            "throughput": metrics["mean_tokens_per_sec"],
            "speedup": (
                base_metrics["mean_latency_s"]
                / metrics["mean_latency_s"]
            ),
        })

if not rows:
    raise ValueError("No comparable speculative runs found.")

df = pd.DataFrame(rows).sort_values(["draft", "gamma"])
categories = pd.DataFrame(category_rows)

if df.duplicated(["draft", "gamma"]).any():
    raise ValueError(
        "Duplicate configurations found. "
        "Select one result per configuration first."
    )

df.to_csv(OUTPUT_DIR / "summary.csv", index=False)
categories.to_csv(OUTPUT_DIR / "categories.csv", index=False)

# Overall performance graphs.
metrics = {
    "alpha": "Acceptance rate",
    "tau": "Generated tokens per round",
    "speedup": "Latency speedup (x)",
    "throughput": "Throughput (tokens/sec)",
    "memory_gib": "Mean peak GPU memory (GiB)",
    "ttft": "Median TTFT (seconds)",
    "tpot": "Median TPOT (seconds)",
}

for metric, ylabel in metrics.items():
    fig, ax = plt.subplots(figsize=(8, 5))

    for draft, group in df.groupby("draft"):
        ax.plot(
            group["gamma"],
            group[metric],
            marker="o",
            label=draft,
        )

    if metric == "speedup":
        ax.axhline(1, linestyle="--", label="Target baseline")

    if metric == "throughput":
        ax.axhline(
            baseline["summary"]["mean_tokens_per_sec"],
            linestyle="--",
            label="Target baseline",
        )

    ax.set_xlabel("Speculation length (gamma)")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{ylabel} vs speculation length")
    ax.set_xticks(sorted(df["gamma"].unique()))
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"{metric}.png", dpi=200)
    plt.close(fig)

# Category-level heatmaps.
for draft, group in categories.groupby("draft"):
    for metric in ["alpha", "speedup"]:
        pivot = group.pivot(
            index="category",
            columns="gamma",
            values=metric,
        )

        fig, ax = plt.subplots(figsize=(9, 7))

        image = ax.imshow(
            pivot.values,
            aspect="auto",
            cmap="viridis",
            **({"vmin": 0, "vmax": 1} if metric == "alpha" else {}),
        )

        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels(pivot.columns)
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(pivot.index)

        ax.set_xlabel("Speculation length (gamma)")
        ax.set_title(f"{draft}: {metric} by category")

        fig.colorbar(image, ax=ax)

        fig.tight_layout()
        fig.savefig(
            OUTPUT_DIR / f"{draft}_{metric}_heatmap.png",
            dpi=200,
        )
        plt.close(fig)

print(df.to_string(index=False))
print(f"\nResults saved to {OUTPUT_DIR}")

# ============================================================
# E1: Extended workload-level analysis
# ============================================================

# 1. Best configuration per category, ranked by latency speedup.
best = categories.loc[
    categories.groupby("category")["speedup"].idxmax()
].sort_values("category").copy()

best.to_csv(
    OUTPUT_DIR / "best_by_category.csv",
    index=False,
)

# 2. Acceptance rate versus speedup correlations.
correlation_rows = []

for draft, group in categories.groupby("draft"):
    correlation_rows.append({
        "draft": draft,
        "pearson": group["alpha"].corr(group["speedup"]),
        "spearman": group["alpha"].corr(
            group["speedup"], method="spearman"
        ),
        "observations": len(group),
    })

correlation_rows.append({
    "draft": "All models",
    "pearson": categories["alpha"].corr(categories["speedup"]),
    "spearman": categories["alpha"].corr(
        categories["speedup"], method="spearman"
    ),
    "observations": len(categories),
})

correlations = pd.DataFrame(correlation_rows)

correlations.to_csv(
    OUTPUT_DIR / "correlations.csv",
    index=False,
)

# 3. Acceptance versus speedup scatter plot.
fig, ax = plt.subplots(figsize=(9, 6))

for draft, group in categories.groupby("draft"):
    ax.scatter(
        group["alpha"] * 100,
        group["speedup"],
        label=draft,
        alpha=0.65,
        s=40,
    )

ax.axhline(1, linestyle="--", color="gray",
           label="Target-only baseline")

ax.set_xlabel("Draft token acceptance rate (%)")
ax.set_ylabel("Latency speedup (x)")
ax.set_title("Acceptance Rate vs Latency Speedup")
ax.legend()
ax.grid(alpha=0.25)

fig.tight_layout()
fig.savefig(
    OUTPUT_DIR / "acceptance_vs_speedup.png",
    dpi=300,
)
plt.close(fig)

# 4. Category-specific speedup curves for the 1B draft.
small = categories[
    categories["draft"] == "Llama-3.2-1B-Instruct"
].copy()

fig, ax = plt.subplots(figsize=(11, 7))

for category, group in small.groupby("category"):
    group = group.sort_values("gamma")

    ax.plot(
        group["gamma"],
        group["speedup"],
        marker="o",
        label=category,
    )

ax.axhline(1, linestyle="--", color="black",
           label="Target-only baseline")

ax.set_xlabel("Speculation length (gamma)")
ax.set_ylabel("Latency speedup (x)")
ax.set_title("Workload Sensitivity of Speculative Decoding")
ax.set_xticks(sorted(small["gamma"].unique()))
ax.legend(ncol=2)
ax.grid(alpha=0.25)

fig.tight_layout()
fig.savefig(
    OUTPUT_DIR / "category_speedup.png",
    dpi=300,
)
plt.close(fig)

# 5. Best gamma per category.
fig, ax = plt.subplots(figsize=(9, 6))

ax.barh(best["category"], best["gamma"])
ax.invert_yaxis()
ax.set_xlabel("Best observed speculation length (gamma)")
ax.set_title("Optimal Speculation Length by Workload")
ax.set_xticks(sorted(categories["gamma"].unique()))
ax.grid(axis="x", alpha=0.25)

fig.tight_layout()
fig.savefig(
    OUTPUT_DIR / "best_gamma_by_category.png",
    dpi=300,
)
plt.close(fig)

# 6. Compare fixed gamma with retrospective category selection.
# Aggregate using actual baseline category latencies and
# prompt counts rather than averaging speedup ratios.

baseline_counts = (
    pd.DataFrame(baseline["runs"])
    .groupby("category")
    .size()
    .to_dict()
)

baseline_latencies = {
    category: metrics["mean_latency_s"]
    for category, metrics
    in baseline["category_summary"].items()
}

baseline_total = sum(
    baseline_counts[c] * baseline_latencies[c]
    for c in baseline_counts
)

def aggregate_speedup(selection):
    if selection["category"].duplicated().any():
        raise ValueError("Duplicate category in policy.")

    if set(selection["category"]) != set(baseline_counts):
        raise ValueError("Incomplete category coverage.")

    estimated_total = sum(
        baseline_counts[row.category]
        * baseline_latencies[row.category]
        / row.speedup
        for row in selection.itertuples()
    )

    return baseline_total / estimated_total

policy_rows = []

for (draft, gamma), group in categories.groupby(
    ["draft", "gamma"]
):
    policy_rows.append({
        "policy": f"{draft}, gamma={gamma}",
        "aggregate_speedup": aggregate_speedup(group),
        "selection": "fixed",
    })

policy_rows.append({
    "policy": "Best configuration per category",
    "aggregate_speedup": aggregate_speedup(best),
    "selection": "retrospective oracle",
})

policies = pd.DataFrame(policy_rows).sort_values(
    "aggregate_speedup",
    ascending=False,
)

policies.to_csv(
    OUTPUT_DIR / "gamma_policy_comparison.csv",
    index=False,
)

best_fixed = policies[
    policies["selection"] == "fixed"
].iloc[0]

oracle_speedup = aggregate_speedup(best)

relative_gain = (
    oracle_speedup / best_fixed["aggregate_speedup"] - 1
) * 100

# 7. Compare 1B and 3B draft performance.
comparison = categories.pivot(
    index=["category", "gamma"],
    columns="draft",
    values=["alpha", "speedup", "throughput"],
)

comparison.to_csv(
    OUTPUT_DIR / "draft_model_comparison.csv"
)

print("\n=== BEST CONFIGURATION PER CATEGORY ===")
print(best.to_string(index=False))

print("\n=== ACCEPTANCE / SPEEDUP CORRELATIONS ===")
print(correlations.to_string(index=False))

print("\n=== GAMMA POLICY COMPARISON ===")
print(policies.to_string(index=False))

print(
    f"\nRetrospective oracle improvement over best "
    f"fixed policy: {relative_gain:.3f}%"
)

print(f"\nExtended E1 analysis saved to {OUTPUT_DIR}")


# ============================================================
# E1: Speculative decoding cost decomposition
# ============================================================

timing_rows = []

for row in df.itertuples():
    path = RESULTS_DIR / row.source

    with path.open() as f:
        s = json.load(f)["summary"]

    timing_rows.append({
        "draft": row.draft,
        "gamma": row.gamma,
        "alpha": s["alpha"],
        "tau": s["tau"],
        "mean_rounds": s["mean_rounds"],
        "first_round_ms": s["mean_first_round_ms"],
        "round_ms": s["mean_round_ms"],
        "draft_ms": s["mean_draft_ms_per_round"],
        "verify_ms": s["mean_verify_ms_per_round"],
        "overhead_ms": s["mean_overhead_ms_per_round"],
        "draft_ms_per_token": s["mean_draft_ms_per_token"],
        "c_inrun": s["mean_c_inrun"],
        "estimated_ms_per_output_token": (
            s["mean_round_ms"] / s["tau"]
        ),
        "speedup": row.speedup,
        "throughput": row.throughput,
    })

timings = pd.DataFrame(timing_rows).sort_values(
    ["draft", "gamma"]
)

timings["draft_fraction"] = (
    timings["draft_ms"] / timings["round_ms"]
)

timings["verify_fraction"] = (
    timings["verify_ms"] / timings["round_ms"]
)

timings.to_csv(
    OUTPUT_DIR / "timing_breakdown.csv",
    index=False,
)

# Stacked round cost decomposition.
fig, axes = plt.subplots(
    1, 2, figsize=(13, 5), sharey=True
)

for ax, (draft, group) in zip(
    axes, timings.groupby("draft")
):
    ax.bar(
        group["gamma"],
        group["draft_ms"],
        label="Draft generation",
    )

    ax.bar(
        group["gamma"],
        group["verify_ms"],
        bottom=group["draft_ms"],
        label="Target verification",
    )

    ax.bar(
        group["gamma"],
        group["overhead_ms"],
        bottom=group["draft_ms"] + group["verify_ms"],
        label="Other overhead",
    )

    ax.set_title(draft)
    ax.set_xlabel("Speculation length (gamma)")
    ax.set_xticks(group["gamma"])
    ax.grid(axis="y", alpha=0.25)

axes[0].set_ylabel("Mean round time (ms)")
axes[1].legend()

fig.suptitle("Speculative Decoding Cost Decomposition")
fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "round_cost_breakdown.png",
    dpi=300,
)

plt.close(fig)

# Estimated steady-state cost per generated token.
fig, ax = plt.subplots(figsize=(9, 6))

for draft, group in timings.groupby("draft"):
    ax.plot(
        group["gamma"],
        group["estimated_ms_per_output_token"],
        marker="o",
        label=draft,
    )

ax.set_xlabel("Speculation length (gamma)")
ax.set_ylabel("Estimated milliseconds per output token")
ax.set_title("Amortized Speculative Decoding Cost")
ax.set_xticks(sorted(timings["gamma"].unique()))
ax.legend()
ax.grid(alpha=0.25)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "amortized_token_cost.png",
    dpi=300,
)

plt.close(fig)

print("\n=== SPECULATIVE DECODING COST BREAKDOWN ===")
print(timings.round(4).to_string(index=False))

