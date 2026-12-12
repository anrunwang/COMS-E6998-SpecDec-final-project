import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt


def load_results(input_dir):
    results = {}

    for path in sorted(input_dir.glob("*.json")):
        with path.open() as f:
            data = json.load(f)

        summary = data["summary"]
        mode = summary["mode"]
        batch_size = summary["batch_size"]

        key = (mode, batch_size)

        if key in results:
            raise ValueError(f"Duplicate result: {key}")

        results[key] = data

    return results


def get_outputs(data):
    outputs = {}

    for batch in data["batches"]:
        for output in batch["outputs"]:
            qid = str(output["question_id"])

            if qid in outputs:
                raise ValueError(f"Duplicate question ID: {qid}")

            outputs[qid] = output["token_ids"]

    return outputs


def compare_results(results):
    rows = []

    batch_sizes = sorted({
        batch_size for _, batch_size in results
    })

    for batch_size in batch_sizes:
        baseline = results.get(("baseline", batch_size))
        speculative = results.get(("speculative", batch_size))

        if baseline is None or speculative is None:
            print(f"Skipping incomplete pair: batch={batch_size}")
            continue

        b = baseline["summary"]
        s = speculative["summary"]

        for key in [
            "max_new_tokens",
            "max_model_len",
            "subset",
            "gpu_memory_utilization",
        ]:
            if baseline["config"][key] != speculative["config"][key]:
                raise ValueError(f"Config mismatch: {key}")

        if baseline["environment"] != speculative["environment"]:
            raise ValueError(
                f"Environment mismatch at batch={batch_size}"
            )

        b_outputs = get_outputs(baseline)
        s_outputs = get_outputs(speculative)

        if list(b_outputs) != list(s_outputs):
            raise ValueError(
                f"Prompt mismatch at batch={batch_size}"
            )

        matches = sum(
            b_outputs[qid] == s_outputs[qid]
            for qid in b_outputs
        )

        exact_match_rate = matches / len(b_outputs)

        baseline_tps = b["throughput_tok_s"]
        speculative_tps = s["throughput_tok_s"]

        baseline_latency = b["mean_batch_latency_seconds"]
        speculative_latency = s["mean_batch_latency_seconds"]

        b_full = b["full_batch_throughput_tok_s"]
        s_full = s["full_batch_throughput_tok_s"]

        rows.append({
            "batch_size": batch_size,
            "num_prompts": len(b_outputs),
            "gamma": s["gamma"],
            "baseline_tokens": b["total_generated_tokens"],
            "speculative_tokens": s["total_generated_tokens"],
            "baseline_tok_s": baseline_tps,
            "speculative_tok_s": speculative_tps,
            "throughput_speedup": speculative_tps / baseline_tps,
            "baseline_latency_s": baseline_latency,
            "speculative_latency_s": speculative_latency,
            "latency_speedup": baseline_latency / speculative_latency,
            "baseline_full_batch_tok_s": b_full,
            "speculative_full_batch_tok_s": s_full,
            "full_batch_speedup": (
                s_full / b_full if b_full and s_full else None
            ),
            "baseline_requests_s": b["requests_per_second"],
            "speculative_requests_s": s["requests_per_second"],
            "exact_match_rate": exact_match_rate,
        })

    return rows


def save_csv(rows, output_dir):
    path = output_dir / "batch_sweep_summary.csv"

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)


def plot_comparison(
    rows, baseline_key, speculative_key,
    ylabel, title, filename, output_dir
):
    batch_sizes = [r["batch_size"] for r in rows]

    plt.figure(figsize=(8, 5))

    plt.plot(
        batch_sizes,
        [r[baseline_key] for r in rows],
        marker="o",
        label="Target-only",
    )

    plt.plot(
        batch_sizes,
        [r[speculative_key] for r in rows],
        marker="s",
        label="Speculative (1B draft)",
    )

    plt.xscale("log", base=2)
    plt.xticks(batch_sizes, batch_sizes)
    plt.xlabel("Batch size")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / filename, dpi=200)
    plt.close()


def plot_speedup(rows, output_dir):
    batch_sizes = [r["batch_size"] for r in rows]

    plt.figure(figsize=(8, 5))

    plt.plot(
        batch_sizes,
        [r["throughput_speedup"] for r in rows],
        marker="o",
        label="Overall throughput speedup",
    )

    plt.plot(
        batch_sizes,
        [r["full_batch_speedup"] for r in rows],
        marker="s",
        linestyle="--",
        label="Full-batch throughput speedup",
    )

    plt.axhline(
        1.0,
        linestyle=":",
        color="gray",
        label="Break-even",
    )

    plt.xscale("log", base=2)
    plt.xticks(batch_sizes, batch_sizes)
    plt.xlabel("Batch size")
    plt.ylabel("Speedup (x)")
    plt.title("Speculative Decoding Speedup vs Batch Size")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "batch_speedup.png", dpi=200)
    plt.close()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("results/batch_sweep"),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/batch_sweep_analysis"),
    )

    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    results = load_results(args.input_dir)
    rows = compare_results(results)

    if not rows:
        raise SystemExit("No complete benchmark pairs found.")

    save_csv(rows, args.output_dir)

    plot_comparison(
        rows,
        "baseline_tok_s",
        "speculative_tok_s",
        "Throughput (tokens/sec)",
        "Throughput vs Batch Size",
        "batch_throughput.png",
        args.output_dir,
    )

    plot_comparison(
        rows,
        "baseline_latency_s",
        "speculative_latency_s",
        "Mean batch latency (seconds)",
        "Latency vs Batch Size",
        "batch_latency.png",
        args.output_dir,
    )

    plot_speedup(rows, args.output_dir)

    print("\nBatch Sweep Results")
    print("-" * 75)

    for row in rows:
        print(
            f"B={row['batch_size']:2d} | "
            f"Baseline={row['baseline_tok_s']:.2f} tok/s | "
            f"Spec={row['speculative_tok_s']:.2f} tok/s | "
            f"Speedup={row['throughput_speedup']:.3f}x | "
            f"Match={row['exact_match_rate']:.1%}"
        )

    best = max(rows, key=lambda r: r["throughput_speedup"])

    print(
        f"\nBest speedup: {best['throughput_speedup']:.3f}x "
        f"at batch size {best['batch_size']}"
    )

    print(f"\nResults saved to {args.output_dir}")


if __name__ == "__main__":
    main()