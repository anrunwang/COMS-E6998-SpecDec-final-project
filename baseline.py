import argparse
import json
import time
from collections import Counter, defaultdict
from datetime import datetime

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from datasets import load_dataset
from pathlib import Path
import random
from tqdm import tqdm

DEFAULT_MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"

NUM_TESTS_PER_CATEGORY = 5

#PT change 1: swapped to 256 for max tokens given apparently thats what speed bench expects
MAX_NEW_TOKENS = 256

WARMUP_RUNS = 5
MEASURED_RUNS = 5

RANDOM_SEED = 42

def synchronize() -> None:                                                                                              # to wait for pending CUDA operations and ensure accurate wall-clock timing measurements
    if torch.cuda.is_available():
        torch.cuda.synchronize()

def main():
    parser = argparse.ArgumentParser(description="Benchmark a causal language model.")                                  # will accept model name as an argument, defaulting to DEFAULT_MODEL_ID if not provided
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_ID,
        help="Hugging Face model ID or local model path "
        f"(default: {DEFAULT_MODEL_ID})",
    )
    parser.add_argument(                                                                                                # will accept mode as an argument, defaulting to smoke test of randomly selected prompts if not provided
            "--mode",
            choices=("smoke", "full"),
            default="smoke",
            help="Run a reproducible per-category sample or all usable dataset prompts.",
    )
    parser.add_argument(                                                                                                # will accept output as an argument to specify where to store the results
        "--output",
        type=Path,
        help="Path for the JSON results file (defaults to a timestamped file in results/baseline).",
    )
    args = parser.parse_args()
    model_id = args.model
    mode = args.mode
    output_path = args.output or Path("results/baseline") / (f"speedbench_{args.mode}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")

    if torch.cuda.is_available():                                                                                       # assign CUDA device when available
        device = torch.device("cuda")
    else:
        raise RuntimeError("CUDA is unavailable. Check the GPU allocation.")

    def load_prompts():
        print("Loading SPEED-Bench qualitative split...", flush=True)

        dataset = load_dataset(                                                                                         # loads in test split of SpeedBench
            "nvidia/SPEED-Bench",
            "qualitative",
            split="test",
        )

        counts = Counter(row["category"] for row in dataset)                                                            # counts how many records per category (in test split it is 80)
        
        print(f"Dataset examples: {len(dataset)}")                                                                      # length of records (in test split it is 880)
        print("Category counts:", dict(counts))                                                                         # number of categories (11)

        columns = dataset.column_names
        print(f"Dataset columns: {columns}", flush=True)

        prompts = []

        if mode == "full":
            for row in dataset:
                turns = row["turns"]

                if not turns or not isinstance(turns[0], str) or not turns[0].strip():
                    continue

                prompts.append({
                    "question_id": row["question_id"],
                    "category": row["category"],
                    "prompt": turns[0],
                    "multiturn": row["multiturn"],
                })
        elif mode == "smoke":
            selected_counts = Counter()

            for row in dataset:
                category = row["category"]
                turns = row["turns"]

                if selected_counts[category] >= NUM_TESTS_PER_CATEGORY:
                    continue

                if not turns or not isinstance(turns[0], str) or not turns[0].strip():
                    continue

                prompts.append({
                    "question_id": row["question_id"],
                    "category": category,
                    "prompt": turns[0],
                    "multiturn": row["multiturn"],
                })

                selected_counts[category] += 1


        print(f"\nSelected {len(prompts)} prompts")
        selected_counts = Counter(item["category"] for item in prompts)

        for category, count in sorted(selected_counts.items()):
            print(f"  {category}: {count}")

        print("\nPrompt preview:")
        for item in prompts[:3]:
            preview = item["prompt"][:200].replace("\n", " ")
            print(f"\n[{item['category']}] {item['question_id']}")
            print(preview)

        return prompts

    def generate_and_measure(model, tokenizer, prompt, assistant_model=None):
        
        #PT change 1: swapped to chat version of tokenizer to match speedbench formatting
        prompt_chat = tokenizer.apply_chat_template(
            prompt,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        )

        inputs = tokenizer(prompt_chat, return_tensors="pt").to("cuda")

        synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()

        with torch.inference_mode():
            output = model.generate(
                **inputs,
                assistant_model=assistant_model,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
            )

        synchronize()
        elapsed = time.perf_counter() - start

        prompt_tokens = inputs["input_ids"].shape[1]
        generated_tokens = output.shape[1] - prompt_tokens
        peak_memory_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)

        text = tokenizer.decode(
            output[0, prompt_tokens:],
            skip_special_tokens=True,
        )

        #PT change 1: token output as a list and then return it
        token_list = output[0, prompt_tokens:].tolist()

        return {
            "latency_s": elapsed,
            "generated_tokens": generated_tokens,
            "tokens_per_sec": generated_tokens / elapsed if elapsed else 0,
            "prompt_tokens": prompt_tokens,
            "peak_memory_gib": peak_memory_gib,
            "output": text,
            "token_list": token_list,
        }

    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    print(f"Loading {model_id} in FP16...", flush=True)

    prompts = load_prompts()
    if not prompts:
        raise RuntimeError("No eligible prompts found.")
    
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()

    print("\nRunning warm-up...", flush=True)                                                                           # system warm-up to stabilize performance and avoid initial overheads
    for _ in range(WARMUP_RUNS):
        generate_and_measure(model, tokenizer, prompts[0]["prompt"])

    results = []

    total_runs = len(prompts) * MEASURED_RUNS                                                                           # each prompt will be ran 5 times and average will be taken
    print(
        f"\nRunning {total_runs} measured generations "
        f"({len(prompts)} prompts x {MEASURED_RUNS} trials)...",
        flush=True,
    )

    progress = tqdm(prompts, desc="Benchmarking prompts", unit="prompt")

    for i, item in enumerate(progress, start=1):
        for trial in range(1, MEASURED_RUNS + 1):
            metrics = generate_and_measure(
                model, tokenizer, item["prompt"]
            )

            #PT Change 1: added token list to row
            row = {
                "question_id": item["question_id"],
                "category": item["category"],
                "trial": trial,
                "prompt_tokens": metrics["prompt_tokens"],
                "generated_tokens": metrics["generated_tokens"],
                "latency_s": metrics["latency_s"],
                "tokens_per_sec": metrics["tokens_per_sec"],
                "peak_memory_gib": metrics["peak_memory_gib"],
                "output": metrics["output"],
                "token_list": metrics['token_list'],
            }
            results.append(row)

            # print(
            #     f"[{i}/{len(prompts)}] "
            #     f"{item['category']} trial {trial}: "
            #     f"{metrics['latency_s']:.3f}s, "
            #     f"{metrics['tokens_per_sec']:.2f} tok/s",
            #     flush=True,
            # )

    def mean(key):
        return sum(float(row[key]) for row in results) / len(results)

    #PT change 1: get latencies so that we can get percentiles and medians
    latencies = [row["latency_s"] for row in results]
    
    summary = {
        "model": model_id,
        "dataset": "nvidia/SPEED-Bench qualitative",
        "num_prompts": len(prompts),
        "total_measured_generations": len(results),
        "measured_runs_per_prompt": MEASURED_RUNS,
        "warmup_runs": WARMUP_RUNS,
        "max_new_tokens": MAX_NEW_TOKENS,
        "random_seed": RANDOM_SEED,
        "mean_latency_s": mean("latency_s"),
        "mean_tokens_per_sec": mean("tokens_per_sec"),
        "mean_peak_memory_gib": mean("peak_memory_gib"),
        "mean_prompt_tokens": mean("prompt_tokens"),
        "mean_generated_tokens": mean("generated_tokens"),
        "median_latency_s": np.median(latencies),
        "95p_latency_s": np.percentile(latencies, 95)
    }

    # print("\nBaseline summary:")
    # print(json.dumps(summary, indent=2))

    category_summary = {}
    for category in sorted(set(row["category"] for row in results)):
        category_results = [
            row for row in results if row["category"] == category
        ]

        category_summary[category] = {
            "num_prompts": len({
                row["question_id"] for row in category_results
            }),
            "num_generations": len(category_results),
            "mean_latency_s": sum(
                row["latency_s"] for row in category_results
            ) / len(category_results),
            "mean_tokens_per_sec": sum(
                row["tokens_per_sec"] for row in category_results
            ) / len(category_results),
            "mean_peak_memory_gib": sum(
                row["peak_memory_gib"] for row in category_results
            ) / len(category_results),
        }

    output = {
        "summary": summary,
        "category_summary": category_summary,
        "runs": results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=2)

    print("\n===== SPEED-Bench Baseline Summary =====")
    print(f"Model: {model_id}")
    print(f"Mode: {mode}")
    print(f"Prompts: {len(prompts)}")
    print(f"Measured generations: {len(results)}")
    print(f"Mean latency: {summary['mean_latency_s']:.3f} seconds")
    print(f"Mean throughput: {summary['mean_tokens_per_sec']:.2f} tokens/sec")
    print(f"Mean peak memory: {summary['mean_peak_memory_gib']:.2f} GiB")
    print(f"Mean prompt tokens: {summary['mean_prompt_tokens']:.1f}")
    print(f"Mean generated tokens: {summary['mean_generated_tokens']:.1f}")
    print(f"\nDetailed results saved to: {output_path.resolve()}")

if __name__ == "__main__":
    main()