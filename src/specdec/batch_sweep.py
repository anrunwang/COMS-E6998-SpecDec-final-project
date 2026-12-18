"""E3: Batch-size sweep for speculative decoding using vLLM."""

import argparse
import json
import time
from pathlib import Path

import torch
import vllm
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

from specdec.config import CHAT_TEMPLATE_DATE
from specdec.data import load_prompts


TARGET_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
DRAFT_MODEL = "meta-llama/Llama-3.2-1B-Instruct"


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--speculative", action="store_true")
    parser.add_argument("--gamma", type=int, default=3)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--subset", type=int, default=None)
    parser.add_argument("--mode", choices=["smoke", "full"], default="full")
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--output-dir", default="results/batch_sweep")

    return parser.parse_args()


def prepare_prompts(args):
    prompts = load_prompts(args.mode, subset=args.subset)

    tokenizer = AutoTokenizer.from_pretrained(TARGET_MODEL)

    prepared = []

    for item in prompts:
        token_ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": item["prompt"]}],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=False,
            date_string=CHAT_TEMPLATE_DATE,
        )

        if len(token_ids) + args.max_new_tokens > args.max_model_len:
            continue

        prepared.append({
            "question_id": item["question_id"],
            "category": item["category"],
            "prompt_token_ids": token_ids,
        })

    return prepared


def create_engine(args):
    config = {
        "model": TARGET_MODEL,
        "dtype": "bfloat16",
        "tensor_parallel_size": 1,
        "max_model_len": args.max_model_len,
        "max_num_seqs": args.batch_size,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "enable_prefix_caching": False,
        "enforce_eager": True,
        "seed": 42,
    }

    if args.speculative:
        config["speculative_config"] = {
            "model": DRAFT_MODEL,
            "num_speculative_tokens": args.gamma,
        }

    return LLM(**config)


def run_batch(llm, batch, sampling_params):
    inputs = [
        {"prompt_token_ids": item["prompt_token_ids"]}
        for item in batch
    ]

    start = time.perf_counter()

    outputs = llm.generate(
        inputs,
        sampling_params,
        use_tqdm=False,
    )

    elapsed = time.perf_counter() - start

    generated_tokens = sum(
        len(output.outputs[0].token_ids)
        for output in outputs
    )

    return {
        "batch_size": len(batch),
        "elapsed_seconds": elapsed,
        "generated_tokens": generated_tokens,
        "throughput_tok_s": generated_tokens / elapsed,
        "question_ids": [
            item["question_id"] for item in batch
        ],
        "outputs": [
            {
                "question_id": item["question_id"],
                "category": item["category"],
                "token_ids": list(output.outputs[0].token_ids),
            }
            for item, output in zip(batch, outputs)
        ],
    }


def main():
    args = parse_args()

    if args.batch_size < 1:
        raise ValueError("Batch size must be positive")

    mode = "speculative" if args.speculative else "baseline"

    print(f"Mode: {mode}", flush=True)
    print(f"Batch size: {args.batch_size}", flush=True)

    prompts = prepare_prompts(args)

    if not prompts:
        raise ValueError("No eligible prompts")

    print(f"Eligible prompts: {len(prompts)}", flush=True)

    llm = create_engine(args)

    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_new_tokens,
        seed=42,
    )

    # Warmup, excluded from measured results.
    print("Running warmup...", flush=True)

    run_batch(
        llm,
        prompts[:args.batch_size],
        sampling_params,
    )

    results = []

    for i in range(0, len(prompts), args.batch_size):
        batch = prompts[i:i + args.batch_size]

        result = run_batch(llm, batch, sampling_params)
        results.append(result)

        print(
            f"Batch {len(results)}: "
            f"{result['batch_size']} requests, "
            f"{result['elapsed_seconds']:.3f}s, "
            f"{result['throughput_tok_s']:.2f} tok/s",
            flush=True,
        )

    total_time = sum(
        r["elapsed_seconds"] for r in results
    )

    total_tokens = sum(
        r["generated_tokens"] for r in results
    )

    full_batches = [
        r for r in results
        if r["batch_size"] == args.batch_size
    ]

    full_batch_time = sum(
        r["elapsed_seconds"] for r in full_batches
    )

    full_batch_tokens = sum(
        r["generated_tokens"] for r in full_batches
    )

    summary = {
        "mode": mode,
        "batch_size": args.batch_size,
        "gamma": args.gamma if args.speculative else None,
        "num_prompts": len(prompts),
        "num_batches": len(results),
        "num_full_batches": len(full_batches),
        "total_generated_tokens": total_tokens,
        "total_elapsed_seconds": total_time,
        "throughput_tok_s": total_tokens / total_time,
        "requests_per_second": len(prompts) / total_time,
        "mean_batch_latency_seconds": total_time / len(results),
        "full_batch_throughput_tok_s": (
            full_batch_tokens / full_batch_time
            if full_batch_time > 0 else None
        ),
    }

    output = {
        "config": vars(args),
        "environment": {
            "vllm_version": vllm.__version__,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
        },
        "summary": summary,
        "batches": results,
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    filename = output_dir / f"{mode}_b{args.batch_size}.json"

    with open(filename, "w") as f:
        json.dump(output, f, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"Saved: {filename}", flush=True)


if __name__ == "__main__":
    main()