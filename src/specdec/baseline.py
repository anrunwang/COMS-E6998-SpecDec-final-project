"""SPEED-Bench benchmark: a model alone, or speculative decoding (HF assisted generation).

    python -m specdec.baseline --model meta-llama/Llama-3.1-8B-Instruct                  # 8B target alone
    python -m specdec.baseline --model meta-llama/Llama-3.2-1B-Instruct                  # 1B draft alone
    python -m specdec.baseline --model meta-llama/Llama-3.1-8B-Instruct \\
        --draft meta-llama/Llama-3.2-1B-Instruct --gamma 3                               # 1B -> 8B
    ... --draft-optimization draft-compile                                               # E4: compiled draft
    ... --model results/<gptq checkpoint dir>                                            # GPTQ W4A16 target

BF16 by default (--dtype fp16 for FP16), batch size 1, greedy decoding, chat template.
Results go to one JSON file: summary, per-category summary, every measured run, environment.
"""

import argparse
import contextlib
import time
from datetime import datetime
from pathlib import Path

import torch
import transformers
from tqdm import tqdm
from transformers import AutoTokenizer

from specdec import metrics as sm
from specdec import report, tracking
from specdec.config import (
    CHAT_TEMPLATE_DATE, DEFAULT_DTYPE, DEFAULT_MODEL_ID, DRAFT_OPTIMIZATIONS, DTYPES, MAX_NEW_TOKENS,
    MEASURED_RUNS, RANDOM_SEED, WARMUP_RUNS,
)
from specdec.data import load_prompts
from specdec.models import apply_draft_optimization, configure_draft, is_gptq_checkpoint, load_model, precision_label


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Benchmark a causal language model on SPEED-Bench (optionally with a draft model).")
    p.add_argument("--model", default=DEFAULT_MODEL_ID, help=f"Hugging Face ID or local path of the model whose output we keep (default: {DEFAULT_MODEL_ID}).")
    p.add_argument("--draft", default=None, help="Draft model for speculative decoding. Omit for a model-alone run.")
    p.add_argument("--gamma", type=int, default=4, help="Draft tokens proposed per round (fixed every round). Used only with --draft.")
    p.add_argument("--dtype", choices=sorted(DTYPES), default=DEFAULT_DTYPE, help="Precision of the models (a GPTQ model's activations).")
    p.add_argument("--draft-optimization", choices=DRAFT_OPTIMIZATIONS, default=None,
                   help="E4 launch-overhead mode. With --draft: eager, draft-compile, draft-reduce-overhead, target-compile. "
                        "Model alone: eager, static, compile, compile-dynamic. Default: plain HF generate.")
    p.add_argument("--mode", choices=("smoke", "full"), default="smoke", help="A per-category sample (smoke) or every usable prompt (full).")
    p.add_argument("--subset", type=int, default=None, help="Keep only the first N selected prompts (fixed order).")
    p.add_argument("--output", type=Path, help="JSON results path (default: a timestamped file in results/baseline).")
    p.add_argument("--max-new-tokens", default=MAX_NEW_TOKENS, type=int, help="New tokens generated per prompt.")
    p.add_argument("--warmup-runs", default=WARMUP_RUNS, type=int, help="Warm-up generations.")
    p.add_argument("--measured-runs", default=MEASURED_RUNS, type=int, help="Measured generations per prompt.")
    p.add_argument("--seed", default=RANDOM_SEED, type=int, help="Random seed (decoding is greedy; fixed for reproducibility).")
    p.add_argument("--profile", choices=("none", "torch", "nsys"), default="none",
                   help="Profile a few prompts in a separate pass before the measured runs. 'torch' writes a Chrome trace "
                        "to results/profiles/; 'nsys' opens a cudaProfilerApi capture range "
                        "(run under `nsys profile --capture-range=cudaProfilerApi`).")
    p.add_argument("--profile-prompts", default=3, type=int, help="Prompts in the profiling pass.")
    p.add_argument("--wandb", action="store_true", help="Log results to Weights & Biases.")
    p.add_argument("--wandb-project", default=None, help="W&B project (default: hpml-specdec for full runs, hpml-specdec-dev for smoke).")
    p.add_argument("--wandb-group", default="baselines", help="W&B group, a descriptive study name (e.g. gamma-sweep).")
    p.add_argument("--wandb-tags", default="", help="Comma-separated W&B tags.")
    args = p.parse_args(argv)
    args.dtype = DTYPES[args.dtype]
    return args


class Benchmark:
    """Models, tokenizer and settings for timing one generate() call per prompt."""

    def __init__(self, args, device):
        self.args, self.device = args, device
        self.speculative = args.draft is not None
        print(f"Loading {args.model} ({precision_label(args.model, args.dtype)})...", flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(args.model)
        self.model = load_model(args.model, device, args.dtype)
        self.draft_model = None
        if self.speculative:
            print(f"Loading draft {args.draft} in {args.dtype} (gamma={args.gamma})...", flush=True)
            self.draft_model = load_model(args.draft, device, args.dtype)
            configure_draft(self.draft_model, args.gamma)
        self.generate_kwargs = apply_draft_optimization(args.draft_optimization, self.model, self.draft_model)

        # Bytes read per decode step, for achieved bandwidth (model-alone runs only; a
        # speculative step reads both models in an uneven mix). Not for GPTQ: packed INT4
        # weights are not counted by numel() * element_size().
        self.weight_bytes = None if is_gptq_checkpoint(args.model) else sm.weight_bytes_per_step(self.model)
        self.kv_per_token = sm.kv_bytes_per_token(self.model)
        self.streamer = sm.TokenTimingStreamer()

    def measure(self, prompt, nvtx=False):
        """Generate for one prompt (chat template, greedy) and return its metrics."""
        inputs = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt", date_string=CHAT_TEMPLATE_DATE,
        ).to(self.device)

        self.streamer.reset()
        recorder = sm.SpecDecRecorder(self.model, nvtx=nvtx) if self.speculative else contextlib.nullcontext()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        with torch.inference_mode(), recorder:
            output = self.model.generate(
                **inputs,
                assistant_model=self.draft_model,
                max_new_tokens=self.args.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
                streamer=self.streamer,
                **self.generate_kwargs,
            )
        torch.cuda.synchronize()
        end = time.perf_counter()

        prompt_tokens = inputs["input_ids"].shape[1]
        generated_tokens = output.shape[1] - prompt_tokens
        ttft, tpot = sm.ttft_tpot(start, end, self.streamer, generated_tokens)
        token_list = output[0, prompt_tokens:].tolist()
        elapsed = end - start
        metrics = {
            "prompt_tokens": prompt_tokens,
            "generated_tokens": generated_tokens,
            "latency_s": elapsed,
            "ttft_s": ttft,
            "tpot_s": tpot,
            "tokens_per_sec": generated_tokens / elapsed if elapsed else 0,
            "peak_memory_gib": torch.cuda.max_memory_allocated() / (1024 ** 3),
            "output": self.tokenizer.decode(token_list, skip_special_tokens=True),
            "token_list": token_list,
        }
        if self.speculative:
            metrics.update(recorder.summarize(generated_tokens))
        elif self.weight_bytes is not None:
            metrics["achieved_bw_gbps"] = sm.achieved_bandwidth_gbps(
                self.weight_bytes, self.kv_per_token, prompt_tokens, generated_tokens, tpot
            )
        return metrics


def profile_pass(bench, prompts, kind, output_path):
    """Profile a few prompts apart from the measured runs, so profiler overhead never
    touches the reported numbers."""
    profile_dir = Path("results/profiles")
    profile_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nProfiling {len(prompts)} prompts ({kind})...", flush=True)
    if kind == "torch":
        trace_path = profile_dir / f"{output_path.stem}_torch_trace.json"
        activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        with torch.profiler.profile(activities=activities) as prof:
            for item in prompts:
                with torch.profiler.record_function(f"prompt/{item['question_id']}"):
                    bench.measure(item["prompt"])
        prof.export_chrome_trace(str(trace_path))
        print(prof.key_averages().table(sort_by="device_time_total", row_limit=20))
        print(f"Torch profiler trace: {trace_path}")
    else:
        torch.cuda.profiler.start()
        for item in prompts:
            with torch.cuda.nvtx.range(f"prompt/{item['question_id']}"):
                bench.measure(item["prompt"], nvtx=True)
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()


def main(argv=None):
    args = parse_args(argv)
    transformers.set_seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check the GPU allocation.")
    device = torch.device("cuda")

    output_path = args.output or tracking.default_output(args, datetime.now().strftime("%Y%m%d_%H%M%S"))
    commit = report.git_commit()
    run = tracking.start_run(args, commit)
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    prompts = load_prompts(args.mode, args.subset)
    if not prompts:
        raise RuntimeError("No eligible prompts found.")
    bench = Benchmark(args, device)

    print("\nRunning warm-up...", flush=True)
    for _ in range(args.warmup_runs):
        bench.measure(prompts[0]["prompt"])
    if args.profile != "none":
        profile_pass(bench, prompts[: args.profile_prompts], args.profile, output_path)

    print(f"\nRunning {len(prompts) * args.measured_runs} measured generations "
          f"({len(prompts)} prompts x {args.measured_runs} trials)...", flush=True)
    results = []
    for item in tqdm(prompts, desc="Benchmarking prompts", unit="prompt"):
        for trial in range(1, args.measured_runs + 1):
            results.append({"question_id": item["question_id"], "category": item["category"], "trial": trial,
                            **bench.measure(item["prompt"])})

    summary = report.build_summary(args, results, bench.weight_bytes, bench.kv_per_token)
    category_summary = sm.aggregate_by_category(results)
    env = report.environment(bench.model, commit)
    report.write_json(output_path, {"summary": summary, "category_summary": category_summary, "runs": results, "environment": env})
    tracking.finish_run(run, summary, category_summary, env)
    report.print_summary(args, summary, output_path)


if __name__ == "__main__":
    main()
