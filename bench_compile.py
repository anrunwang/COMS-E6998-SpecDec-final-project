"""Compilation benchmark for the custom engine: eager vs torch.compile / CUDA graphs.

Runs each configuration on the same SPEED-Bench prompts (spread over all categories) and
reports latency, throughput, TTFT/TPOT, alpha/tau, per-round draft/verify/overhead time,
compile time, graph count, graph breaks, recompiles during the measured runs (should be 0),
and token agreement with the eager-dynamic reference.

    python bench_compile.py --model meta-llama/Llama-3.1-8B-Instruct --draft meta-llama/Llama-3.2-1B-Instruct --smoke
    python bench_compile.py --model meta-llama/Llama-3.1-8B-Instruct --draft meta-llama/Llama-3.2-1B-Instruct --target-alone
    python bench_compile.py --model models/<gptq-dir> --draft meta-llama/Llama-3.2-1B-Instruct --gamma 3 --dtype bf16

--model may be a GPTQ checkpoint directory (loaded with gptqmodel's Marlin kernel).

Configurations (--configs, comma-separated):
  hf                                  HF generate() (assisted generation with a draft)
  eager-dynamic                       custom engine, DynamicCache (the token reference)
  eager-static                        custom engine, StaticCache
  compile-default                     + torch.compile (inductor, no CUDA graphs)
  compile-reduce-overhead             + torch.compile with CUDA graphs
  compile-max-autotune                opt-in: autotuned kernels + CUDA graphs (slow to compile)
  compile-max-autotune-no-cudagraphs  opt-in: autotuned kernels only (slow to compile)

The JSON is rewritten after every configuration, so a job that times out keeps the
finished ones. A configuration that fails is recorded with its error.
"""

import argparse
import contextlib
import functools
import json
import os
import subprocess
import time
import traceback
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import transformers
from torch._dynamo.utils import counters
from transformers import AutoTokenizer

import specdec_metrics as sm
from baseline import (
    DEFAULT_MODEL_ID,
    DTYPES,
    configure_draft,
    gpu_clocks,
    load_model,
    linear_kernel,
    load_prompts,
    model_size,
    precision_label,
    tokenize_prompt,
)
from compare_outputs import first_mismatch
from specdec_engine import SpecDecoder

CONFIGS = {
    "hf": {"engine": "hf"},
    "eager-dynamic": {"engine": "custom", "cache": "dynamic"},
    "eager-static": {"engine": "custom", "cache": "static"},
    "compile-default": {"engine": "custom", "cache": "static", "compile_mode": "default"},
    "compile-reduce-overhead": {"engine": "custom", "cache": "static", "compile_mode": "reduce-overhead"},
    "compile-max-autotune": {"engine": "custom", "cache": "static", "compile_mode": "max-autotune"},
    "compile-max-autotune-no-cudagraphs": {
        "engine": "custom", "cache": "static", "compile_mode": "max-autotune-no-cudagraphs",
    },
}
REFERENCE = "eager-dynamic"
DEFAULT_CONFIGS = ["hf", "eager-dynamic", "eager-static", "compile-default", "compile-reduce-overhead"]
SMOKE_CONFIGS = ["eager-dynamic", "eager-static", "compile-default", "compile-reduce-overhead"]


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark eager vs compiled decoding with the custom engine.")
    parser.add_argument("--model", default=DEFAULT_MODEL_ID, help="Target model.")
    parser.add_argument("--draft", default=None, help="Draft model; omit to benchmark the target alone only.")
    parser.add_argument("--gamma", type=int, default=4, help="Draft tokens per round.")
    parser.add_argument("--dtype", choices=tuple(DTYPES), default="fp16", help="Precision of the models (default fp16).")
    parser.add_argument("--per-category", type=int, default=2, help="Prompts per SPEED-Bench category (11 categories).")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--runs", type=int, default=3, help="Measured runs per prompt.")
    parser.add_argument("--configs", default=",".join(DEFAULT_CONFIGS), help=f"Comma-separated, from: {', '.join(CONFIGS)}.")
    parser.add_argument("--fullgraph", action="store_true", help="Compile with fullgraph=True (graph breaks become errors).")
    parser.add_argument("--target-alone", action="store_true", help="Also run every configuration without the draft.")
    parser.add_argument("--smoke", action="store_true", help="Quick check: 3 prompts, 32 new tokens, 1 run, eager vs compiled.")
    parser.add_argument("--output", type=Path, help="JSON output path (default: results/compile/...).")
    parser.add_argument("--wandb", action="store_true", help="Log the summary table to Weights & Biases.")
    args = parser.parse_args()
    if args.smoke:
        args.per_category, args.max_new_tokens, args.runs = 1, 32, 1
        if args.configs == ",".join(DEFAULT_CONFIGS):
            args.configs = ",".join(SMOKE_CONFIGS)
    args.configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    unknown = [c for c in args.configs if c not in CONFIGS]
    if unknown:
        parser.error(f"unknown configs {unknown}; choose from {list(CONFIGS)}")
    if REFERENCE not in args.configs:
        args.configs.insert(0, REFERENCE)  # needed for the token comparison
    return args


def select_prompts(per_category, limit=None):
    """First `per_category` prompts of every category, in dataset order."""
    taken = Counter()
    chosen = []
    for item in load_prompts("smoke"):
        if taken[item["category"]] < per_category:
            taken[item["category"]] += 1
            chosen.append(item)
    return chosen[:limit] if limit else chosen


# --------------------------------------------------------------------------- #
# One configuration
# --------------------------------------------------------------------------- #
def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _graph_stats():
    return counters["stats"]["unique_graphs"], sum(counters["graph_break"].values())


def build(config, target, draft, gamma, max_cache_len, compile_backend="inductor", fullgraph=False):
    """(generate, make_recorder, decoder or None) for one configuration."""
    spec = CONFIGS[config]
    if spec["engine"] == "hf":
        if draft is not None:
            configure_draft(draft, gamma)
        return functools.partial(target.generate, assistant_model=draft), functools.partial(sm.SpecDecRecorder, target), None
    decoder = SpecDecoder(
        target, draft, gamma=gamma, cache=spec["cache"], max_cache_len=max_cache_len,
        compile_mode=spec.get("compile_mode"), compile_backend=compile_backend, fullgraph=fullgraph,
    )
    return decoder.generate, decoder.recorder, decoder


def measure(generate, make_recorder, inputs, max_new_tokens, speculative, pad_token_id):
    """One timed generation: the same metrics as baseline.py (without output text)."""
    streamer = sm.TokenTimingStreamer()
    recorder = make_recorder() if speculative else None
    _sync()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with torch.inference_mode(), (recorder if recorder is not None else contextlib.nullcontext()):
        output = generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=pad_token_id, streamer=streamer,
        )
    _sync()
    end = time.perf_counter()
    prompt_tokens = inputs["input_ids"].shape[1]
    generated = output.shape[1] - prompt_tokens
    ttft, tpot = sm.ttft_tpot(start, end, streamer, generated)
    row = {
        "prompt_tokens": prompt_tokens,
        "generated_tokens": generated,
        "latency_s": end - start,
        "ttft_s": ttft,
        "tpot_s": tpot,
        "tokens_per_sec": generated / (end - start),
        "peak_memory_gib": torch.cuda.max_memory_allocated() / 1024**3 if torch.cuda.is_available() else 0.0,
        "token_list": output[0, prompt_tokens:].tolist(),
    }
    if recorder is not None:
        row.update(recorder.summarize(generated))
    return row


def run_config(config, target, draft, gamma, prompts, max_new_tokens, runs, max_cache_len,
               pad_token_id=0, compile_backend="inductor", fullgraph=False):
    """Benchmark one configuration. prompts: dicts with question_id, category, inputs.

    Returns compile/warm-up timings, graph counts and per-generation rows.
    """
    torch.compiler.reset()
    counters.clear()
    speculative = draft is not None
    generate, make_recorder, decoder = build(config, target, draft, gamma, max_cache_len, compile_backend, fullgraph)

    compile_s = decoder.precompile() if decoder is not None else 0.0
    graphs_precompile, _ = _graph_stats()

    start = time.perf_counter()
    for item in prompts:  # untimed warm-up over every prompt
        measure(generate, make_recorder, item["inputs"], max_new_tokens, speculative, pad_token_id)
    warmup_s = time.perf_counter() - start
    graphs_warmup, _ = _graph_stats()

    rows = []
    for item in prompts:
        for trial in range(1, runs + 1):
            row = measure(generate, make_recorder, item["inputs"], max_new_tokens, speculative, pad_token_id)
            rows.append({"question_id": item["question_id"], "category": item["category"], "trial": trial, **row})
    graphs_end, graph_breaks = _graph_stats()

    return {
        "config": config,
        "speculative": speculative,
        "status": "ok",
        **CONFIGS[config],
        "compile_s": compile_s,
        "warmup_s": warmup_s,
        "graphs": graphs_end,
        "graph_breaks": graph_breaks,
        "graphs_compiled_in_warmup": graphs_warmup - graphs_precompile,
        "recompiles_in_measured_runs": graphs_end - graphs_warmup,
        "summary": sm.aggregate(rows),
        "rows": rows,
    }


def token_agreement(rows, reference_rows):
    """Exact-match rate and first-mismatch positions against the reference's trial-1 tokens."""
    ref = {r["question_id"]: r["token_list"] for r in reference_rows if r["trial"] == 1}
    positions = [first_mismatch(ref[r["question_id"]], r["token_list"]) for r in rows if r["question_id"] in ref]
    mismatches = [p for p in positions if p is not None]
    return {
        "match_rate": (len(positions) - len(mismatches)) / len(positions) if positions else None,
        "mismatches": len(mismatches),
        "median_first_mismatch": float(np.median(mismatches)) if mismatches else None,
    }


def add_comparisons(results):
    """Token agreement with eager-dynamic and latency speedups vs hf / eager-dynamic."""
    by_key = {(r["config"], r["speculative"]): r for r in results if r["status"] == "ok"}
    for r in results:
        if r["status"] != "ok":
            continue
        ref = by_key.get((REFERENCE, r["speculative"]))
        if ref is not None:
            r["vs_reference"] = token_agreement(r["rows"], ref["rows"])
        latency = r["summary"]["mean_latency_s"]
        for base in ("hf", REFERENCE):
            other = by_key.get((base, r["speculative"]))
            if other is not None and latency:
                r[f"speedup_vs_{base}"] = other["summary"]["mean_latency_s"] / latency
    return results


def print_table(results):
    header = f"{'config':<36}{'mode':<7}{'status':<7}{'lat ms':>9}{'tok/s':>8}{'TPOT ms':>9}{'tau':>6}" \
             f"{'ovh ms':>8}{'comp s':>8}{'graphs':>7}{'breaks':>7}{'recomp':>7}{'match':>7}{'x eager':>8}"
    print("\n" + header + "\n" + "-" * len(header))
    for r in results:
        mode = "spec" if r["speculative"] else "alone"
        if r["status"] != "ok":
            print(f"{r['config']:<36}{mode:<7}{'FAIL':<7}{r['error'].splitlines()[-1][:80]}")
            continue
        s = r["summary"]

        def f(v, spec):
            width = int(spec.split(".")[0])
            return format(v, spec) if v is not None else "-".rjust(width)

        print(
            f"{r['config']:<36}{mode:<7}{'ok':<7}{f(s['mean_latency_s'] * 1e3, '9.1f')}{f(s['mean_tokens_per_sec'], '8.1f')}"
            f"{f(s['median_tpot_s'] and s['median_tpot_s'] * 1e3, '9.2f')}{f(s.get('tau'), '6.2f')}"
            f"{f(s.get('mean_overhead_ms_per_round'), '8.2f')}{r['compile_s']:8.1f}{r['graphs']:7d}{r['graph_breaks']:7d}"
            f"{r['recompiles_in_measured_runs']:7d}{f(r.get('vs_reference', {}).get('match_rate'), '7.2f')}"
            f"{f(r.get('speedup_vs_' + REFERENCE), '8.2f')}"
        )


def run_all(configs, target, drafts, gamma, prompts, max_new_tokens, runs, max_cache_len,
            pad_token_id=0, compile_backend="inductor", fullgraph=False, on_result=None):
    """Every config for every draft (None = target alone). A failing config is recorded
    with its traceback and the rest still run; on_result(results) is called after each."""
    results = []
    for draft in drafts:
        for config in configs:
            label = f"{config} ({'spec' if draft is not None else 'alone'})"
            print(f"\n=== {label} ===", flush=True)
            try:
                result = run_config(
                    config, target, draft, gamma, prompts, max_new_tokens, runs, max_cache_len,
                    pad_token_id=pad_token_id, compile_backend=compile_backend, fullgraph=fullgraph,
                )
                print(f"compile {result['compile_s']:.1f} s, warm-up {result['warmup_s']:.1f} s, "
                      f"mean latency {result['summary']['mean_latency_s'] * 1e3:.1f} ms", flush=True)
            except Exception:
                err = traceback.format_exc()
                print(f"FAILED: {label}\n{err}", flush=True)
                result = {"config": config, "speculative": draft is not None, "status": "failed", "error": err}
            results.append(result)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            add_comparisons(results)
            if on_result is not None:
                on_result(results)
    return results


# --------------------------------------------------------------------------- #
def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check the GPU allocation.")
    device = torch.device("cuda")
    transformers.set_seed(42)

    name = f"{model_size(args.draft)}-to-{model_size(args.model)}-g{args.gamma}" if args.draft else model_size(args.model)
    name += f"-{precision_label(args.model, DTYPES[args.dtype])}" + ("-smoke" if args.smoke else "")
    job = os.environ.get("SLURM_JOB_ID") or datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = args.output or Path("results/compile") / f"compile_{name}_{job}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    prompts = select_prompts(args.per_category, limit=3 if args.smoke else None)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    dtype = DTYPES[args.dtype]
    print(f"Loading {args.model} ({precision_label(args.model, dtype)}, {dtype})...", flush=True)
    target = load_model(args.model, device, dtype)
    draft = None
    if args.draft:
        print(f"Loading draft {args.draft} ({precision_label(args.draft, dtype)})...", flush=True)
        draft = load_model(args.draft, device, dtype)
    for item in prompts:
        item["inputs"] = tokenize_prompt(tokenizer, item["prompt"], device)
    max_cache_len = max(item["inputs"]["input_ids"].shape[1] for item in prompts) + args.max_new_tokens

    settings = {
        "model": args.model, "draft": args.draft, "gamma": args.gamma, "precision": str(dtype),
        "target_precision": precision_label(args.model, dtype), "target_linear_kernel": linear_kernel(target),
        "prompts": len(prompts), "per_category": args.per_category, "max_new_tokens": args.max_new_tokens,
        "runs": args.runs, "configs": args.configs, "fullgraph": args.fullgraph, "max_cache_len": max_cache_len,
        "smoke": args.smoke,
    }
    environment = {
        "gpu_name": torch.cuda.get_device_name(0), **gpu_clocks(), "pytorch_ver": torch.__version__,
        "transformers_ver": transformers.__version__, "cuda_ver": torch.version.cuda,
        "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }

    drafts = []
    if draft is not None:
        drafts.append(draft)
    if draft is None or args.target_alone:
        drafts.append(None)

    def save(results):
        output_path.write_text(json.dumps(
            sm.json_safe({"settings": settings, "environment": environment, "results": results}), indent=2,
        ))

    results = run_all(
        args.configs, target, drafts, args.gamma, prompts, args.max_new_tokens, args.runs, max_cache_len,
        pad_token_id=tokenizer.eos_token_id, fullgraph=args.fullgraph, on_result=save,
    )

    print_table(results)
    print(f"\nSaved: {output_path.resolve()}")

    if args.wandb:
        import wandb

        run = wandb.init(
            entity="specdec-columbia", project="hpml-specdec" if not args.smoke else "hpml-specdec-dev",
            group="compile-bench", job_type="compile-bench", name=f"compile-bench-{name}",
            config={**settings, "environment": environment},
        )
        columns = ["config", "speculative", "status", "compile_s", "graphs", "graph_breaks", "recompiles",
                   "match_rate", "speedup_vs_eager", "speedup_vs_hf", "mean_latency_s", "mean_tokens_per_sec",
                   "median_tpot_s", "tau", "mean_overhead_ms_per_round"]
        table = wandb.Table(columns=columns)
        for r in results:
            s = r.get("summary", {})
            table.add_data(
                r["config"], r["speculative"], r["status"], r.get("compile_s"), r.get("graphs"), r.get("graph_breaks"),
                r.get("recompiles_in_measured_runs"), r.get("vs_reference", {}).get("match_rate"),
                r.get("speedup_vs_" + REFERENCE), r.get("speedup_vs_hf"), s.get("mean_latency_s"),
                s.get("mean_tokens_per_sec"), s.get("median_tpot_s"), s.get("tau"), s.get("mean_overhead_ms_per_round"),
            )
        run.log({"compile_bench": table})
        run.finish()


if __name__ == "__main__":
    main()
