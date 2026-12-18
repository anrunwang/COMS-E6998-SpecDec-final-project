"""Result summary, environment record, JSON output and the printed summary of a baseline run."""

import json
import subprocess

import torch
import transformers

from specdec import metrics as sm
from specdec.config import SPEEDBENCH_REVISION
from specdec.models import linear_kernel, precision_label


def gpu_clocks():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=clocks.sm,clocks.mem,clocks.max.sm,clocks.max.mem", "--format=csv,noheader,nounits", "-i", "0"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip()
        sm_clk, mem_clk, max_sm, max_mem = (int(x) for x in out.split(","))
        return {"sm_clock_mhz": sm_clk, "mem_clock_mhz": mem_clk, "max_sm_clock_mhz": max_sm, "max_mem_clock_mhz": max_mem}
    except Exception:
        return {}


def git_commit():
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def build_summary(args, results, weight_bytes, kv_per_token):
    speculative = args.draft is not None
    summary = {
        "model": args.model,
        "draft": args.draft,
        "gamma": args.gamma if speculative else None,
        "dataset": f"nvidia/SPEED-Bench qualitative {SPEEDBENCH_REVISION}, full prompts",
        "mode": args.mode,
        "subset": args.subset,
        "measured_runs_per_prompt": args.measured_runs,
        "warmup_runs": args.warmup_runs,
        "max_new_tokens": args.max_new_tokens,
        "seed": args.seed,
        "profile": args.profile,
        "target_precision": precision_label(args.model, args.dtype),
        "draft_precision": precision_label(args.draft, args.dtype) if speculative else None,
        "weight_bytes_per_step": weight_bytes,
        "kv_bytes_per_token": kv_per_token,
    }
    if args.draft_optimization is not None:
        summary["draft_optimization"] = args.draft_optimization
    summary.update(sm.aggregate(results))
    return summary


def environment(model, commit):
    return {
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_architecture": torch.cuda.get_device_capability(0),
        "total_gpu_memory_gb": torch.cuda.get_device_properties(0).total_memory / 1024**3,
        **gpu_clocks(),
        "model_precision": str(model.dtype),
        "pytorch_ver": torch.__version__,
        "transformers_ver": transformers.__version__,
        "cuda_ver": torch.version.cuda,
        "target_linear_kernel": linear_kernel(model),
        "git_commit": commit,
    }


def write_json(path, output):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        # NaN (e.g. TPOT when only one burst was produced) becomes null; allow_nan=False
        # raises if any non-standard value slips through.
        json.dump(sm.json_safe(output), file, indent=2, allow_nan=False)


def _fmt(value, spec):
    return format(value, spec) if value is not None else "n/a"


def print_summary(args, summary, output_path):
    print("\n===== SPEED-Bench Baseline Summary =====")
    print(f"Model: {args.model}")
    if args.draft:
        print(f"Draft: {args.draft} (gamma={args.gamma})")
    if args.draft_optimization:
        print(f"Draft optimization: {args.draft_optimization}")
    print(f"Mode: {args.mode}")
    print(f"Prompts: {summary['num_prompts']}")
    print(f"Measured generations: {summary['num_generations']}")
    print(f"Latency median / p95: {_fmt(summary['median_latency_s'], '.3f')} / {_fmt(summary['p95_latency_s'], '.3f')} s")
    print(f"TTFT median / p95: {_fmt(summary['median_ttft_s'], '.4f')} / {_fmt(summary['p95_ttft_s'], '.4f')} s")
    print(f"TPOT median / p95: {_fmt(summary['median_tpot_s'], '.4f')} / {_fmt(summary['p95_tpot_s'], '.4f')} s")
    print(f"Mean throughput: {_fmt(summary['mean_tokens_per_sec'], '.2f')} tokens/sec")
    print(f"Mean peak memory: {_fmt(summary['mean_peak_memory_gib'], '.2f')} GiB")
    if args.draft:
        print(f"Acceptance rate alpha: {_fmt(summary['alpha'], '.3f')}")
        print(f"Mean accepted length tau: {_fmt(summary['tau'], '.2f')}")
        print(
            f"Per round (ms): draft {_fmt(summary['mean_draft_ms_per_round'], '.2f')}, "
            f"verify {_fmt(summary['mean_verify_ms_per_round'], '.2f')}, "
            f"overhead {_fmt(summary['mean_overhead_ms_per_round'], '.2f')}"
        )
    else:
        print(f"Mean achieved bandwidth: {_fmt(summary['mean_achieved_bw_gbps'], '.1f')} GB/s "
              f"({_fmt(summary.get('bw_fraction_of_peak'), '.0%')} of A6000 peak)")
    print(f"\nDetailed results saved to: {output_path.resolve()}")
