"""Verify-cost curve (outline plot 1): target forward time on M new tokens at context L.

One target pass on M tokens is exactly the verify step of a speculative round with
M = gamma + 1. For each M, the KV cache is rolled back to length L between repeats,
so every timed pass sees the same context. Times use CUDA events around the
forward pass only.

    python -m specdec.verify_cost --model meta-llama/Llama-3.1-8B-Instruct --context 1024
"""

import argparse
import json
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import AutoTokenizer, DynamicCache

from specdec import metrics as sm
from specdec.config import A6000_PEAK_BW_GBPS, DEFAULT_MODEL_ID, DTYPE, WANDB_ENTITY, WANDB_PROJECT
from specdec.data import load_speedbench
from specdec.models import load_model
from specdec.report import gpu_clocks


def parse_args():
    parser = argparse.ArgumentParser(description="Measure target forward time vs tokens per pass (verify-cost curve).")
    parser.add_argument("--model", default=DEFAULT_MODEL_ID)
    parser.add_argument("--context", type=int, nargs="+", default=[1024], help="Context lengths L (e.g. 1024 4096 8192).")
    parser.add_argument("--max-m", type=int, default=16, help="Largest M (tokens per pass); M runs 1..max-m.")
    parser.add_argument("--warmup", type=int, default=10, help="Warm-up passes per M.")
    parser.add_argument("--repeats", type=int, default=100, help="Timed passes per M.")
    parser.add_argument("--output", type=Path, help="JSON output path (default: results/verify_cost/...).")
    parser.add_argument("--wandb", action="store_true", help="Log the curve to Weights & Biases.")
    return parser.parse_args()


def build_context_ids(tokenizer, length, extra):
    """Fixed token sequence of `length + extra` tokens from SPEED-Bench prompts.

    Prompts are concatenated in dataset order (BOS first) until long enough, so the
    context is real text and identical across runs. The `extra` tokens after the
    context are the M tokens fed to each pass.
    """
    ids = [tokenizer.bos_token_id]
    for row in load_speedbench("qualitative"):
        ids += tokenizer(row["messages"][0]["content"], add_special_tokens=False)["input_ids"]
        if len(ids) >= length + extra:
            break
    if len(ids) < length + extra:
        raise ValueError(f"SPEED-Bench has only {len(ids)} tokens; need {length + extra}.")
    return torch.tensor([ids[: length + extra]])


@torch.inference_mode()
def measure_context(model, ids, context_len, max_m, warmup, repeats):
    ids = ids.to(model.device)
    cache = DynamicCache(config=model.config)
    model(input_ids=ids[:, :context_len], past_key_values=cache, logits_to_keep=1)
    torch.cuda.synchronize()

    rows = []
    for m in range(1, max_m + 1):
        new_ids = ids[:, context_len : context_len + m]
        times = []
        for i in range(warmup + repeats):
            start = sm._event()
            # Logits for all M positions, as in a verify pass (logits_to_keep = gamma + 1).
            # Positions follow from the cache length, which crop() resets to L.
            model(input_ids=new_ids, past_key_values=cache, logits_to_keep=m)
            end = sm._event()
            cache.crop(context_len)
            if i >= warmup:
                times.append((start, end))
        torch.cuda.synchronize()
        ms = np.array([s.elapsed_time(e) for s, e in times])
        rows.append({
            "context_len": context_len,
            "m": m,
            "median_ms": float(np.median(ms)),
            "p25_ms": float(np.percentile(ms, 25)),
            "p75_ms": float(np.percentile(ms, 75)),
            "mean_ms": float(ms.mean()),
        })
        print(f"L={context_len} M={m:2d}: median {rows[-1]['median_ms']:.3f} ms", flush=True)

    base = rows[0]["median_ms"]
    for row in rows:
        row["cost_ratio"] = row["median_ms"] / base
    return rows


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check the GPU allocation.")
    device = torch.device("cuda")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = load_model(args.model, device)
    weight_bytes = sm.weight_bytes_per_step(model)
    kv_per_token = sm.kv_bytes_per_token(model)

    ids = build_context_ids(tokenizer, max(args.context), args.max_m)

    rows = []
    for context_len in args.context:
        for row in measure_context(model, ids, context_len, args.max_m, args.warmup, args.repeats):
            bytes_read = weight_bytes + kv_per_token * context_len
            row["achieved_bw_gbps"] = bytes_read / (row["median_ms"] / 1e3) / 1e9
            # Roofline: memory term (bytes / peak BW). For M <= 16 it dominates the compute term.
            row["roofline_memory_ms"] = bytes_read / (A6000_PEAK_BW_GBPS * 1e9) * 1e3
            rows.append(row)

    git_commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    output = {
        "model": args.model,
        "precision": str(DTYPE),
        "kernel": "cuBLAS BF16",
        "warmup": args.warmup,
        "repeats": args.repeats,
        "weight_bytes_per_step": weight_bytes,
        "kv_bytes_per_token": kv_per_token,
        "points": rows,
        "environment": {
            "gpu_name": torch.cuda.get_device_name(0),
            **gpu_clocks(),
            "pytorch_ver": torch.__version__,
            "transformers_ver": transformers.__version__,
            "cuda_ver": torch.version.cuda,
            "git_commit": git_commit,
        },
    }

    model_name = args.model.split("/")[-1]
    output_path = args.output or Path("results/verify_cost") / f"verify_cost_{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2))
    print(f"\nSaved: {output_path.resolve()}")

    if args.wandb:
        import wandb

        run = wandb.init(
            entity=WANDB_ENTITY,
            project=WANDB_PROJECT,
            group="verify-cost",
            name=f"verify-cost-{model_name}",
            config={k: v for k, v in output.items() if k != "points"},
        )
        table = wandb.Table(columns=list(rows[0].keys()), data=[list(r.values()) for r in rows])
        run.log({"verify_cost": table})
        run.finish()


if __name__ == "__main__":
    main()
