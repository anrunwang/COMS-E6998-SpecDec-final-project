"""Quantize the target to GPTQ W4A16 with gptqmodel's own API.

Calibration: SPEED-Bench throughput_1k (full prompts from prepare_speedbench.sh),
which the benchmark never uses (it runs the qualitative split). Prompts whose
source item also appears in qualitative are dropped; the rest are formatted with
the chat template like real inputs.

    python -m specdec.quantize_gptq --output models/Llama-3.1-8B-Instruct-GPTQ-4bit
"""

import argparse
import json
import random
import subprocess
from importlib.metadata import version
from pathlib import Path

import torch
from gptqmodel import GPTQModel, QuantizeConfig
from transformers import AutoTokenizer

from specdec.config import CHAT_TEMPLATE_DATE, DEFAULT_MODEL_ID, DTYPE, SPEEDBENCH_REVISION
from specdec.data import load_speedbench

CALIBRATION_CONFIG = "throughput_1k"


def parse_args():
    parser = argparse.ArgumentParser(description="Quantize a causal LM to GPTQ W4A16.")
    parser.add_argument("--model", default=DEFAULT_MODEL_ID)
    parser.add_argument("--output", type=Path, required=True, help="New directory for the checkpoint.")
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--samples", type=int, default=256, help="Calibration prompts.")
    parser.add_argument("--max-tokens", type=int, default=2048, help="Truncate each calibration prompt.")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def calibration_set(tokenizer, samples, max_tokens, seed):
    """Tokenized throughput_1k prompts that share no source item with the eval split."""
    def key(row):
        return row["source"], row["src_id"]

    eval_items = {key(row) for row in load_speedbench("qualitative")}
    pool = [row for row in load_speedbench(CALIBRATION_CONFIG) if key(row) not in eval_items]
    print(f"Calibration pool: {len(pool)} prompts after removing eval overlap", flush=True)

    calibration = []
    for row in random.Random(seed).sample(pool, samples):
        ids = tokenizer.apply_chat_template(
            row["messages"][:1],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            date_string=CHAT_TEMPLATE_DATE,
        )["input_ids"][:max_tokens]
        calibration.append({"input_ids": ids, "attention_mask": [1] * len(ids)})
    return calibration, len(pool)


def main():
    args = parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Output directory already exists; choose a new path: {output}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    calibration, pool_size = calibration_set(tokenizer, args.samples, args.max_tokens, args.seed)

    config = QuantizeConfig(bits=args.bits, group_size=args.group_size, desc_act=False, sym=True)
    model = GPTQModel.load(args.model, config, dtype=DTYPE)
    model.quantize(calibration)
    model.save(str(output))
    tokenizer.save_pretrained(output)

    manifest = {
        "source_model": args.model,
        "quant_method": "gptq",
        "bits": args.bits,
        "group_size": args.group_size,
        "desc_act": False,
        "sym": True,
        "dtype": str(DTYPE),
        "calibration": {
            "dataset": f"nvidia/SPEED-Bench {CALIBRATION_CONFIG} {SPEEDBENCH_REVISION}, full prompts",
            "excluded": "rows sharing (source, src_id) with the qualitative eval split",
            "pool_size": pool_size,
            "samples": args.samples,
            "max_tokens": args.max_tokens,
            "seed": args.seed,
            "chat_template": True,
        },
        "versions": {p: version(p) for p in ("torch", "transformers", "gptqmodel")},
        "gpu": torch.cuda.get_device_name(0),
        "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
    }
    (output / "gptq_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Saved GPTQ checkpoint to {output}", flush=True)


if __name__ == "__main__":
    main()
