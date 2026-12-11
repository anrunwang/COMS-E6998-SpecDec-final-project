"""Quantize the Llama target to GPTQ W4A16.

    --output is a required argument:
        python quantize_gptq.py --output models/Llama-3.1-8B-Instruct-GPTQ-4bit

    Specifying all arguments:
        python quantize_gptq.py --model meta-llama/Llama-3.1-8B-Instruct --output models/Llama-3.1-8B-Instruct-GPTQ-4bit --dataset c4 --bits 4 --group-size 128 
"""

import argparse
import json
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, GPTQConfig

from baseline import DEFAULT_MODEL_ID, DTYPE


def parse_args():
    parser = argparse.ArgumentParser(description="Quantize a causal LM with GPTQ.")
    parser.add_argument("--model", default=DEFAULT_MODEL_ID, help="HF model ID or local source-model path.")
    parser.add_argument("--output", type=Path, required=True, help="New directory for the GPTQ checkpoint.")                    
    parser.add_argument("--dataset", default="c4", help="GPTQ calibration dataset (default: c4).")                                      # Options are: "wikitext2", "c4", or "c4-new"
    parser.add_argument("--bits", type=int, default=4, choices=(2, 3, 4, 8))
    parser.add_argument("--group-size", type=int, default=128)
    return parser.parse_args()

def main():
    
    QUANT_DTYPE = torch.float16

    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Request a GPU allocation.")
    # if not torch.cuda.is_bf16_supported():
    #     raise RuntimeError("This experiment requires BF16 activations, but the allocated GPU does not support BF16.")

    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Output directory already exists; choose a new path: {output}")

    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    print(f"Loading {args.model} in {QUANT_DTYPE} for GPTQ calibration...", flush=True)
    
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    
    quantization_config = GPTQConfig(                                                                                                   # Documentation: https://huggingface.co/docs/transformers/main/en/main_classes/quantization#transformers.GPTQConfig
        bits=args.bits,
        dataset=args.dataset,
        tokenizer=tokenizer,
        group_size=args.group_size,
        damp_percent=0.1,
        desc_act=False,
        sym=True,
        cache_block_outputs=False,
    )
    
    model = AutoModelForCausalLM.from_pretrained(                                                                                       # Documentation: https://huggingface.co/docs/transformers/main/quantization/gptq
        args.model,
        dtype=QUANT_DTYPE,
        quantization_config=quantization_config,
        device_map={"": 0},
    )

    output.mkdir(parents=True)
    model.save_pretrained(output, safe_serialization=True)
    tokenizer.save_pretrained(output)

    config_path = output / "config.json"
    saved_config = json.loads(config_path.read_text(encoding="utf-8"))
    saved_quantization = saved_config.get("quantization_config")

    if not saved_quantization:
        raise RuntimeError("GPTQ quantization metadata was not found in the saved config.")

    manifest = {
        "source_model": args.model,
        "quant_method": "gptq",
        "bits": args.bits,
        "group_size": args.group_size,
        "calibration_dataset": args.dataset,
        "damp_percent": 0.1,
        "desc_act": False,
        "sym": True,
        "cache_block_outputs": False,
        "activation_dtype": str(QUANT_DTYPE),
        "pytorch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
    }
    (output / "gptq_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Saved GPTQ checkpoint to {output}", flush=True)

    print("\nQuantization completed successfully.", flush=True)
    print(f"Checkpoint: {output}", flush=True)
    print(f"Manifest: {output / 'gptq_manifest.json'}", flush=True)
    print(f"Saved quantization config: {saved_quantization}", flush=True)

if __name__ == "__main__":
    main()
