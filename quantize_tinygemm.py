"""Quantize a causal LM to TorchAO INT4 weight-only with TinyGEMM qparams."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import torch
import transformers
from torchao.quantization import Int4WeightOnlyConfig
from torchao.quantization.quant_api import Int4PackingFormat
from transformers import AutoModelForCausalLM, AutoTokenizer, TorchAoConfig


def parse_args():
    parser = argparse.ArgumentParser(description="Quantize a causal LM with TorchAO TinyGEMM.")
    parser.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct", help="Hugging Face model ID or local path.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for the quantized checkpoint (new or empty).")
    parser.add_argument("--group-size", type=int, default=128, choices=(32, 64, 128, 256))
    return parser.parse_args()


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Request a GPU allocation.")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The allocated GPU does not support BF16.")

    output = args.output_dir.resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Output directory already exists; choose a new path: {output}")

    gpu_name = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu_name}", flush=True)
    print(f"Loading {args.model} in BF16 and quantizing to INT4...", flush=True)

    quantization_config = TorchAoConfig(
        quant_type=Int4WeightOnlyConfig(
            group_size=args.group_size,
            int4_choose_qparams_algorithm="tinygemm",
            int4_packing_format=Int4PackingFormat.TILE_PACKED_TO_4D,
        )
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map={"": 0},
        quantization_config=quantization_config,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output, safe_serialization=False)
    tokenizer.save_pretrained(output)

    manifest = {
        "source_model": args.model,
        "quant_method": "torchao_int4_weight_only",
        "int4_choose_qparams_algorithm": "tinygemm",
        "int4_packing_format": Int4PackingFormat.TILE_PACKED_TO_4D.value,
        "bits": 4,
        "group_size": args.group_size,
        "activation_dtype": "torch.bfloat16",
        "pytorch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "torchao_version": version("torchao"),
        "cuda_version": torch.version.cuda,
        "gpu": gpu_name,
    }
    (output / "tinygemm_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Saved TinyGEMM checkpoint to {output}", flush=True)


if __name__ == "__main__":
    main()
