"""Model loading (BF16/FP16 or a GPTQ checkpoint), draft setup and the E4 launch-overhead modes."""

from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, CompileConfig

from specdec.config import DTYPE, SPECULATIVE_OPTIMIZATIONS, STANDALONE_OPTIMIZATIONS


def is_gptq_checkpoint(model_id):
    """A local checkpoint written by quantize_gptq.py."""
    return model_id is not None and (Path(model_id) / "gptq_manifest.json").is_file()


def dtype_label(dtype):
    return {torch.bfloat16: "bf16", torch.float16: "fp16"}.get(dtype, str(dtype))


def precision_label(model_id, dtype=DTYPE):
    """Short precision tag for names and configs: gptq-w4a16, bf16 or fp16."""
    return "gptq-w4a16" if is_gptq_checkpoint(model_id) else dtype_label(dtype)


def load_model(model_id, device, dtype=DTYPE):
    if is_gptq_checkpoint(model_id):
        # gptqmodel's own loader: transformers' GPTQ path would need optimum. Marlin is
        # requested explicitly; any other kernel makes the timings meaningless, so fail.
        from gptqmodel import BACKEND, GPTQModel

        model = GPTQModel.load(model_id, device=f"cuda:{device.index or 0}", backend=BACKEND.MARLIN, dtype=dtype).model
        kernel = linear_kernel(model)
        print(f"GPTQ kernel: {kernel}", flush=True)
        if "Marlin" not in kernel:
            raise RuntimeError(f"Expected a Marlin kernel, got {kernel}")
        return model.eval()
    return AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device)


def linear_kernel(model):
    """Class of the first attention projection, e.g. Linear or a Marlin GPTQ kernel."""
    return type(model.model.layers[0].self_attn.q_proj).__name__


def configure_draft(draft_model, gamma):
    """Fix gamma for every round. HF reads these from the draft's generation_config;
    its defaults (20 tokens, "heuristic" schedule, confidence threshold 0.4) change
    gamma during a run and stop drafts early."""
    gc = draft_model.generation_config
    gc.num_assistant_tokens = gamma
    gc.num_assistant_tokens_schedule = "constant"
    gc.assistant_confidence_threshold = 0.0


def apply_draft_optimization(name, model, draft_model):
    """Set up an E4 launch-overhead mode and return the extra generate() kwargs.

    None: plain HF generate (no extra kwargs). With a draft: eager, draft-compile,
    draft-reduce-overhead (torch.compile of the draft's backbone) or target-compile (the
    target's backbone, exploratory); all keep HF's dynamic cache with its own compile off.
    Model alone: eager (dynamic cache), static (static cache), compile (static cache with
    HF's torch.compile) or compile-dynamic (the same with dynamic shapes).
    """
    if name is None:
        return {}
    speculative = draft_model is not None
    allowed = SPECULATIVE_OPTIMIZATIONS if speculative else STANDALONE_OPTIMIZATIONS
    if name not in allowed:
        kind = "a draft -> target run" if speculative else "a model-alone run"
        raise ValueError(f"--draft-optimization {name} is not available for {kind}; choose from {allowed}")

    if speculative:
        if name in ("draft-compile", "draft-reduce-overhead"):
            kwargs = {"dynamic": True, "fullgraph": False}
            if name == "draft-reduce-overhead":
                kwargs["mode"] = "reduce-overhead"
            print(f"Compiling the draft backbone ({name})...", flush=True)
            draft_model.model.forward = torch.compile(draft_model.model.forward, **kwargs)
        elif name == "target-compile":
            print("Compiling the target backbone (draft stays eager)...", flush=True)
            model.model.forward = torch.compile(model.model.forward, dynamic=True, fullgraph=False)
        return {"cache_implementation": "dynamic", "disable_compile": True}

    if name == "eager":
        return {"cache_implementation": "dynamic", "disable_compile": True}
    if name == "static":
        return {"cache_implementation": "static", "disable_compile": True}
    kwargs = {"cache_implementation": "static", "disable_compile": False}
    if name == "compile-dynamic":
        kwargs["compile_config"] = CompileConfig(dynamic=True)
    return kwargs
