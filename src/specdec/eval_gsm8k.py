"""GSM8K accuracy of a target model, alone or with a draft (speculative decoding).

Runs lm-eval-harness's `gsm8k_cot_llama` task: Meta's Llama 3.1 GSM8K setup, 8-shot
chain of thought with the examples as chat turns, greedy decoding. Reports
exact match for `strict-match` (number after "The final answer is", the task's
primary metric) and `flexible-extract` (last number in the response).

The model is loaded with models.load_model and passed to lm-eval as an object,
so a GPTQ checkpoint (a quantize_gptq.py directory) is evaluated the same way. With
--draft, generation goes through HF assisted generation (batch size 1); greedy
speculative decoding should match the target alone, so this checks that it does. --draft-optimization draft-compile checks the compiled draft (E4).

    python -m specdec.eval_gsm8k --model meta-llama/Llama-3.1-8B-Instruct
    python -m specdec.eval_gsm8k --model <gptq-dir> --draft meta-llama/Llama-3.2-1B-Instruct --gamma 3
    python -m specdec.eval_gsm8k --draft meta-llama/Llama-3.2-1B-Instruct --gamma 3 --draft-optimization draft-compile
"""

import argparse
import json
import subprocess
from datetime import datetime
from pathlib import Path

import lm_eval
import torch
import transformers
from lm_eval.models.huggingface import HFLM
from lm_eval.utils import handle_non_serializable
from transformers import AutoTokenizer

from specdec import metrics as sm
from specdec.config import (
    CHAT_TEMPLATE_DATE, DEFAULT_DTYPE, DEFAULT_MODEL_ID, DTYPES, SPECULATIVE_OPTIMIZATIONS, WANDB_ENTITY, WANDB_PROJECT,
)
from specdec.models import apply_draft_optimization, configure_draft, load_model, precision_label

TASK = "gsm8k_cot_llama"
FILTERS = ("strict-match", "flexible-extract")


class AssistedHFLM(HFLM):
    """lm-eval's HF model, generating with a draft model (HF assisted generation)."""

    def __init__(self, *args, assistant_model=None, assistant_kwargs=None, **kwargs):
        self.assistant_model = assistant_model
        self.assistant_kwargs = assistant_kwargs or {"disable_compile": True}
        super().__init__(*args, **kwargs)

    def _model_generate(self, context, max_length, stop, **generation_kwargs):
        if self.assistant_model is not None:
            if context.shape[0] != 1:
                raise ValueError("Speculative decoding requires batch size 1")
            generation_kwargs["assistant_model"] = self.assistant_model
            generation_kwargs.update(self.assistant_kwargs)
        return super()._model_generate(context, max_length, stop, **generation_kwargs)


def parse_args():
    parser = argparse.ArgumentParser(description=f"GSM8K accuracy via lm-eval-harness ({TASK}).")
    parser.add_argument("--model", default=DEFAULT_MODEL_ID)
    parser.add_argument("--draft", default=None, help="Draft model for speculative decoding (forces batch size 1).")
    parser.add_argument("--gamma", type=int, default=3, help="Draft tokens per round with --draft.")
    parser.add_argument("--draft-optimization", choices=SPECULATIVE_OPTIMIZATIONS, default=None,
                        help="E4 mode for the draft run (e.g. draft-compile). Default: plain HF assisted generation.")
    parser.add_argument("--dtype", choices=sorted(DTYPES), default=DEFAULT_DTYPE, help="Precision of the models.")
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N test problems.")
    parser.add_argument(
        "--max-gen-toks",
        type=int,
        default=1024,
        help="Generation cap per problem (lm-eval's default is 256, which can cut off a chain of thought).",
    )
    parser.add_argument("--batch-size", type=int, default=16, help="Left-padded batch size (quality only; no timing).")
    parser.add_argument("--output", type=Path, help="JSON output path (default: results/gsm8k/...).")
    parser.add_argument("--wandb", action="store_true", help="Log accuracy to Weights & Biases.")
    args = parser.parse_args()
    if args.draft_optimization and not args.draft:
        parser.error("--draft-optimization needs --draft")
    args.dtype = DTYPES[args.dtype]
    return args


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check the GPU allocation.")
    device = torch.device("cuda")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = load_model(args.model, device, args.dtype)
    assistant = None
    assistant_kwargs = None
    if args.draft:
        assistant = load_model(args.draft, device, args.dtype)
        configure_draft(assistant, args.gamma)
        args.batch_size = 1  # HF assisted generation supports batch size 1 only
        if args.draft_optimization:
            assistant_kwargs = apply_draft_optimization(args.draft_optimization, model, assistant)
    lm = AssistedHFLM(
        pretrained=model,
        assistant_model=assistant,
        assistant_kwargs=assistant_kwargs,
        tokenizer=tokenizer,
        batch_size=args.batch_size,
        # Same fixed date as baseline.py so the Llama 3.2 template does not change daily.
        chat_template_args={"date_string": CHAT_TEMPLATE_DATE},
    )

    results = lm_eval.simple_evaluate(
        model=lm,
        tasks=[TASK],
        limit=args.limit,
        apply_chat_template=True,
        fewshot_as_multiturn=True,
        gen_kwargs={"max_gen_toks": args.max_gen_toks},
        log_samples=True,
    )

    task_results = results["results"][TASK]
    accuracy = {f: task_results.get(f"exact_match,{f}") for f in FILTERS}
    stderr = {f: task_results.get(f"exact_match_stderr,{f}") for f in FILTERS}
    samples = results["samples"][TASK]

    git_commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    summary = {
        "model": args.model,
        "precision": precision_label(args.model, args.dtype),
        "draft": args.draft,
        "gamma": args.gamma if args.draft else None,
        **({"draft_optimization": args.draft_optimization} if args.draft_optimization else {}),
        "task": TASK,
        "num_problems": len({s["doc_id"] for s in samples}),
        "accuracy_strict": accuracy["strict-match"],
        "accuracy_strict_stderr": stderr["strict-match"],
        "accuracy_flexible": accuracy["flexible-extract"],
        "accuracy_flexible_stderr": stderr["flexible-extract"],
        "num_fewshot": 8,
        "prompting": "8-shot CoT, chat template, few-shot as multi-turn",
        "max_gen_toks": args.max_gen_toks,
        "batch_size": args.batch_size,
        "limit": args.limit,
        "pytorch_ver": torch.__version__,
        "transformers_ver": transformers.__version__,
        "lm_eval_ver": lm_eval.__version__,
        "git_commit": git_commit,
    }
    print(json.dumps(summary, indent=2))

    # Per problem and filter: question, gold answer, raw response, extracted answer, correct.
    # The full 8-shot prompt ("arguments") is left out to keep the file small.
    records = [
        {
            "doc_id": s["doc_id"],
            "filter": s["filter"],
            "question": s["doc"]["question"],
            "target": s["target"],
            "response": s["resps"][0][0],
            "extracted": s["filtered_resps"][0],
            "exact_match": s.get("exact_match"),
        }
        for s in samples
    ]

    model_name = args.model.rstrip("/").split("/")[-1]
    if args.draft:
        model_name = f"{args.draft.split('/')[-1]}-to-{model_name}-g{args.gamma}"
        if args.draft_optimization not in (None, "eager"):
            model_name += f"-{args.draft_optimization}"
    output_path = args.output or Path("results/gsm8k") / f"gsm8k_{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output = sm.json_safe({"summary": summary, "lm_eval_results": results["results"], "records": records})
    output_path.write_text(json.dumps(output, indent=2, default=handle_non_serializable))
    print(f"Saved: {output_path.resolve()}")

    if args.wandb:
        import wandb

        run = wandb.init(entity=WANDB_ENTITY, project=WANDB_PROJECT, group="gsm8k", name=f"gsm8k-{model_name}", config=summary)
        run.log({"gsm8k_accuracy_strict": accuracy["strict-match"], "gsm8k_accuracy_flexible": accuracy["flexible-extract"]})
        run.finish()


if __name__ == "__main__":
    main()
