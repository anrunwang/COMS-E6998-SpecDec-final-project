"""GSM8K accuracy of BF16 8B target with an optional compiled BF16 draft.

Runs lm-eval-harness's `gsm8k_cot_llama` task: Meta's Llama 3.1 GSM8K setup, 8-shot
chain of thought with the examples as chat turns, greedy decoding. Reports
exact match for `strict-match` (number after "The final answer is", the task's
primary metric) and `flexible-extract` (last number in the response).

The model is loaded with baseline.load_model and passed to lm-eval as an object,
so the W4A16 target can be evaluated the same way once load_model handles it.

    python eval_gsm8k.py --model meta-llama/Llama-3.1-8B-Instruct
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

import specdec_metrics as sm
from e4_speculative_compile import CHAT_TEMPLATE_DATE, DEFAULT_MODEL_ID, DTYPE, load_model, configure_draft

TASK = "gsm8k_cot_llama"
FILTERS = ("strict-match", "flexible-extract")


class AssistedHFLM(HFLM):
    """Preserve lm-eval prompting/scoring but enable HF assisted generation."""

    def __init__(self, *args, assistant_model=None, **kwargs):
        self.assistant_model = assistant_model
        super().__init__(*args, **kwargs)

    def _model_generate(self, context, max_length, stop, **generation_kwargs):
        if self.assistant_model is not None:
            if context.shape[0] != 1:
                raise ValueError("Speculative decoding requires batch size 1")
            generation_kwargs["assistant_model"] = self.assistant_model
            # E4 target stays eager; only the draft backbone was compiled.
            generation_kwargs["cache_implementation"] = "dynamic"
            generation_kwargs["disable_compile"] = True
        return super()._model_generate(context, max_length, stop, **generation_kwargs)


def parse_args():
    parser = argparse.ArgumentParser(description=f"GSM8K accuracy via lm-eval-harness ({TASK}).")
    parser.add_argument("--model", default=DEFAULT_MODEL_ID)
    parser.add_argument("--draft", default="meta-llama/Llama-3.2-1B-Instruct")
    parser.add_argument("--gamma", type=int, default=3)
    parser.add_argument("--draft-optimization", choices=("eager", "draft-compile"), default="draft-compile")
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N test problems.")
    parser.add_argument(
        "--max-gen-toks",
        type=int,
        default=1024,
        help="Generation cap per problem (lm-eval's default is 256, which can cut off a chain of thought).",
    )
    parser.add_argument("--batch-size", type=int, default=1, help="Left-padded batch size (quality only; no timing).")
    parser.add_argument("--output", type=Path, help="JSON output path (default: results/gsm8k/...).")
    parser.add_argument("--wandb", action="store_true", help="Log accuracy to Weights & Biases.")
    return parser.parse_args()


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check the GPU allocation.")
    device = torch.device("cuda")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = load_model(args.model, device)
    if args.draft and args.batch_size != 1:
        raise ValueError("Speculative decoding requires --batch-size 1")
    assistant = None
    if args.draft:
        assistant = load_model(args.draft, device)
        configure_draft(assistant, args.gamma)
        if args.draft_optimization == "draft-compile":
            print("Compiling draft backbone with dynamic=True...", flush=True)
            assistant.model.forward = torch.compile(
                assistant.model.forward,
                dynamic=True,
                fullgraph=False,
            )
    lm = AssistedHFLM(
        assistant_model=assistant,
        pretrained=model,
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
        "draft": args.draft,
        "gamma": args.gamma if args.draft else None,
        "draft_optimization": args.draft_optimization if args.draft else None,
        "precision": str(DTYPE),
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

    model_name = args.model.split("/")[-1] + f"-g{args.gamma}-{args.draft_optimization}"
    output_path = args.output or Path("results/gsm8k") / f"gsm8k_{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output = sm.json_safe({"summary": summary, "lm_eval_results": results["results"], "records": records})
    output_path.write_text(json.dumps(output, indent=2, default=handle_non_serializable))
    print(f"Saved: {output_path.resolve()}")

    if args.wandb:
        import wandb

        run = wandb.init(entity="specdec-columbia", project="hpml-specdec", group="gsm8k", name=f"gsm8k-{model_name}", config=summary)
        run.log({"gsm8k_accuracy_strict": accuracy["strict-match"], "gsm8k_accuracy_flexible": accuracy["flexible-extract"]})
        run.finish()


if __name__ == "__main__":
    main()
