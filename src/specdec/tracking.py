"""Run names (result files and W&B) and Weights & Biases logging for baseline.py."""

import os
import re
from pathlib import Path

from specdec.config import DEFAULT_MODEL_ID, WANDB_ENTITY, WANDB_PROJECT, WANDB_PROJECT_DEV
from specdec.models import precision_label


def model_size(model_id):
    """Short label for a model ID, e.g. meta-llama/Llama-3.2-1B-Instruct -> 1B."""
    name = model_id.rstrip("/").split("/")[-1]
    match = re.search(r"(\d+(?:\.\d+)?)b\b", name, re.IGNORECASE)
    return f"{match.group(1)}B" if match else name


def run_type(model_id, speculative):
    """W&B job_type: speculative, target-alone (the 8B target) or draft-alone (a smaller model)."""
    if speculative:
        return "speculative"
    return "target-alone" if model_size(model_id) == model_size(DEFAULT_MODEL_ID) else "draft-alone"


def _optimization_suffix(args):
    opt = args.draft_optimization
    return f"-{opt}" if opt not in (None, "eager") else ""


def run_name(args):
    """Result-file stem, e.g. Llama-3.2-1B-Instruct-to-Llama-3.1-8B-Instruct-g3-draft-compile."""
    model_name = args.model.split("/")[-1]
    name = f"{args.draft.split('/')[-1]}-to-{model_name}-g{args.gamma}" if args.draft else model_name
    name += _optimization_suffix(args)
    if args.profile != "none":
        name += f"-prof-{args.profile}"
    return name


def wandb_name(args):
    """Short W&B run name, e.g. 1B-to-8B-bf16-g3-draft-compile; the config carries the details."""
    quant = precision_label(args.model, args.dtype)
    if args.draft:
        name = f"{model_size(args.draft)}-to-{model_size(args.model)}-{quant}-g{args.gamma}"
    else:
        name = f"{model_size(args.model)}-{quant}"
    name += _optimization_suffix(args)
    if args.subset is not None:
        name += f"-sub{args.subset}"
    return name


def run_config(args, git_commit):
    """Settings of a run, as logged to W&B."""
    speculative = args.draft is not None
    job_type = run_type(args.model, speculative)
    config = {
        "run_type": job_type,
        "model": args.model,
        "draft": args.draft,
        "gamma": args.gamma if speculative else None,
        "target_quant": precision_label(args.model, args.dtype),
        "draft_quant": precision_label(args.draft, args.dtype) if speculative else None,
        "temperature": 0.0,  # 0 = greedy decoding
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "mode": args.mode,
        "subset": args.subset,
        "max_new_tokens": args.max_new_tokens,
        "warmup_runs": args.warmup_runs,
        "measured_runs": args.measured_runs,
        "seed": args.seed,
        "profile": args.profile,
        "precision": str(args.dtype),
        "batch_size": 1,
        "decoding": "greedy",
        "git_commit": git_commit,
    }
    if args.draft_optimization is not None:
        config["draft_optimization"] = args.draft_optimization
    return config


def start_run(args, git_commit):
    """Open a W&B run, or return None without --wandb."""
    if not args.wandb:
        return None
    import wandb

    tags = [t.strip() for t in args.wandb_tags.split(",") if t.strip()]
    if args.profile != "none" and "profiled" not in tags:
        tags.append("profiled")
    config = run_config(args, git_commit)
    return wandb.init(
        entity=WANDB_ENTITY,
        project=args.wandb_project or (WANDB_PROJECT if args.mode == "full" else WANDB_PROJECT_DEV),
        group=args.wandb_group,
        job_type=config["run_type"],
        name=wandb_name(args),
        tags=tags,
        config=config,
    )


def finish_run(run, summary, category_summary, environment):
    """Log the summary metrics, the per-category table and the environment, then close the run."""
    if run is None:
        return
    import wandb

    run.config.update({"environment": environment}, allow_val_change=True)
    run.log({k: v for k, v in summary.items() if isinstance(v, (int, float))})
    columns = ["category"] + sorted({k for stats in category_summary.values() for k in stats})
    table = wandb.Table(columns=columns)
    for category, stats in category_summary.items():
        table.add_data(category, *[stats.get(c) for c in columns[1:]])
    run.log({"category_summary": table})
    run.finish()


def default_output(args, timestamp):
    return Path("results/baseline") / f"speedbench_{run_name(args)}_{args.mode}_{timestamp}.json"
