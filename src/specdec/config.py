"""Constants shared by the benchmarks: models, SPEED-Bench, run defaults, W&B and hardware."""

import torch

DEFAULT_MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"

# SPEED-Bench revision that prepare_speedbench.sh builds, and the Hub placeholder it replaces.
SPEEDBENCH_REVISION = "v1.1"
SPEEDBENCH_PLACEHOLDER = "FULL BENCHMARK DATA SHOULD BE FETCHED"
NUM_TESTS_PER_CATEGORY = 5  # prompts per category in smoke mode

MAX_NEW_TOKENS = 256
WARMUP_RUNS = 5
MEASURED_RUNS = 5
RANDOM_SEED = 42

# BF16 by default: Llama 3.x ships in BF16 and GPTQ (W4A16) runs use BF16 activations.
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16}
DEFAULT_DTYPE = "bf16"
DTYPE = DTYPES[DEFAULT_DTYPE]

# Llama 3.2 chat templates insert today's date (3.1 hard-codes this one); fix it so
# prompts do not change from day to day.
CHAT_TEMPLATE_DATE = "26 Jul 2024"

# E4 launch-overhead modes (--draft-optimization). STANDALONE ones apply to a model run alone,
# SPECULATIVE ones to a draft -> target run.
STANDALONE_OPTIMIZATIONS = ("eager", "static", "compile", "compile-dynamic")
SPECULATIVE_OPTIMIZATIONS = ("eager", "draft-compile", "draft-reduce-overhead", "target-compile")
DRAFT_OPTIMIZATIONS = tuple(dict.fromkeys(STANDALONE_OPTIMIZATIONS + SPECULATIVE_OPTIMIZATIONS))

WANDB_ENTITY = "specdec-columbia"
WANDB_PROJECT = "hpml-specdec"  # full runs, GSM8K and verify-cost curves
WANDB_PROJECT_DEV = "hpml-specdec-dev"  # smoke runs

A6000_PEAK_BW_GBPS = 768.0
