# Speculative decoding on one A6000

Speculative decoding with Hugging Face assisted generation (`generate(assistant_model=...)`), or our equivalent loop (`specdec_engine.py`, `ENGINE=custom`). All runs: FP16 by default (`DTYPE=bf16` for BF16), batch size 1, greedy decoding, chat template.

## Glossary
Experiments:

| | Experiment |
|---|---|
| E0 | Baselines (runs R0–R2) |
| E1 | Acceptance sweep: γ, draft size, SPEED-Bench category |
| E2 | Quantization: W4A16 target |
| E3 | Batch size × context length crossover |
| E4 | Launch-overhead reduction |
| E5 | Draft distillation toward the W4A16 target |
| E6 | Best settings combined |

Runs:

| | Configuration |
|---|---|
| R0 | FP16 8B target alone |
| R1 | FP16 1B and 3B drafts alone |
| R2 | Speculative: FP16 1B draft → FP16 8B target |
| R3 | W4A16 8B target alone |
| R4 | Speculative: FP16 1B draft → W4A16 8B target |
| R5 | Speculative: distilled 1B draft → W4A16 8B target |

Terms:

| | Meaning |
|---|---|
| Draft / target | Small model that proposes tokens / large model that verifies them and whose output is kept |
| γ | Draft tokens proposed per round (`GAMMA`) |
| α | Acceptance rate: accepted ÷ proposed draft tokens |
| τ | Mean accepted length: generated tokens ÷ rounds |
| c | Cost ratio: draft step time ÷ target step time |
| TTFT | Time to first token |
| TPOT | Time per output token after the first burst |
| M, L | Tokens in one target forward pass; context length |
| FP16 | 16-bit floating point (IEEE half precision) |
| W4A16 | 4-bit weights, 16-bit activations |
| p95 | 95th percentile |

| File | Purpose |
|---|---|
| `baseline.py` | SPEED-Bench runs: model alone (R0, R1) or draft → target (R2); the model may be a GPTQ checkpoint directory (loaded with gptqmodel's Marlin kernel) |
| `specdec_metrics.py` | Timing, acceptance, bandwidth and aggregation helpers |
| `specdec_engine.py` | Own speculative decoding loop: drop-in for HF `generate()` (same tokens), dynamic or static KV cache, optional `torch.compile` / CUDA graphs, built-in per-round timing |
| `test_specdec_engine.py` | Tests: engine vs HF `generate()` (tokens, streamer, acceptance), caches, compilation, profiling, `bench_compile.py` (CPU or GPU, no downloads) |
| `bench_compile.py` | Compilation benchmark: HF vs eager vs `torch.compile` modes on SPEED-Bench prompts |
| `run_compile_bench.sh` | Slurm job: environment setup, model download, `bench_compile.py` |
| `verify_cost.py` | Verify-cost curve: target forward time on M = 1..16 tokens at context L |
| `compare_outputs.py` | Lossless check: R2 tokens vs. R0 tokens |
| `eval_gsm8k.py` | GSM8K accuracy of a target model (lm-eval-harness `gsm8k_cot_llama`) |
| `run_baseline.sh` | Slurm job: environment setup, model download, `baseline.py` |
| `run_gamma_sweep.sh` | Submits one `run_baseline.sh` job per (draft, γ) for the E1 sweep |
| `setup_env.sh` | Builds the environment from `requirements.txt` and downloads models (skips what exists) |
| `prepare_speedbench.sh` | Slurm job: builds SPEED-Bench with the full prompts (`speed_bench_prepare.py`) |

## Setup
Local (Python 3.11):
```
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
or `conda env create -f environment.yml`.

### Insomnia: one-time, per person
1. On Hugging Face, request access to [Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct), [Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) and [Llama-3.2-1B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct). Each is approved separately; jobs fail with a 403 until it is.
2. Join the `specdec-columbia` W&B team. All runs log to `specdec-columbia/hpml-specdec`.
3. On the login node:
```
cd /insomnia001/depts/edu/COMSE6998_006_2026_3/$USER
git clone -b anthony <repo-url> && cd COMS-E6998-SpecDec-final-project
module load anaconda   # provides hf and wandb
hf auth login
wandb login
```
Keep the token in the default location (`~/.cache/huggingface/token`). A job only sees the environment of the shell `sbatch` ran in, so a custom `HF_HOME` set in `~/.bashrc` is missed by jobs submitted from a shell that predates it.

### Insomnia: environment and models
The first job builds the environment (`.conda-env/`, ~8 GB) and downloads the models (`.hf_cache/`, ~24 GB). The shared filesystem is nearly full, so reuse a teammate's copy instead of building your own. Read access is enough:
```
SHARED_DIR=/insomnia001/depts/edu/COMSE6998_006_2026_3/aw3813/COMS-E6998-SpecDec-final-project \
  sbatch -A edu -p short run_baseline.sh meta-llama/Llama-3.2-1B-Instruct smoke
```
The job fails at setup with an explanation if that copy is missing a model or is out of date with `requirements.txt`; its owner fixes it by submitting one job. Your results and logs stay in your own clone. You still need your own Hugging Face token and model access.

This one environment (`requirements.txt`) runs every experiment, GPTQ included; don't install packages into it by hand. It includes `gptqmodel` for the GPTQ experiments (their quantize and load code is on the `gptq-native` branch); the first GPTQ load compiles the Marlin kernel with `nvcc` (`module load cuda`, done by `setup_env.sh`) into `.torch_extensions/`. Exception: E3's vLLM sweep (separate branch) builds its own environment.

### Insomnia: SPEED-Bench data (once per shared copy)
The Hub copy of SPEED-Bench replaces licensed prompts with a placeholder (494 of the 880 `qualitative` prompts). `prepare_speedbench.sh` runs NVIDIA's `speed_bench_prepare.py` (vendored from ai-dynamo/aiperf), which fetches them from their sources. First accept the terms of [cais/hle](https://huggingface.co/datasets/cais/hle) on Hugging Face, then:
```
sbatch -A edu -p short prepare_speedbench.sh
```
Output: `data/speed_bench/{qualitative,throughput_1k}.jsonl` (v1.1, not committed: each source's license applies). Every script that reads SPEED-Bench uses it and stops if it is missing or still has placeholders. Results from before this change used the placeholder prompts.

## Baseline runs (E0)
```
# R0: 8B target alone
sbatch -A edu -p short run_baseline.sh meta-llama/Llama-3.1-8B-Instruct full
# R1: drafts alone
sbatch -A edu -p short run_baseline.sh meta-llama/Llama-3.2-1B-Instruct full
sbatch -A edu -p short run_baseline.sh meta-llama/Llama-3.2-3B-Instruct full
# R2: 1B -> 8B speculative
DRAFT=meta-llama/Llama-3.2-1B-Instruct GAMMA=4 sbatch -A edu -p short run_baseline.sh meta-llama/Llama-3.1-8B-Instruct full
```
Arguments: `run_baseline.sh [MODEL] [smoke|full]`. `smoke`: 5 prompts per category, 16 new tokens, 1 run. `full`: all 880 prompts, 256 new tokens, 5 runs per prompt (8B alone: est. ~9 h).

| Variable | Meaning |
|---|---|
| `DRAFT` | Draft model; enables speculative decoding |
| `GAMMA` | Draft tokens per round (default 4) |
| `DTYPE` | `fp16` (default) or `bf16`; for a GPTQ model, the activation precision |
| `ENGINE` | `hf` (default) or `custom` (`specdec_engine.py`) |
| `CACHE` | `dynamic` (default) or `static`; `ENGINE=custom` only |
| `MAX_CACHE_LEN` | Static cache size in tokens (default: longest prompt + max new tokens) |
| `COMPILE` | `torch.compile` mode for decode steps: `default`, `reduce-overhead`, `max-autotune`, `max-autotune-no-cudagraphs`; `ENGINE=custom CACHE=static` only |
| `SUBSET` | First N prompts only |
| `RUNS` | Measured runs per prompt (default 5 in `full`, 1 in `smoke`) |
| `PROFILE` | `none` (default), `torch` or `nsys` |
| `WANDB` | `1` (default) logs to W&B, `0` disables |
| `WANDB_GROUP` | W&B group (default `baselines`; e.g. `gamma-sweep`) |
| `WANDB_PROJECT` | W&B project (default `hpml-specdec` for `full`, `hpml-specdec-dev` for `smoke`) |
| `WANDB_TAGS` | Comma-separated W&B tags |
| `SHARED_DIR` | A teammate's clone whose environment and models to reuse |
| `WORK`, `ENV_DIR`, `HF_HUB_CACHE`, `PYTHON` | Locations of the environment, model cache, or an existing interpreter |

### Outputs
- `logs/baseline_<job>.out|.err`: Slurm logs.
- `results/baseline/<run>_<mode>_<job>.json`:
  - `summary`: overall metrics and run config
  - `category_summary`: the same metrics per SPEED-Bench category
  - `runs`: one row per generation, with metrics, output text and `token_list`
  - `environment`: GPU, clocks, library versions, git commit

### Metrics
Per generation; mean, median and p95 overall and per category:
- End-to-end latency, TTFT (time to the first token burst), TPOT = (end-to-end − TTFT) ÷ (N − first burst size); the first burst is 1 token without a draft, up to γ + 1 with one
- Throughput (tokens/s), peak memory
- Achieved bandwidth (model-alone runs): (weight bytes + KV bytes at mean context) ÷ TPOT, and its fraction of 768 GB/s
- Speculative runs: acceptance rate α (accepted ÷ proposed draft tokens), mean accepted length τ (generated tokens ÷ rounds), and per-round draft, verify and overhead time; round 1 (both prefills) is reported separately

## Custom engine
On branch `custom-specdec` (`git fetch origin && git checkout custom-specdec`).

Tests, on a GPU node or locally (locally, `pip install torch==2.11.0 transformers==5.13.0 numpy==2.2.6 tqdm` is enough):
```
python -m unittest -v test_specdec_engine
```
Runs:
```
DRAFT=meta-llama/Llama-3.2-1B-Instruct ENGINE=custom sbatch -A edu -p short run_baseline.sh meta-llama/Llama-3.1-8B-Instruct smoke
DRAFT=meta-llama/Llama-3.2-1B-Instruct ENGINE=custom CACHE=static COMPILE=reduce-overhead sbatch -A edu -p short run_baseline.sh meta-llama/Llama-3.1-8B-Instruct smoke
python compare_outputs.py results/baseline/<hf run>.json results/baseline/<custom run>.json
# GPTQ target (a quantize_gptq.py directory from the gptq-native branch), BF16, gamma 3, static cache, CUDA graphs
RUNS=1 DTYPE=bf16 DRAFT=meta-llama/Llama-3.2-1B-Instruct GAMMA=3 ENGINE=custom CACHE=static COMPILE=reduce-overhead sbatch -A edu -p short run_baseline.sh <path>/models/Llama-3.1-8B-Instruct-GPTQ-4bit-<job> full
```
- A GPTQ model prints `GPTQ kernel: MarlinLinear` and fails on any other kernel; `summary.target_precision` is `gptq-w4a16`, and achieved bandwidth is not reported.
- Same outputs, metrics and profiling options as `ENGINE=hf`; run names get `-custom`, `-custom-static`, `-custom-static-c<mode>`.
- Without `DRAFT`: plain greedy decoding with the same caches (R0/R1).
- `COMPILE`: decode steps run through `torch.compile` (one static graph per input length: draft 1 and 2 tokens, target 1 to γ + 1); prefill stays eager. All graphs are built before warm-up; the time is `compile_s` in `summary`.
- NVTX and `torch.profiler` ranges per round: `draft`, `verify`, `accept`. With a CUDA-graph mode (`reduce-overhead`, `max-autotune`), nsys shows each graph as one launch unless run with `--cuda-graph-trace=node`.

### Compilation benchmark
```
DRAFT=meta-llama/Llama-3.2-1B-Instruct SMOKE=1 sbatch -A edu -p short run_compile_bench.sh meta-llama/Llama-3.1-8B-Instruct
DRAFT=meta-llama/Llama-3.2-1B-Instruct TARGET_ALONE=1 sbatch -A edu -p short run_compile_bench.sh meta-llama/Llama-3.1-8B-Instruct
```
Configs (`CONFIGS`, comma-separated; default the first five): `hf`, `eager-dynamic` (token reference), `eager-static`, `compile-default`, `compile-reduce-overhead` (CUDA graphs), `compile-max-autotune`, `compile-max-autotune-no-cudagraphs` (autotuning can take tens of minutes per shape on the 8B).

| Variable | Meaning |
|---|---|
| `DRAFT`, `GAMMA` | Draft model (unset: target alone only) and draft tokens per round (default 4) |
| `DTYPE` | `fp16` (default) or `bf16`; the model may be a GPTQ checkpoint directory |
| `PER_CATEGORY` | Prompts per SPEED-Bench category (default 2: 22 prompts) |
| `MAX_NEW_TOKENS`, `RUNS` | New tokens (default 256) and measured runs per prompt (default 3) |
| `CONFIGS` | Configs to run |
| `TARGET_ALONE` | `1`: also run every config without the draft |
| `FULLGRAPH` | `1`: compile with `fullgraph=True` (graph breaks become errors) |
| `SMOKE` | `1`: 3 prompts, 32 new tokens, 1 run, `eager-dynamic`, `eager-static`, `compile-default`, `compile-reduce-overhead` |
| `WANDB` | `1` logs the summary table to W&B group `compile-bench` (default `0`) |

Outputs:
- `logs/compile_<job>.out`: summary table.
- `results/compile/compile_<run>_<job>.json` (rewritten after each config), per config and mode (`speculative` true/false): `compile_s`, `warmup_s`, `graphs`, `graph_breaks`, `graphs_compiled_in_warmup` and `recompiles_in_measured_runs` (both 0 when all graphs were built up front), `summary` (the baseline metrics), `vs_reference` (exact-match rate and first mismatch vs `eager-dynamic`), `speedup_vs_hf`, `speedup_vs_eager-dynamic`, per-generation `rows`; a failed config has `status: failed` and `error`.
- Inductor's compile cache: `.inductor_cache/`, reused by later jobs, so only the first job's `compile_s` is a cold compile.
- Tokens vs `eager-dynamic`: `hf` matches exactly; static and compiled configs may differ late at FP16 near-ties (different attention and kernel reduction order); an early `median_first_mismatch` (under 32 tokens) means a bug. Static configs attend over `max_cache_len` (in `settings`) every step.

## Other measurements
Run on a GPU node:
```
python verify_cost.py --model meta-llama/Llama-3.1-8B-Instruct --context 1024 4096 8192
python compare_outputs.py results/baseline/<R0>.json results/baseline/<R2>.json
python eval_gsm8k.py --model meta-llama/Llama-3.1-8B-Instruct
```
- `verify_cost.py` → `results/verify_cost/*.json`: per (L, M) median, p25 and p75 forward time, cost ratio vs. M = 1, achieved bandwidth, roofline memory time.
- `compare_outputs.py`: fraction of exact matches, first-mismatch position per prompt, per-category match rate.
- `eval_gsm8k.py` → `results/gsm8k/*.json`: 8-shot CoT, chat template, greedy. Exact match for `strict-match` ("The final answer is N") and `flexible-extract` (last number), with stderr; per-problem response, extracted answer and correctness.

## Profiling
`PROFILE=torch` or `PROFILE=nsys` profiles the first 3 prompts in a separate pass before the measured runs.
- `torch`: Chrome trace in `results/profiles/`
- `nsys`: `results/profiles/*.nsys-rep`, with NVTX ranges `prompt/<id>`, `draft`, `verify` (and `accept` with `ENGINE=custom`)
```
PROFILE=nsys DRAFT=meta-llama/Llama-3.2-1B-Instruct sbatch -A edu -p short run_baseline.sh meta-llama/Llama-3.1-8B-Instruct smoke
```
