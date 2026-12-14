# Speculative decoding on one A6000

Speculative decoding with Hugging Face assisted generation (`generate(assistant_model=...)`). All runs: BF16, batch size 1, greedy decoding, chat template.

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
| R0 | BF16 8B target alone |
| R1 | BF16 1B and 3B drafts alone |
| R2 | Speculative: BF16 1B draft → BF16 8B target |
| R3 | W4A16 8B target alone |
| R4 | Speculative: BF16 1B draft → W4A16 8B target |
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
| BF16 | 16-bit brain floating point |
| W4A16 | 4-bit weights, 16-bit activations |
| p95 | 95th percentile |

| File | Purpose |
|---|---|
| `baseline.py` | SPEED-Bench runs: model alone (R0, R1) or draft → target (R2) |
| `specdec_metrics.py` | Timing, acceptance, bandwidth and aggregation helpers |
| `verify_cost.py` | Verify-cost curve: target forward time on M = 1..16 tokens at context L |
| `compare_outputs.py` | Lossless check: R2 tokens vs. R0 tokens |
| `eval_gsm8k.py` | GSM8K accuracy of a target model (lm-eval-harness `gsm8k_cot_llama`); `--draft` for speculative |
| `quantize_gptq.py` | GPTQ W4A16 checkpoint of the target (gptqmodel) |
| `run_quantize.sh`, `run_gsm8k.sh` | Slurm jobs for `quantize_gptq.py` and `eval_gsm8k.py` |
| `run_baseline.sh` | Slurm job: environment setup, model download, `baseline.py` |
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

This one environment (`requirements.txt`) runs every experiment, GPTQ included; don't install packages into it by hand. The first GPTQ load compiles the Marlin kernel with `nvcc` (`module load cuda`, done by `setup_env.sh`) into `.torch_extensions/`. Exception: E3's vLLM sweep builds its own environment in `run_batch_sweep.sh`.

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

## GPTQ W4A16 target
```
# Quantize the 8B (4-bit, group size 128, FP16; calibrated on 256 SPEED-Bench throughput_1k prompts)
sbatch -A edu -p short run_quantize.sh
# Benchmark it alone and as the target of the 1B draft
sbatch -A edu -p short run_baseline.sh models/Llama-3.1-8B-Instruct-GPTQ-4bit-<job> full
DRAFT=meta-llama/Llama-3.2-1B-Instruct GAMMA=3 sbatch -A edu -p short run_baseline.sh models/Llama-3.1-8B-Instruct-GPTQ-4bit-<job> full
# GSM8K, alone and with the draft
sbatch -A edu -p short run_gsm8k.sh models/Llama-3.1-8B-Instruct-GPTQ-4bit-<job>
DRAFT=meta-llama/Llama-3.2-1B-Instruct GAMMA=3 sbatch -A edu -p short run_gsm8k.sh models/Llama-3.1-8B-Instruct-GPTQ-4bit-<job>
```
- `quantize_gptq.py` → `models/<model>-GPTQ-4bit-<job>/`, with `gptq_manifest.json` (settings, calibration set, versions).
- A directory with `gptq_manifest.json` loads through gptqmodel's Marlin kernel; the job fails if another kernel is picked. Results record `target_precision` and `target_linear_kernel`; achieved bandwidth is omitted.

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
- `nsys`: `results/profiles/*.nsys-rep`, with NVTX ranges `prompt/<id>`, `draft`, `verify`
```
PROFILE=nsys DRAFT=meta-llama/Llama-3.2-1B-Instruct sbatch -A edu -p short run_baseline.sh meta-llama/Llama-3.1-8B-Instruct smoke
```
