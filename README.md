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
| `eval_gsm8k.py` | GSM8K accuracy of a target model (lm-eval-harness `gsm8k_cot_llama`) |
| `run_baseline.sh` | Slurm job: environment setup, model download, `baseline.py` |
| `setup_env.sh` | Builds the environment from `requirements.txt` and downloads models (skips what exists) |

## Setup
Local (Python 3.11):
```
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
or `conda env create -f environment.yml`.

Insomnia, once on the login node (request access to the Llama models on Hugging Face first):
```
cd /insomnia001/depts/edu/COMSE6998_006_2026_3/$USER
git clone -b anthony <repo-url> && cd COMS-E6998-SpecDec-final-project
module load anaconda && pip install --user -q huggingface_hub wandb   # if hf/wandb are missing
hf auth login
wandb login
```
`run_baseline.sh` builds the environment (`.conda-env/`) and downloads models (`.hf_cache/`) on first use.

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
| `PROFILE` | `none` (default), `torch` or `nsys` |
| `WANDB` | `1` (default) logs to W&B, `0` disables |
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
