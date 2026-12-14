# Runbook

Every command runs on an Insomnia login node from the repo root, on branch `gptq-native` (it includes `anthony`). Jobs use `-A edu -p short`; replace `<job>` with a Slurm job ID. Earlier results used 1 measured run per prompt, so these commands pass `RUNS=1`.

## 1. One-time setup (each person)

**Get Hugging Face access** (in the browser, wait for approval)
[Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct), [Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct), [Llama-3.2-1B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct), [cais/hle](https://huggingface.co/datasets/cais/hle)

**Clone**
```bash
cd /insomnia001/depts/edu/COMSE6998_006_2026_3/$USER && git clone https://github.com/anrunwang/COMS-E6998-SpecDec-final-project.git && cd COMS-E6998-SpecDec-final-project && git switch gptq-native
```

**Log in**
```bash
module load anaconda && hf auth login && wandb login
```

**Use the shared environment, models and data** (skip this if you are the one building them)
```bash
export SHARED_DIR=/insomnia001/depts/edu/COMSE6998_006_2026_3/aw3813/COMS-E6998-SpecDec-final-project
```

## 2. Shared setup (once, by the owner of the shared copy)

**Build the environment and SPEED-Bench** (no GPU)
```bash
sbatch -A edu -p short prepare_speedbench.sh
```

**Smoke test**
```bash
sbatch -A edu -p short run_baseline.sh meta-llama/Llama-3.2-1B-Instruct smoke
```

**Download the models and test speculative decoding**
```bash
DRAFT=meta-llama/Llama-3.2-3B-Instruct GAMMA=3 sbatch -A edu -p short run_baseline.sh meta-llama/Llama-3.1-8B-Instruct smoke
```

## 3. Baselines (E0)

**8B alone**
```bash
RUNS=1 sbatch -A edu -p short run_baseline.sh meta-llama/Llama-3.1-8B-Instruct full
```

**1B alone**
```bash
RUNS=1 sbatch -A edu -p short run_baseline.sh meta-llama/Llama-3.2-1B-Instruct full
```

**3B alone**
```bash
RUNS=1 sbatch -A edu -p short run_baseline.sh meta-llama/Llama-3.2-3B-Instruct full
```

**1B → 8B, gamma 3**
```bash
RUNS=1 DRAFT=meta-llama/Llama-3.2-1B-Instruct GAMMA=3 sbatch -A edu -p short run_baseline.sh meta-llama/Llama-3.1-8B-Instruct full
```

## 4. Gamma sweep (E1)

**Preview the jobs**
```bash
DRY_RUN=1 GAMMAS_1B="1 2 3 4 5 6 7 8" ./run_gamma_sweep.sh -A edu -p short
```

**Submit 1B and 3B drafts, gamma 1–8** (16 jobs; don't pull or switch branch until they finish)
```bash
GAMMAS_1B="1 2 3 4 5 6 7 8" ./run_gamma_sweep.sh -A edu -p short
```

## 5. Other measurements

**GSM8K, 8B**
```bash
sbatch -A edu -p short run_gsm8k.sh meta-llama/Llama-3.1-8B-Instruct
```

**GSM8K, 1B → 8B**
```bash
DRAFT=meta-llama/Llama-3.2-1B-Instruct GAMMA=3 sbatch -A edu -p short run_gsm8k.sh meta-llama/Llama-3.1-8B-Instruct
```

**Nsight profile, 1B → 8B**
```bash
PROFILE=nsys DRAFT=meta-llama/Llama-3.2-1B-Instruct sbatch -A edu -p short run_baseline.sh meta-llama/Llama-3.1-8B-Instruct smoke
```

**GPU shell** (for the verify-cost curve)
```bash
srun --pty -A edu -p short -t 0-01:00 --gres=gpu:A6000:1 --mem=32G bash
```

**Verify-cost curve** (inside the GPU shell)
```bash
source setup_env.sh && $PYTHON verify_cost.py --model meta-llama/Llama-3.1-8B-Instruct --context 1024 4096 8192
```

**Lossless check, 8B vs. 1B → 8B** (no GPU; login node is fine)
```bash
source setup_env.sh && $PYTHON compare_outputs.py results/baseline/<8B-alone>.json results/baseline/<1B-to-8B>.json
```

## 6. GPTQ quantization

**Quantize the 8B** (~45 min)
```bash
sbatch -A edu -p short run_quantize.sh
```

**Smoke test the checkpoint** (log should print `GPTQ kernel: MarlinLinear`)
```bash
SUBSET=10 WANDB=0 sbatch -A edu -p short run_baseline.sh models/Llama-3.1-8B-Instruct-GPTQ-4bit-<job> smoke
```

**GPTQ 8B alone**
```bash
RUNS=1 sbatch -A edu -p short run_baseline.sh models/Llama-3.1-8B-Instruct-GPTQ-4bit-<job> full
```

**1B → GPTQ 8B, gamma 3**
```bash
RUNS=1 DRAFT=meta-llama/Llama-3.2-1B-Instruct GAMMA=3 sbatch -A edu -p short run_baseline.sh models/Llama-3.1-8B-Instruct-GPTQ-4bit-<job> full
```

**GSM8K, GPTQ 8B**
```bash
sbatch -A edu -p short run_gsm8k.sh models/Llama-3.1-8B-Instruct-GPTQ-4bit-<job>
```

**GSM8K, 1B → GPTQ 8B**
```bash
DRAFT=meta-llama/Llama-3.2-1B-Instruct GAMMA=3 sbatch -A edu -p short run_gsm8k.sh models/Llama-3.1-8B-Instruct-GPTQ-4bit-<job>
```

The FP16 references are "8B alone", "1B → 8B, gamma 3" and "GSM8K, 8B" above.

## 7. Teammate experiments (their branches)

These branches use their own environments, and their scripts load SPEED-Bench from the Hub, so they still get the placeholder prompts. Before rerunning, merge `anthony` (`git merge origin/anthony`) and switch their prompt loading to `baseline.load_speedbench` (E4: `e4_*.py`; E3: `batch_sweep.py`).

**E4: 1B alone, compile mode** (`peter-e4-launch-overhead`; `E4_OPT`: `eager`, `static`, `compile`, `compile-dynamic`)
```bash
RUNS=1 E4_OPT=compile sbatch -A edu -p short run_e4.sh meta-llama/Llama-3.2-1B-Instruct full
```

**E4: 1B → 8B, compiled draft** (`E4_OPT`: `eager`, `draft-compile`)
```bash
RUNS=1 E4_OPT=draft-compile DRAFT=meta-llama/Llama-3.2-1B-Instruct GAMMA=3 sbatch -A edu -p short run_e4_speculative.sh meta-llama/Llama-3.1-8B-Instruct full
```

**E4: variants** (`draft-reduce-overhead` or `target-compile`)
```bash
sbatch -A edu -p short run_e4_variants.sh draft-reduce-overhead full
```

**E4: GSM8K** (`draft-compile` or `eager`)
```bash
sbatch -A edu -p short run_e4_gsm8k.sh draft-compile
```

**E3: batch sweep** (`raj-e3-batch-sweep`, vLLM; batch 1, 2, 4, 8, 16 or 32)
```bash
sbatch -A edu -p short run_batch_sweep.sh full 4
```

## 8. Monitoring

**My jobs**
```bash
squeue -u $USER
```

**Follow a log**
```bash
tail -f logs/baseline_<job>.out
```

**Cancel a job**
```bash
scancel <job>
```
