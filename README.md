# HPML Final Project: Accelerating LLM Inference Through Speculative Decoding

> **Course:** COMS 6998 High Performance Machine Learning, Columbia University
> **Semester:** Fall 2026
> **Instructor:** Dr. Kaoutar El Maghraoui

---

## Team Information

- **Team ID:** 30
- **Members:**
  - Anthony Wang (aw3813, GitHub: @anrunwang): Implemented speculative decoding token generation; contributed to GPTQ quantization; developed W&B logging and visualization; project slides; finalized GitHub repo and documentation
  - Peter Tzelios (pmt2117, GitHub: @petertzelios): Co-developed baseline implementation; contributed to GPTQ quantization; implemented compilation of draft; ran and evaluated baseline experiments; Nsight profiling; project slides; co-authored final report
  - Rajan Subramanian (rs3166, GitHub: @mrajancsr): Implemented vLLM integration and conducted batch-size sweeps
  - Susan Zhang (sz3467, GitHub: @20szha): Co-developed baseline implementation; investigated MagicDec; contributed to GPTQ quantization and integration; project slides; co-authored final report

### Contribution Statements

| Team Member | Contribution | Files or artifacts | Workflow steps |
| --- | --- | --- | --- |
| Anthony Wang | Implemented speculative decoding token generation; contributed to GPTQ quantization; developed W&B logging and visualization; project slides; finalized GitHub repo and documentation | `baseline.py`, `quantize_gptq.py` | 01, 02, 04, 05, 08 |
| Peter Tzelios | Co-developed baseline implementation; contributed to GPTQ quantization; implemented compilation of draft; ran and evaluated baseline experiments; Nsight profiling; project slides; co-authored final report | `baseline.py`, `quantize_gptq.py` | 01, 02, 03, 04, 05, 06, 07 |
| Rajan Subramanian | Implemented vLLM integration and conducted batch-size sweeps | `batch_sweep.py`, `run_batch_sweep.sh`, `analyze_batch_sweep.py` | 02 |
| Susan Zhang | Co-developed baseline implementation; investigated MagicDec; contributed to GPTQ quantization and integration; project slides ; co-authored final report | `baseline.py`, `quantize_gptq.py` | 01, 04, 05, 08 |

Workflow steps: 01 Baseline, 02 Measure, 03 Bottleneck, 04 Hypothesis, 05 Optimize, 06 Re-measure, 07 Validate, 08 Explain.

## Submission Links

| Item | Link |
| --- | --- |
| GitHub repository | https://github.com/anrunwang/COMS-E6998-SpecDec-final-project |
| Experiment-tracking dashboard | https://forge.coreweave.com/wandb/specdec-columbia |
| Final report | [Team30_HPML_Final_Report.pdf](deliverables/Team30_HPML_Final_Report.pdf) |
| Final presentation | [Team30_HPML_Final_Presentation.pptx](deliverables/Team30_HPML_Final_Presentation.pptx) |
| Demo | https://anrunwang.github.io/specdec-demo/ ([`deliverables/demo/index.html`](deliverables/demo/index.html)) |
| Profiling Traces and Quantized Models | https://drive.google.com/drive/folders/1wDsMYG2kv1YhWCQMJlFFSLPBntk4Nr-9?usp=sharing |

The report and presentation in `deliverables/` are the same files uploaded to CourseWorks.

---

## 1. Problem Statement

Autoregressive decoding generates one token per forward pass of the full model, so batch-1 inference of an 8B LLM is latency-bound. We target **inference**: speculative decoding with a small draft model (Llama 3.2 1B or 3B) proposing tokens that the Llama 3.1 8B target verifies in one pass, then quantization and compilation on top of it. Profiling showed the bottleneck is **CPU-side kernel-launch overhead** in the draft phase, which leaves the GPU idle for over half of the run.

---

## 2. Model and Setup

- **Models:** target Llama 3.1 8B Instruct; drafts Llama 3.2 1B Instruct and 3B Instruct
- **Framework:** PyTorch 2.11.0 (CUDA 12.8), Hugging Face transformers 5.13.0 (assisted generation), gptqmodel 7.3.4 (GPTQ, Marlin kernel), lm-eval 0.4.13 (GSM8K), vLLM 0.32.0 (E3 only)
- **Dataset:** [SPEED-Bench](https://huggingface.co/datasets/nvidia/SPEED-Bench) v1.1 qualitative split (880 prompts, 11 categories), with the full prompt text rebuilt from its source datasets (each under its own license); GSM8K test set (1,319 problems) for accuracy
- **Settings:** batch size 1, greedy decoding, BF16, chat template, 256 new tokens, γ = 3 unless swept
- **Changes from upstream:** none to the models. Generation goes through HF `generate(assistant_model=...)` with the draft's speculation length fixed every round; `torch.compile` wraps the draft's backbone for E4.
- **Hardware:** 1x NVIDIA RTX A6000 (48 GB), Columbia Insomnia cluster (Slurm)

---

## 3. Baseline, Bottleneck and Optimizations

- **Baseline:** the 8B target alone runs at 36.8 tokens/s. 1B → 8B speculative decoding at γ = 3 (eager) runs at 45.5 tokens/s.
- **Bottleneck:** CPU kernel-launch overhead, mostly in the draft phase (PyTorch Profiler and Nsight Systems, 8 prompts after 5 warm-ups):
  - Draft generation takes **58.5%** of each verification round ([`round_time_share_e0.png`](results/profiles/round_time_share_e0.png)).
  - The GPU is active for only **45.9%** of the profiled run, and **85.8%** of CPU-side CUDA API time is kernel launch and setup ([`cpu_gpu_breakdown_e0.png`](results/profiles/cpu_gpu_breakdown_e0.png)).
  - The draft's trace is a long run of tiny kernels, each waiting on a CPU launch ([`trace_draft_launch_bound.png`](results/profiles/trace_draft_launch_bound.png)).

| Hypothesis | Optimization | Predicted effect | Measured effect |
| --- | --- | --- | --- |
| Speculative decoding can accelerate large-model generation | E0: 1B → 8B vs 8B alone | Higher throughput, lower TPOT, more memory | 1.40x median latency speedup; 1.23x throughput; 17.4 vs 15.1 GiB |
| More draft tokens increase accepted tokens per verification | E1: sweep γ from 1 to 8 (1B and 3B drafts) | Higher throughput up to a point, then drafting and rejection cost dominate | 1B acceptance falls 81.9% → 44.9% from γ 1 to 8; at γ = 3 the 1B draft beats the 3B (43.8 vs 35.4 tokens/s) |
| Lower weight precision reduces target cost | E2: GPTQ W4A16 8B target, with and without the draft | Lower memory, possibly higher throughput | ~56% less peak memory (7.7 vs 17.4 GiB); 96.1% of BF16 throughput (43.4 vs 45.2 tokens/s) |
| Speculative decoding's benefit depends on concurrency | E3: vLLM batch-size sweep (1–32) | Larger batches raise throughput but also latency and memory | Up to 1.60x throughput at batch 4; 1.39x at batch 32 |
| Compilation reduces launch overhead | E4: `torch.compile` of the draft | Less drafting time, higher throughput | Drafting 36 → 19 ms per round; **45.5 → 60.8 tokens/s (1.34x)** |
| The two combine | E6: compiled draft + GPTQ target | Memory savings and speed | GPTQ memory savings kept, but 39.5 tokens/s (below either alone) |

---

## 4. Results Summary

1B → 8B speculative decoding on full SPEED-Bench (880 prompts), γ = 3, BF16, RTX A6000.

| Metric | 8B alone | Speculative, eager draft | Speculative, compiled draft (optimized) | Change vs 8B alone | Source |
| --- | --- | --- | --- | --- | --- |
| Throughput (mean tokens/s) | 36.83 | 45.47 | 60.76 | 1.65x | [8B](results/baseline/Llama-3.1-8B-Instruct-r1_full_14407961.json), [eager](results/baseline/Llama-3.2-1B-Instruct-to-Llama-3.1-8B-Instruct-g3-e4spec-eager-r1_full_14407983.json), [compiled](results/baseline/Llama-3.2-1B-Instruct-to-Llama-3.1-8B-Instruct-g3-e4spec-draft-compile-r1_full_14407984.json) |
| Latency p50 (s) | 6.83 | 4.85 | 3.59 | 1.90x lower | same files |
| Latency p95 (s) | 7.13 | 6.48 | 5.00 | 1.43x lower | same files |
| TTFT p50 (ms) | 38.8 | 75.8 | 61.6 | 1.59x higher | same files |
| Peak GPU memory (GiB) | 15.05 | 17.38 | 17.39 | +2.3 GiB | same files |
| GSM8K strict-match accuracy | – | 84.46% | 84.38% | –0.08 pt vs eager | [eager](results/gsm8k/E4_1B_g3_eager_14407988.json), [compiled](results/gsm8k/E4_1B_g3_draft-compile_14407989.json) |

GPTQ W4A16 target (E2, E6):

| Configuration | Throughput (tokens/s) | Peak memory (GiB) | GSM8K strict | Source |
| --- | --- | --- | --- | --- |
| GPTQ 8B alone | 34.46 | 5.41 | 83.02% | [run](results/baseline/Llama-3.1-8B-Instruct-GPTQ-4bit-14408045-r1_full_14409659.json), [GSM8K](results/gsm8k/gsm8k_Llama-3.1-8B-Instruct-GPTQ-4bit-14408045_14409661.json) |
| 1B → GPTQ 8B, γ = 3 | 43.41 | 7.73 | 82.03% | [run](results/baseline/Llama-3.2-1B-Instruct-to-Llama-3.1-8B-Instruct-GPTQ-4bit-14408045-g3-r1_full_14409660.json), [GSM8K](results/gsm8k/gsm8k_Llama-3.2-1B-Instruct-to-Llama-3.1-8B-Instruct-GPTQ-4bit-14408045-g3_14409662.json) |
| Compiled 1B → GPTQ 8B, γ = 3 (E6) | 39.47 | 7.74 | – | [run](results/e6/e6_compiled_1B_to_8B_GPTQ_g3_full_14414812.json) |

**Measurement method:** each prompt generates 256 new tokens with greedy decoding at batch size 1, after 5 warm-up generations; 1 measured run per prompt over all 880 prompts. Every `generate()` call is bracketed by `torch.cuda.synchronize()`; TTFT and TPOT come from a token streamer; per-round draft and verify times from CUDA events.

**Headline result:** compiling the 1B draft model raised BF16 speculative decoding from 45.5 to 60.8 tokens/s (1.65x the 8B target alone) on one RTX A6000, with GSM8K accuracy unchanged (84.46% vs 84.38%).

---

## 5. Repository Structure

```
.
├── README.md
├── LICENSE                     # MIT
├── THIRD_PARTY_NOTICES         # vendored SPEED-Bench preparation script (NVIDIA, Apache-2.0)
├── requirements.txt            # pinned versions used for the reported results
├── environment.yml
├── configs/                    # one .env per experiment: baselines, gamma_sweep, gptq_sweep,
│                               # launch_overhead, combined, optimized, gsm8k, batch_sweep
├── scripts/
│   ├── common.sh, setup_env.sh # shared job setup; environment and model download
│   ├── prepare_speedbench.sh   # builds SPEED-Bench with full prompts (the dataset step)
│   ├── run_baseline.sh         # one benchmark run (any model, draft, gamma, E4 mode, profiler)
│   ├── run_optimized.sh        # the headline configuration
│   ├── submit.sh               # submits every job of one experiment (configs/)
│   ├── run_gsm8k.sh, run_quantize.sh, run_quantize_tinygemm.sh, run_batch_sweep.sh
│   └── smoke_all.sh            # one GPU job: a short run of every experiment
├── src/specdec/
│   ├── baseline.py             # SPEED-Bench benchmark entry point
│   ├── config.py, data.py, models.py, tracking.py, report.py, metrics.py
│   ├── eval_gsm8k.py, verify_cost.py, compare_outputs.py
│   ├── quantize_gptq.py, quantize_tinygemm.py, batch_sweep.py
│   ├── analysis/               # E1, E3, E4 plots from result files
│   └── third_party/            # speed_bench_prepare.py (unchanged)
├── tests/                      # CPU unit tests (tiny random models, no downloads)
├── results/
│   ├── baseline/, e6/, gsm8k/, batch_sweep/   # reported result JSONs
│   ├── archive/                # superseded runs (FP16, placeholder prompts, smoke, subsets)
│   ├── figures/, profiles/     # figures and profiler summaries / screenshots
│   ├── gptq_checkpoint_14408045/   # quantization config and log of the GPTQ checkpoint used
│   └── logs/                   # Slurm logs of the reported jobs
└── deliverables/               # final report, presentation, demo
```

---

## 6. How to Reproduce

All jobs are Slurm batch scripts submitted from the repo root (`-A <account> -p <partition>` for your cluster). Each job builds the pinned environment and downloads the models on first use (`scripts/setup_env.sh`).

### 6.1 Environment

```bash
git clone https://github.com/anrunwang/COMS-E6998-SpecDec-final-project.git
cd COMS-E6998-SpecDec-final-project
hf auth login        # access to the gated Llama 3.x models and cais/hle
wandb login          # or submit jobs with WANDB=0
```

Outside Slurm: `python3.11 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`, then `export PYTHONPATH=src`.

**Requirements:** Python 3.11, CUDA 12.8, a GPU with at least 24 GB of memory (the reported results used a 48 GB RTX A6000).

### 6.2 Data

```bash
sbatch -A <account> -p <partition> scripts/prepare_speedbench.sh
```

SPEED-Bench's Hub copy replaces 494 of the 880 qualitative prompts with a placeholder. The script fetches each prompt from its source dataset (accept the terms of [cais/hle](https://huggingface.co/datasets/cais/hle) first) into `data/speed_bench/`, which stays out of git.

### 6.3 Baseline and Optimized Runs

```bash
RUNS=1 sbatch -A <account> -p <partition> scripts/run_baseline.sh meta-llama/Llama-3.1-8B-Instruct full   # 8B alone
sbatch -A <account> -p <partition> scripts/run_optimized.sh                                       # compiled 1B draft -> 8B, gamma 3
scripts/submit.sh launch_overhead -A <account> -p <partition>                                     # E4, all modes
```

Every experiment: `scripts/submit.sh <experiment>` with `baselines`, `gamma_sweep`, `launch_overhead`, `optimized`, `batch_sweep`, and (with `GPTQ_MODEL=<checkpoint>`) `gptq_sweep`, `combined`, `gsm8k`. `DRY_RUN=1` prints the `sbatch` commands.

### 6.4 Evaluation

```bash
DRAFT=meta-llama/Llama-3.2-1B-Instruct DRAFT_OPT=draft-compile sbatch -A <account> -p <partition> scripts/run_gsm8k.sh
python -m specdec.compare_outputs results/baseline/<8B alone>.json results/baseline/<speculative>.json
```

### 6.5 Profiling

```bash
PROFILE=torch DRAFT=meta-llama/Llama-3.2-1B-Instruct GAMMA=3 sbatch -A <account> -p <partition> scripts/run_baseline.sh meta-llama/Llama-3.1-8B-Instruct smoke
PROFILE=nsys  DRAFT=meta-llama/Llama-3.2-1B-Instruct GAMMA=3 sbatch -A <account> -p <partition> scripts/run_baseline.sh meta-llama/Llama-3.1-8B-Instruct smoke
# open results/profiles/*_torch_trace.json in https://ui.perfetto.dev, *.nsys-rep in Nsight Systems
```

Raw profiler traces and quantized-model artifacts are available in the [external artifact folder](https://drive.google.com/drive/folders/1wDsMYG2kv1YhWCQMJlFFSLPBntk4Nr-9?usp=sharing). These files are not committed to GitHub because of their size; `results/profiles/` holds the summaries and screenshots used in Section 3.

### 6.6 Quickstart: Headline Result

About 4 hours of GPU time on one RTX A6000 after SPEED-Bench is built (1 measured run per prompt, as reported):

```bash
RUNS=1 sbatch -A <account> -p <partition> scripts/run_baseline.sh meta-llama/Llama-3.1-8B-Instruct full
DRAFT=meta-llama/Llama-3.2-1B-Instruct GAMMA=3 DRAFT_OPT=eager RUNS=1 sbatch -A <account> -p <partition> scripts/run_baseline.sh meta-llama/Llama-3.1-8B-Instruct full
sbatch -A <account> -p <partition> scripts/run_optimized.sh
```

Compare `mean_tokens_per_sec` in the three `results/baseline/*.json` summaries.

**Checkpoints:** not shared. `scripts/run_quantize.sh` rebuilds the GPTQ checkpoint (`results/gptq_checkpoint_14408045/` has the configuration and log of the one used). Quantized-model artifacts are available in the [external artifact folder](https://drive.google.com/drive/folders/1wDsMYG2kv1YhWCQMJlFFSLPBntk4Nr-9?usp=sharing).

**Check everything at once:** `sbatch -A <account> -p <partition> scripts/smoke_all.sh` runs a short version of every experiment in one GPU job and prints which steps pass. Local, without a GPU: `pip install pytest && PYTHONPATH=src pytest tests`.

---

## 7. Experiment Tracking

- **Dashboard:** https://forge.coreweave.com/wandb/specdec-columbia
- **Platform:** Weights & Biases
- **Run groups:** runs are grouped by study instead of baseline/optimized tags: `baselines` (E0), `gamma-sweep` (E1), `gptq-sweep` (E2), `launch-overhead` (E4, including the optimized run), `combined` (E6), `gsm8k`. Run names describe the configuration, e.g. `1B-to-8B-bf16-g3-draft-compile`.

---

## 8. Correctness, Trade-offs and Observations

**Correctness or quality check:** greedy speculative decoding must return the target's own tokens. `compare_outputs.py` compares the generated tokens of a speculative run against the 8B target alone, prompt by prompt; GSM8K (8-shot chain of thought, 1,319 problems) checks end-task accuracy. The compiled draft kept accuracy (84.46% → 84.38%); the GPTQ target cost 2.43 points (82.03%).

**Observations:**

- **Compiled draft:** 1.34x throughput over the eager draft, because drafting time per round fell by ~47% (36 → 19 ms) once Inductor fused the draft's small kernels; CPU launch share fell and GPU active time rose from 45.9% to 56.8% ([`cpu_gpu_breakdown_before_after.png`](results/profiles/cpu_gpu_breakdown_before_after.png), [`trace_compiled_draft_fused.png`](results/profiles/trace_compiled_draft_fused.png)).
- **Speculation length:** acceptance falls as γ grows, so γ = 3 with the 1B draft gave the best throughput; the 3B draft accepts more tokens but costs more per round.
- **GPTQ target:** cuts peak memory by ~56% but verification time rose 21% (28.8 → 34.9 ms per round), so throughput stayed at 96% of BF16.
- **Trade-offs:** speculative decoding adds the draft's memory (+2.3 GiB) and roughly doubles TTFT; compilation adds warm-up time; GPTQ trades a little accuracy for memory.
- **What did not work:** combining the compiled draft with the GPTQ target (E6) was slower than either alone (39.5 tokens/s); with GPTQ the GPU was active only 24.1% of the time, so execution overhead dominated again.
- E3 used vLLM, not HF generate, so its numbers are not comparable with the other experiments.

![Speedup over the BF16 8B target alone](results/figures/techniques_ladder.png)

![Speedup vs gamma](results/figures/speedup_vs_gamma.png)

---

## 9. AI Use Disclosure

*Required. Per the HPML AI Use Policy on CourseWorks. The same block goes in the appendix of the final report.*

**Did your team use any AI tool in this project?**

- [ ] No, we did not use any AI tool.
- [x] Yes, as described below.

| Tool | What we used it for | Files or sections affected | How we checked the result |
| --- | --- | --- | --- |
| Claude | Implementation, refactoring, and for HPML concepts review | src, scripts | unit tests and code review |
| ChatGPT | Used to assist with visualization of results and preparation and formatting of the report | Report and figures | Graphs were validated against jsons containing actual results |

By submitting, the team confirms that the analysis, interpretations, and conclusions are our own and that all AI assistance is disclosed above.

---

## 10. License and Citation

Released under the MIT License. See [`LICENSE`](LICENSE). `src/specdec/third_party/speed_bench_prepare.py` is NVIDIA's, under Apache-2.0; see [`THIRD_PARTY_NOTICES`](THIRD_PARTY_NOTICES).

```bibtex
@misc{team30_2026hpml,
  title  = {Accelerating LLM Inference Through Speculative Decoding},
  author = {Wang, Anthony and Tzelios, Peter and Zhang, Susan and Subramanian, Rajan},
  year   = {2026},
  note   = {HPML Fall 2026 Final Project, Columbia University},
  url    = {https://github.com/anrunwang/COMS-E6998-SpecDec-final-project}
}
```

### References

1. Y. Leviathan, M. Kalman, Y. Matias. Fast Inference from Transformers via Speculative Decoding. ICML 2023. arXiv:2211.17192.
2. C. Chen, S. Borgeaud, G. Irving, J.-B. Lespiau, L. Sifre, J. Jumper. Accelerating Large Language Model Decoding with Speculative Sampling. arXiv:2302.01318, 2023.
3. E. Frantar, S. Ashkboos, T. Hoefler, D. Alistarh. GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers. ICLR 2023. arXiv:2210.17323.
4. E. Frantar, R. L. Castro, J. Chen, T. Hoefler, D. Alistarh. MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models. PPoPP 2025, pp. 239–251. arXiv:2408.11743.
5. T. Abramovich et al. SPEED-Bench: A Unified and Diverse Benchmark for Speculative Decoding. ICML 2026. arXiv:2604.09557.
6. A. Grattafiori et al. The Llama 3 Herd of Models. arXiv:2407.21783, 2024.
7. K. Cobbe et al. Training Verifiers to Solve Math Word Problems. arXiv:2110.14168, 2021.
8. T. Liu et al. PEARL: Parallel Speculative Decoding with Adaptive Draft Length. ICLR 2025. arXiv:2408.11850.

**Contact:** open a GitHub Issue.
