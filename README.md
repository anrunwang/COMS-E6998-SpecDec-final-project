## Environment Setup
To set up environment, run conda env create -f environment.yml

## Downloading Models
Both models are gated on Hugging Face. Request access on each model page, then authenticate with `hf auth login`.

Check that access was granted:
```
python -c "from huggingface_hub import model_info; info = model_info('meta-llama/Llama-3.1-8B-Instruct'); print('Model access confirmed:', info.id)"
```

Download the target model (~28 GB) and the draft model (~4 GB):
```
hf download meta-llama/Llama-3.1-8B-Instruct
hf download meta-llama/Llama-3.2-1B-Instruct
```

Files are cached under `~/.cache/huggingface/hub/`.

## Running on Insomnia
```
git clone <repo-url> && cd COMS-E6998-SpecDec-final-project
conda activate hpml-llm          # sbatch inherits this env's python
export HF_HUB_CACHE=<scratch>/huggingface_cache/hub   # optional: keep ~28 GB of models off home
wandb login                      # once, since the launcher logs to W&B

# Submit from the repo root. Pass your own account (and a partition if it has no default):
sbatch -A edu -p short run_baseline.sh meta-llama/Llama-3.1-8B-Instruct smoke
sbatch -A edu -p short run_baseline.sh meta-llama/Llama-3.1-8B-Instruct full
```
Slurm logs go to `logs/` and JSON results to `results/baseline/`. Both are tracked in git, so commit and push them from Insomnia to share results.
Set `PYTHON=/path/to/env/bin/python` to use a specific interpreter instead of the one on PATH.
