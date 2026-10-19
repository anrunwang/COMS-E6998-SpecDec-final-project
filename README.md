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
