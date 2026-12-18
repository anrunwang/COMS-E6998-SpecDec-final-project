"""Shared fixtures: src/ on the import path, and tiny random Llama models (no downloads, CPU only)."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tokenizers import Tokenizer, models, pre_tokenizers  # noqa: E402
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast  # noqa: E402

VOCAB = 128
SPECIALS = ["<unk>", "<bos>", "<eos>", "<user>", "<assistant>", "<pad>", "<date>", "<nl>"]


def _tokenizer():
    words = [f"w{i}" for i in range(VOCAB - len(SPECIALS))]
    tok = Tokenizer(models.WordLevel(vocab={t: i for i, t in enumerate(SPECIALS + words)}, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, bos_token="<bos>", eos_token="<eos>", unk_token="<unk>", pad_token="<pad>")
    fast.chat_template = (
        "<bos>{% for m in messages %}<{{ m['role'] }}> {{ m['content'] }} {% endfor %}"
        "{% if add_generation_prompt %}<assistant>{% endif %}"
    )
    return fast


def _model(layers, seed):
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=layers, num_attention_heads=4,
        num_key_value_heads=2, max_position_embeddings=256, bos_token_id=1, eos_token_id=2, pad_token_id=5,
        initializer_range=0.25, tie_word_embeddings=False,
    )
    m = LlamaForCausalLM(cfg)
    with torch.no_grad():
        m.lm_head.weight[2].zero_()  # keep EOS unlikely so generations run to max_new_tokens
    return m.to(torch.bfloat16).eval()


@pytest.fixture(scope="session")
def model_dirs(tmp_path_factory):
    """Saved tiny models named like the real ones: {"8B": path, "1B": path}."""
    root = tmp_path_factory.mktemp("models")
    out = {}
    for size, layers, seed in (("8B", 2, 1), ("1B", 1, 2)):
        path = root / f"Llama-3.x-{size}-Instruct"
        _model(layers, seed).save_pretrained(path)
        _tokenizer().save_pretrained(path)
        out[size] = path
    return out


@pytest.fixture
def no_cuda_sync(monkeypatch):
    """Let GPU-only timing calls run on a CPU build of torch."""
    for name in ("synchronize", "reset_peak_memory_stats"):
        monkeypatch.setattr(torch.cuda, name, lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *a, **k: 0)
