"""CPU unit tests for the benchmark code: prompt selection, naming, precision, draft setup,
the E4 --draft-optimization modes, metrics and one end-to-end measurement."""

import json
import math
from types import SimpleNamespace

import pytest
import torch

from specdec import config, data, metrics, models, tracking
from specdec.baseline import Benchmark, parse_args


# ---- data ---------------------------------------------------------------------------------

def _rows():
    rows = []
    for cat in ("coding", "math"):
        for i in range(7):
            rows.append({"question_id": f"{cat}-{i}", "category": cat, "messages": [{"role": "user", "content": f"q {i}"}]})
    rows.insert(1, {"question_id": "coding-empty", "category": "coding", "messages": [{"role": "user", "content": "  "}]})
    return rows


def test_select_prompts_smoke_takes_first_per_category_and_skips_empty():
    prompts = data.select_prompts(_rows(), "smoke")
    assert [p["question_id"] for p in prompts if p["category"] == "coding"] == [f"coding-{i}" for i in range(5)]
    assert len(prompts) == 2 * config.NUM_TESTS_PER_CATEGORY


def test_select_prompts_full_and_subset_keep_order():
    assert len(data.select_prompts(_rows(), "full")) == 14
    assert [p["question_id"] for p in data.select_prompts(_rows(), "full", subset=3)] == ["coding-0", "coding-1", "coding-2"]


def test_load_speedbench_rejects_placeholders_and_missing_file(tmp_path, monkeypatch):
    monkeypatch.setenv("SPEEDBENCH_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError):
        data.load_speedbench()
    row = {"question_id": "a", "category": "c", "messages": [{"role": "user", "content": config.SPEEDBENCH_PLACEHOLDER}]}
    (tmp_path / "qualitative.jsonl").write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError):
        data.load_speedbench()


# ---- models -------------------------------------------------------------------------------

def test_precision_label(tmp_path):
    assert models.precision_label("meta-llama/Llama-3.1-8B-Instruct") == "bf16"
    assert models.precision_label("meta-llama/Llama-3.1-8B-Instruct", torch.float16) == "fp16"
    (tmp_path / "gptq_manifest.json").write_text("{}")
    assert models.precision_label(str(tmp_path)) == "gptq-w4a16"
    assert not models.is_gptq_checkpoint(None)


def test_configure_draft_fixes_gamma():
    draft = SimpleNamespace(generation_config=SimpleNamespace())
    models.configure_draft(draft, 3)
    gc = draft.generation_config
    assert (gc.num_assistant_tokens, gc.num_assistant_tokens_schedule, gc.assistant_confidence_threshold) == (3, "constant", 0.0)


def _fake_models():
    def model():
        inner = SimpleNamespace(forward=lambda *a: None)
        return SimpleNamespace(model=inner)
    return model(), model()


@pytest.fixture
def compiled(monkeypatch):
    calls = []

    def fake_compile(fn, **kwargs):
        calls.append(kwargs)
        return "compiled"

    monkeypatch.setattr(torch, "compile", fake_compile)
    return calls


@pytest.mark.parametrize("name, kwargs", [
    (None, {}),
    ("eager", {"cache_implementation": "dynamic", "disable_compile": True}),
    ("static", {"cache_implementation": "static", "disable_compile": True}),
    ("compile", {"cache_implementation": "static", "disable_compile": False}),
])
def test_standalone_optimizations(name, kwargs, compiled):
    target, _ = _fake_models()
    assert models.apply_draft_optimization(name, target, None) == kwargs
    assert compiled == []


def test_compile_dynamic_sets_dynamic_compile_config(compiled):
    target, _ = _fake_models()
    kwargs = models.apply_draft_optimization("compile-dynamic", target, None)
    assert kwargs["compile_config"].dynamic is True and kwargs["cache_implementation"] == "static"


@pytest.mark.parametrize("name, compile_kwargs, which", [
    ("eager", None, None),
    ("draft-compile", {"dynamic": True, "fullgraph": False}, "draft"),
    ("draft-reduce-overhead", {"dynamic": True, "fullgraph": False, "mode": "reduce-overhead"}, "draft"),
    ("target-compile", {"dynamic": True, "fullgraph": False}, "target"),
])
def test_speculative_optimizations(name, compile_kwargs, which, compiled):
    target, draft = _fake_models()
    kwargs = models.apply_draft_optimization(name, target, draft)
    assert kwargs == {"cache_implementation": "dynamic", "disable_compile": True}
    assert compiled == ([compile_kwargs] if compile_kwargs else [])
    if which:
        assert {"draft": draft, "target": target}[which].model.forward == "compiled"


@pytest.mark.parametrize("name, with_draft", [("static", True), ("compile", True), ("draft-compile", False), ("target-compile", False)])
def test_optimization_rejected_for_wrong_run_type(name, with_draft, compiled):
    target, draft = _fake_models()
    with pytest.raises(ValueError):
        models.apply_draft_optimization(name, target, draft if with_draft else None)


# ---- tracking (names) ---------------------------------------------------------------------

def _args(*argv):
    return parse_args(["--model", "meta-llama/Llama-3.1-8B-Instruct", *argv])


def test_model_size_and_run_type():
    assert tracking.model_size("meta-llama/Llama-3.2-1B-Instruct") == "1B"
    assert tracking.model_size("models/Llama-3.1-8B-Instruct-GPTQ-4bit-14408045/") == "8B"
    assert tracking.run_type("meta-llama/Llama-3.1-8B-Instruct", False) == "target-alone"
    assert tracking.run_type("meta-llama/Llama-3.2-3B-Instruct", False) == "draft-alone"
    assert tracking.run_type("meta-llama/Llama-3.2-3B-Instruct", True) == "speculative"


def test_names_for_plain_runs_are_unchanged():
    a = _args("--draft", "meta-llama/Llama-3.2-1B-Instruct", "--gamma", "3")
    assert tracking.run_name(a) == "Llama-3.2-1B-Instruct-to-Llama-3.1-8B-Instruct-g3"
    assert tracking.wandb_name(a) == "1B-to-8B-bf16-g3"
    assert tracking.wandb_name(_args("--subset", "5")) == "8B-bf16-sub5"
    assert "draft_optimization" not in tracking.run_config(a, "abc")


def test_names_carry_the_optimization_except_eager():
    a = _args("--draft", "meta-llama/Llama-3.2-1B-Instruct", "--gamma", "3", "--draft-optimization", "draft-compile", "--profile", "torch")
    assert tracking.run_name(a) == "Llama-3.2-1B-Instruct-to-Llama-3.1-8B-Instruct-g3-draft-compile-prof-torch"
    assert tracking.wandb_name(a) == "1B-to-8B-bf16-g3-draft-compile"
    assert tracking.run_config(a, "abc")["draft_optimization"] == "draft-compile"
    eager = _args("--draft", "meta-llama/Llama-3.2-1B-Instruct", "--gamma", "3", "--draft-optimization", "eager")
    assert tracking.wandb_name(eager) == "1B-to-8B-bf16-g3"


def test_dtype_default_is_bf16():
    assert _args().dtype == torch.bfloat16
    assert _args("--dtype", "fp16").dtype == torch.float16
    assert tracking.wandb_name(_args("--dtype", "fp16")) == "8B-fp16"


# ---- metrics ------------------------------------------------------------------------------

def test_aggregate_and_json_safe():
    rows = [{"question_id": f"q{x}", "category": "c", "latency_s": x, "ttft_s": 0.1, "tpot_s": 0.01, "tokens_per_sec": 10.0, "peak_memory_gib": 1.0,
             "generated_tokens": 4, "prompt_tokens": 3} for x in (1.0, 2.0, 3.0)]
    out = metrics.aggregate(rows)
    assert out["num_generations"] == 3 and out["median_latency_s"] == 2.0
    assert metrics.json_safe({"a": float("nan"), "b": [math.inf, 1.0]}) == {"a": None, "b": [None, 1.0]}


def test_benchmark_measures_speculative_run_on_cpu(model_dirs, no_cuda_sync):
    args = parse_args(["--model", str(model_dirs["8B"]), "--draft", str(model_dirs["1B"]), "--gamma", "3", "--max-new-tokens", "8"])
    bench = Benchmark(args, torch.device("cpu"))
    m = bench.measure("w1 w2 w3 w4")
    assert m["generated_tokens"] == 8 and len(m["token_list"]) == 8
    assert 0.0 <= m["alpha"] <= 1.0 and m["rounds"] >= 1
    # Greedy speculative decoding returns the target's own greedy tokens.
    alone = Benchmark(parse_args(["--model", str(model_dirs["8B"]), "--max-new-tokens", "8"]), torch.device("cpu"))
    assert alone.measure("w1 w2 w3 w4")["token_list"] == m["token_list"]
