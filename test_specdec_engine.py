"""Tests for specdec_engine.SpecDecoder against HF generate() (transformers 5.13).

    python -m unittest -v test_specdec_engine

No downloads: tiny Llama models are built from a config with fixed seeds, in FP32 so the
checks test the algorithm, not rounding. Runs on CUDA when available (real CUDA events,
inductor and CUDA graphs for the compile tests), otherwise on CPU (host-timer events,
torch.compile with the aot_eager backend). FP16 parity on the real 8B/1B models is checked
with baseline.py smoke runs, compare_outputs.py and bench_compile.py.
"""

import copy
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import torch
from torch._dynamo.utils import counters
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.generation.streamers import BaseStreamer

import bench_compile
import specdec_metrics as sm
import baseline
from baseline import configure_draft, parse_args
from specdec_engine import SpecDecoder, make_cache, rollback

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
VOCAB = 128
NO_EOS = VOCAB + 1  # an id the models never emit: generation runs to max_new_tokens
GAMMAS = (1, 2, 4, 6)
# (backend, mode) pairs for the compile tests. CPU: aot_eager traces with dynamo like inductor
# but skips code generation (inductor on CPU needs minutes). CUDA: the real thing.
if DEVICE.type == "cuda":
    COMPILE_CASES = [("inductor", "default"), ("inductor", "reduce-overhead")]
else:
    COMPILE_CASES = [("aot_eager", "default")]


def tiny_llama(seed, layers=2):
    config = LlamaConfig(
        vocab_size=VOCAB,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
        # Wide weights spread the logits, so greedy choices are far from ties.
        initializer_range=0.2,
        tie_word_embeddings=False,
        bos_token_id=0,
        eos_token_id=NO_EOS,
        pad_token_id=0,
    )
    torch.manual_seed(seed)
    model = LlamaForCausalLM(config).to(DEVICE, torch.float32).eval()
    model.generation_config.eos_token_id = NO_EOS
    model.generation_config.pad_token_id = 0
    return model


def perturbed_copy(model, scale, seed):
    """Same weights plus noise: a draft that agrees with the target part of the time."""
    other = copy.deepcopy(model)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for p in other.parameters():
            p.add_(torch.randn(p.shape, generator=gen).to(p.device) * scale * p.std())
    return other


def prompt(length, seed):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    ids = torch.randint(1, VOCAB, (1, length), generator=gen).to(DEVICE)
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


class RecordingStreamer(BaseStreamer):
    """Keeps every streamer call, for call-by-call comparison."""

    def __init__(self):
        self.calls = []

    def put(self, value):
        self.calls.append(("put", tuple(value.shape), value.tolist()))

    def end(self):
        self.calls.append(("end",))


def hf_generate(target, draft, gamma, inputs, max_new_tokens, streamer=None):
    """HF generate() exactly as baseline.py calls it."""
    if draft is not None:
        configure_draft(draft, gamma)
    with torch.inference_mode():
        return target.generate(
            **inputs,
            assistant_model=draft,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=0,
            streamer=streamer,
        )


def hf_rounds(target, draft, gamma, inputs, max_new_tokens):
    """HF output and its per-round stats (SpecDecRecorder)."""
    configure_draft(draft, gamma)
    with sm.SpecDecRecorder(target) as rec:
        out = hf_generate(target, draft, gamma, inputs, max_new_tokens)
    return out, rec


def custom_rounds(decoder, inputs, max_new_tokens, streamer=None):
    with decoder.recorder() as rec, torch.inference_mode():
        out = decoder.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=0, streamer=streamer)
    return out, rec


class Models:
    target = tiny_llama(seed=0)
    drafts = {
        "self": None,  # the target itself: every candidate must be accepted
        "perturbed": perturbed_copy(target, scale=0.3, seed=1),  # mixed acceptance
        "random": tiny_llama(seed=2, layers=1),  # near-zero acceptance
    }
    drafts["self"] = target
    prompts = [prompt(n, seed=n) for n in (5, 17, 40)]


# --------------------------------------------------------------------------- #
# Output format: drop-in for HF generate()
# --------------------------------------------------------------------------- #
class TestOutputFormat(unittest.TestCase):
    def check_same_output(self, draft, cache):
        target = Models.target
        inputs = Models.prompts[1]
        hf_stream, our_stream = RecordingStreamer(), RecordingStreamer()
        ref = hf_generate(target, draft, 4, inputs, 24, streamer=hf_stream)
        dec = SpecDecoder(target, draft, gamma=4, cache=cache, max_cache_len=128)
        with torch.inference_mode():
            out = dec.generate(**inputs, max_new_tokens=24, do_sample=False, pad_token_id=0, streamer=our_stream)
        self.assertIs(type(out), type(ref))
        self.assertEqual(out.dtype, ref.dtype)
        self.assertEqual(out.device, ref.device)
        self.assertEqual(out.shape, ref.shape)
        self.assertTrue(torch.equal(out, ref))
        self.assertTrue(torch.equal(out[:, : inputs["input_ids"].shape[1]], inputs["input_ids"]))
        self.assertEqual(our_stream.calls, hf_stream.calls)

    def test_speculative_dynamic(self):
        self.check_same_output(Models.drafts["perturbed"], "dynamic")

    def test_speculative_static(self):
        self.check_same_output(Models.drafts["perturbed"], "static")

    def test_target_alone_dynamic(self):
        self.check_same_output(None, "dynamic")

    def test_target_alone_static(self):
        self.check_same_output(None, "static")

    def test_timing_streamer_first_burst(self):
        """TokenTimingStreamer sees the same first burst from both engines."""
        target, draft = Models.target, Models.drafts["perturbed"]
        inputs = Models.prompts[0]
        hf_ts, our_ts = sm.TokenTimingStreamer(), sm.TokenTimingStreamer()
        ref = hf_generate(target, draft, 4, inputs, 20, streamer=hf_ts)
        dec = SpecDecoder(target, draft, gamma=4)
        out = dec.generate(**inputs, max_new_tokens=20, streamer=our_ts)
        self.assertTrue(torch.equal(out, ref))
        self.assertEqual(our_ts.first_burst, hf_ts.first_burst)
        n_new = out.shape[1] - inputs["input_ids"].shape[1]
        ttft, tpot = sm.ttft_tpot(0.0, our_ts.first_time + 1.0, our_ts, n_new)
        self.assertGreaterEqual(ttft, 0.0)
        self.assertGreater(tpot, 0.0)

    def test_rejects_unsupported_calls(self):
        dec = SpecDecoder(Models.target, Models.drafts["perturbed"], gamma=4)
        ids = Models.prompts[0]["input_ids"]
        with self.assertRaises(NotImplementedError):
            dec.generate(input_ids=ids, max_new_tokens=4, do_sample=True)
        with self.assertRaises(ValueError):
            dec.generate(input_ids=ids.repeat(2, 1), max_new_tokens=4)
        mask = torch.ones_like(ids)
        mask[0, 0] = 0
        with self.assertRaises(ValueError):
            dec.generate(input_ids=ids, attention_mask=mask, max_new_tokens=4)
        with self.assertRaises(ValueError):
            dec.generate(input_ids=ids, max_new_tokens=4, assistant_model=Models.drafts["random"])


# --------------------------------------------------------------------------- #
# Tokens and acceptance vs HF
# --------------------------------------------------------------------------- #
class TestTokensMatchHF(unittest.TestCase):
    def test_speculative_matches_hf_and_greedy(self):
        target = Models.target
        for draft_name, draft in Models.drafts.items():
            for gamma in GAMMAS:
                for i, inputs in enumerate(Models.prompts):
                    with self.subTest(draft=draft_name, gamma=gamma, prompt=i):
                        greedy = hf_generate(target, None, gamma, inputs, 30)
                        ref, hf_rec = hf_rounds(target, draft, gamma, inputs, 30)
                        self.assertTrue(torch.equal(ref, greedy), "HF assisted != HF greedy (reference broken)")
                        for cache in ("dynamic", "static"):
                            dec = SpecDecoder(target, draft, gamma=gamma, cache=cache, max_cache_len=128)
                            out, rec = custom_rounds(dec, inputs, 30)
                            self.assertTrue(torch.equal(out, ref), f"{cache}: tokens differ from HF")
                            hf_acc = [int(r["accepted"]) for r in hf_rec.rounds]
                            self.assertEqual([r["accepted"] for r in rec.rounds], hf_acc, cache)
                            self.assertEqual([r["proposed"] for r in rec.rounds], [r["proposed"] for r in hf_rec.rounds], cache)

    def test_self_draft_accepts_everything(self):
        """Draft == target: any draft-cache error (rollback, 2-token refeed) shows up as a rejection."""
        target = Models.target
        for cache in ("dynamic", "static"):
            for gamma in GAMMAS:
                with self.subTest(cache=cache, gamma=gamma):
                    dec = SpecDecoder(target, target, gamma=gamma, cache=cache, max_cache_len=128)
                    _, rec = custom_rounds(dec, Models.prompts[2], 40)
                    for r in rec.rounds:
                        self.assertEqual(r["accepted"], r["proposed"])
                    self.assertTrue(all(r["proposed"] == gamma for r in rec.rounds[:-1]))

    def test_target_alone_matches_hf(self):
        target = Models.target
        for i, inputs in enumerate(Models.prompts):
            ref = hf_generate(target, None, 0, inputs, 30)
            for cache in ("dynamic", "static"):
                with self.subTest(prompt=i, cache=cache):
                    dec = SpecDecoder(target, None, cache=cache, max_cache_len=128)
                    self.assertTrue(torch.equal(dec.generate(**inputs, max_new_tokens=30), ref))

    def test_eos_mid_round(self):
        """EOS inside a draft burst: HF and ours stop at the same token."""
        target, draft = Models.target, Models.drafts["perturbed"]
        inputs = Models.prompts[1]
        n_prompt = inputs["input_ids"].shape[1]
        free_run = hf_generate(target, None, 0, inputs, 30)[0, n_prompt:].tolist()
        # Use tokens that first appear at different depths of the output as EOS.
        candidates = [t for i, t in enumerate(free_run) if t not in free_run[:i]][1:6]
        self.assertTrue(candidates)
        try:
            for eos in candidates:
                target.generation_config.eos_token_id = [eos, NO_EOS]
                for gamma in GAMMAS:
                    for cache in ("dynamic", "static"):
                        with self.subTest(eos=eos, gamma=gamma, cache=cache):
                            ref, hf_rec = hf_rounds(target, draft, gamma, inputs, 30)
                            self.assertEqual(int(ref[0, -1]), eos)
                            dec = SpecDecoder(target, draft, gamma=gamma, cache=cache, max_cache_len=128)
                            out, rec = custom_rounds(dec, inputs, 30)
                            self.assertTrue(torch.equal(out, ref))
                            self.assertEqual([r["accepted"] for r in rec.rounds], [int(r["accepted"]) for r in hf_rec.rounds])
                    with self.subTest(eos=eos, mode="self-draft"):
                        # The draft proposes EOS itself, and all candidates match: HF's n -= 1 case.
                        ref = hf_generate(target, target, 4, inputs, 30)
                        out = SpecDecoder(target, target, gamma=4).generate(**inputs, max_new_tokens=30)
                        self.assertTrue(torch.equal(out, ref))
        finally:
            target.generation_config.eos_token_id = NO_EOS

    def test_length_edge_cases(self):
        """max_new_tokens = 1, and lengths whose last round has k = 0 or k < gamma."""
        target, draft = Models.target, Models.drafts["self"]
        inputs = Models.prompts[0]
        for gamma in GAMMAS:
            for max_new in (1, 2, 3, gamma, gamma + 1, gamma + 2, 2 * gamma + 1):
                for cache in ("dynamic", "static"):
                    with self.subTest(gamma=gamma, max_new=max_new, cache=cache):
                        ref, hf_rec = hf_rounds(target, draft, gamma, inputs, max_new)
                        dec = SpecDecoder(target, draft, gamma=gamma, cache=cache, max_cache_len=128)
                        out, rec = custom_rounds(dec, inputs, max_new)
                        self.assertEqual(out.shape[1], inputs["input_ids"].shape[1] + max_new)
                        self.assertTrue(torch.equal(out, ref))
                        self.assertEqual([r["proposed"] for r in rec.rounds], [r["proposed"] for r in hf_rec.rounds])

    def test_streamer_bursts_are_the_output(self):
        target, draft = Models.target, Models.drafts["perturbed"]
        inputs = Models.prompts[2]
        stream = RecordingStreamer()
        out, rec = custom_rounds(SpecDecoder(target, draft, gamma=4), inputs, 30, streamer=stream)
        puts = [c for c in stream.calls if c[0] == "put"]
        self.assertEqual(puts[0][2], inputs["input_ids"].tolist())
        bursts = [c[2][0] for c in puts[1:]]
        self.assertEqual(sum(bursts, []), out[0, inputs["input_ids"].shape[1]:].tolist())
        self.assertEqual(len(bursts), len(rec.rounds))
        self.assertEqual(len(bursts[0]), rec.rounds[0]["accepted"] + 1)
        self.assertEqual(stream.calls[-1], ("end",))


# --------------------------------------------------------------------------- #
# Caches
# --------------------------------------------------------------------------- #
class TestCaches(unittest.TestCase):
    def logits_after_rollback(self, kind):
        """Fill the cache with prefix + junk, roll back, feed the real suffix."""
        model = Models.target
        ids = prompt(24, seed=7)["input_ids"]
        junk = prompt(6, seed=8)["input_ids"]
        cache = make_cache(model, kind, max_cache_len=64)
        with torch.inference_mode():
            model(input_ids=ids[:, :12], past_key_values=cache)
            model(input_ids=junk, past_key_values=cache)
            rollback(cache, 12)
            self.assertEqual(int(cache.get_seq_length()), 12)
            return model(input_ids=ids[:, 12:], past_key_values=cache).logits, cache

    def fresh_logits(self):
        model = Models.target
        ids = prompt(24, seed=7)["input_ids"]
        with torch.inference_mode():
            cache = make_cache(model, "dynamic")
            model(input_ids=ids[:, :12], past_key_values=cache)
            return model(input_ids=ids[:, 12:], past_key_values=cache).logits

    def test_rollback_dynamic(self):
        logits, cache = self.logits_after_rollback("dynamic")
        torch.testing.assert_close(logits, self.fresh_logits(), rtol=1e-5, atol=1e-5)
        self.assertEqual(int(cache.get_seq_length()), 24)

    def test_rollback_static_masks_stale_entries(self):
        logits, cache = self.logits_after_rollback("static")
        torch.testing.assert_close(logits, self.fresh_logits(), rtol=1e-4, atol=1e-4)
        self.assertEqual(int(cache.get_seq_length()), 24)

    def test_cache_lengths_after_generate(self):
        target, draft = Models.target, Models.drafts["perturbed"]
        inputs = Models.prompts[1]
        n_prompt = inputs["input_ids"].shape[1]
        for cache in ("dynamic", "static"):
            checked = 0
            for max_new in range(20, 30):
                with self.subTest(cache=cache, max_new=max_new):
                    dec = SpecDecoder(target, draft, gamma=4, cache=cache, max_cache_len=128)
                    out, rec = custom_rounds(dec, inputs, max_new)
                    total = out.shape[1]
                    # Target holds everything but the last token.
                    self.assertEqual(int(dec.target_cache.get_seq_length()), total - 1)
                    # Draft, last round: rolled back to L - 2, fed 2 tokens, then k - 1 more.
                    last = rec.rounds[-1]
                    before_last = total - (last["accepted"] + 1)
                    k_last = min(4, n_prompt + max_new - before_last - 1)
                    if k_last > 0:
                        self.assertEqual(int(dec.draft_cache.get_seq_length()), before_last + k_last - 1)
                        checked += 1
            self.assertGreater(checked, 0)

    def test_static_cache_is_reused(self):
        target, draft = Models.target, Models.drafts["perturbed"]
        a, b = Models.prompts[0], Models.prompts[2]  # b is longer: leaves stale entries past a
        dec = SpecDecoder(target, draft, gamma=4, cache="static", max_cache_len=128)
        out_a1 = dec.generate(**a, max_new_tokens=20)
        ptrs = [(l.keys.data_ptr(), l.values.data_ptr()) for c in (dec.target_cache, dec.draft_cache) for l in c.layers]
        caches = (dec.target_cache, dec.draft_cache)
        dec.generate(**b, max_new_tokens=30)
        out_a2 = dec.generate(**a, max_new_tokens=20)
        self.assertTrue(torch.equal(out_a1, out_a2))
        self.assertIs(dec.target_cache, caches[0])
        self.assertIs(dec.draft_cache, caches[1])
        self.assertEqual(ptrs, [(l.keys.data_ptr(), l.values.data_ptr()) for c in caches for l in c.layers])
        self.assertTrue(torch.equal(out_a1, hf_generate(target, draft, 4, a, 20)))

    def test_static_cache_overflow_raises(self):
        dec = SpecDecoder(Models.target, Models.drafts["perturbed"], gamma=4, cache="static", max_cache_len=20)
        with self.assertRaises(ValueError):
            dec.generate(**Models.prompts[1], max_new_tokens=10)  # 17 + 10 > 20
        dec.generate(**Models.prompts[1], max_new_tokens=3)  # 17 + 3 fits

    def test_static_needs_length(self):
        with self.assertRaises(ValueError):
            SpecDecoder(Models.target, cache="static")


# --------------------------------------------------------------------------- #
# Profiling and metrics
# --------------------------------------------------------------------------- #
class TestProfiling(unittest.TestCase):
    def test_round_events(self):
        dec = SpecDecoder(Models.target, Models.drafts["perturbed"], gamma=4)
        stream = RecordingStreamer()
        out, rec = custom_rounds(dec, Models.prompts[1], 30, streamer=stream)
        self.assertEqual(len(rec.rounds), sum(c[0] == "put" for c in stream.calls) - 1)
        for r in rec.rounds:
            self.assertEqual(set(r), {"start", "draft_end", "verify_start", "verify_end", "end", "proposed", "accepted"})
            round_ms = r["start"].elapsed_time(r["end"])
            draft_ms = r["start"].elapsed_time(r["draft_end"])
            verify_ms = r["verify_start"].elapsed_time(r["verify_end"])
            self.assertGreaterEqual(draft_ms, 0)
            self.assertGreater(verify_ms, 0)
            self.assertLessEqual(draft_ms + verify_ms, round_ms + 1e-3)
        self.assertIsNone(dec._recorder)

    def test_summary_matches_hf_recorder(self):
        target, draft = Models.target, Models.drafts["perturbed"]
        inputs = Models.prompts[2]
        n_prompt = inputs["input_ids"].shape[1]
        ref, hf_rec = hf_rounds(target, draft, 4, inputs, 30)
        out, rec = custom_rounds(SpecDecoder(target, draft, gamma=4), inputs, 30)
        n_new = out.shape[1] - n_prompt
        ours, hfs = rec.summarize(n_new), hf_rec.summarize(ref.shape[1] - n_prompt)
        self.assertEqual(set(ours), set(hfs))
        for key in ("rounds", "proposed_tokens", "accepted_tokens", "alpha", "tau", "accepted_per_round"):
            self.assertEqual(ours[key], hfs[key], key)
        for key in ("first_round_ms", "round_ms", "draft_ms_per_round", "verify_ms_per_round", "draft_ms_per_token"):
            self.assertGreater(ours[key], 0, key)
        rows = [
            {"question_id": "q", "category": "c", "latency_s": 1.0, "ttft_s": 0.1, "tpot_s": 0.01, "peak_memory_gib": 0.0,
             "generated_tokens": n_new, **summary}
            for summary in (ours, hfs)
        ]
        agg = sm.aggregate(rows)
        self.assertEqual(agg["alpha"], ours["alpha"])
        self.assertEqual(agg["tau"], ours["tau"])

    def test_torch_profiler_sees_phases(self):
        dec = SpecDecoder(Models.target, Models.drafts["perturbed"], gamma=4)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            out, rec = custom_rounds(dec, Models.prompts[1], 30)
        counts = {e.key: e.count for e in prof.key_averages()}
        for phase in ("draft", "verify", "accept"):
            self.assertEqual(counts.get(phase), len(rec.rounds), phase)

    def test_nvtx_flag(self):
        """nvtx=True records the same rounds (NVTX ranges themselves need nsys to see)."""
        dec = SpecDecoder(Models.target, Models.drafts["perturbed"], gamma=4)
        with dec.recorder(nvtx=True) as rec:
            out = dec.generate(**Models.prompts[0], max_new_tokens=12)
        self.assertTrue(torch.equal(out, hf_generate(Models.target, Models.drafts["perturbed"], 4, Models.prompts[0], 12)))
        self.assertGreater(len(rec.rounds), 0)

    def test_no_recorder_records_nothing(self):
        dec = SpecDecoder(Models.target, Models.drafts["perturbed"], gamma=4)
        dec.generate(**Models.prompts[0], max_new_tokens=12)
        rec = dec.recorder()
        self.assertEqual(rec.rounds, [])


# --------------------------------------------------------------------------- #
# torch.compile
# --------------------------------------------------------------------------- #
class CompileTestCase(unittest.TestCase):
    """Fresh dynamo state per test; hitting the recompile limit raises instead of silently
    running eager (which would make "compiled == eager" pass trivially)."""

    def setUp(self):
        torch.compiler.reset()
        counters.clear()
        self._limit_hit = torch._dynamo.config.fail_on_recompile_limit_hit
        torch._dynamo.config.fail_on_recompile_limit_hit = True

    def tearDown(self):
        torch._dynamo.config.fail_on_recompile_limit_hit = self._limit_hit
        torch.compiler.reset()

    @staticmethod
    def compiled(draft, backend, mode, gamma=4, max_cache_len=128):
        return SpecDecoder(
            Models.target, draft, gamma=gamma, cache="static", max_cache_len=max_cache_len,
            compile_mode=mode, compile_backend=backend, fullgraph=True,
        )

    @staticmethod
    def graphs():
        return counters["stats"]["unique_graphs"]


class TestCompile(CompileTestCase):
    def test_compiled_matches_hf(self):
        target = Models.target
        drafts = {"perturbed": Models.drafts["perturbed"], "alone": None}
        gammas = (4,) if DEVICE.type == "cuda" else (1, 4)
        if DEVICE.type != "cuda":
            drafts["self"] = target  # under CUDA graphs a self-draft re-records constantly; CPU only
        for backend, mode in COMPILE_CASES:
            for name, draft in drafts.items():
                for gamma in gammas if draft is not None else (4,):
                    # One precompile serves every prompt, as in a benchmark run.
                    dec = self.compiled(draft, backend, mode, gamma)
                    dec.precompile()
                    for i, inputs in enumerate(Models.prompts):
                        with self.subTest(backend=backend, mode=mode, draft=name, gamma=gamma, prompt=i):
                            if draft is None:
                                ref, hf_rec = hf_generate(target, None, 0, inputs, 30), None
                            else:
                                ref, hf_rec = hf_rounds(target, draft, gamma, inputs, 30)
                            with torch.compiler.set_stance("fail_on_recompile"):
                                out, rec = custom_rounds(dec, inputs, 30)
                            self.assertTrue(torch.equal(out, ref))
                            if hf_rec is not None:
                                self.assertEqual([r["accepted"] for r in rec.rounds], [int(r["accepted"]) for r in hf_rec.rounds])

    def test_precompile_builds_every_decode_graph(self):
        """precompile() makes one graph per decode shape; afterwards nothing recompiles.

        Uses the 1-layer draft: a draft with the target's architecture would share the
        target's graphs for equal shapes, so the count would be lower.
        """
        target, draft = Models.target, Models.drafts["random"]
        for backend, mode in COMPILE_CASES:
            with self.subTest(backend=backend, mode=mode):
                torch.compiler.reset()
                counters.clear()
                dec = self.compiled(draft, backend, mode, gamma=4)
                self.assertGreater(dec.precompile(), 0.0)
                self.assertEqual(self.graphs(), len(dec.decode_shapes()))  # 2 draft + 5 target shapes
                self.assertEqual(sum(counters["graph_break"].values()), 0)
                n_prompt = Models.prompts[1]["input_ids"].shape[1]
                free_run = hf_generate(target, None, 0, Models.prompts[1], 30)[0, n_prompt:].tolist()
                eos = free_run[7]
                with torch.compiler.set_stance("fail_on_recompile"):
                    for inputs in Models.prompts:
                        for max_new in (1, 2, 3, 30):
                            out = dec.generate(**inputs, max_new_tokens=max_new)
                            self.assertTrue(torch.equal(out, hf_generate(target, draft, 4, inputs, max_new)))
                    try:
                        target.generation_config.eos_token_id = [eos, NO_EOS]
                        out = dec.generate(**Models.prompts[1], max_new_tokens=30)
                        self.assertEqual(int(out[0, -1]), eos)
                        self.assertTrue(torch.equal(out, hf_generate(target, draft, 4, Models.prompts[1], 30)))
                    finally:
                        target.generation_config.eos_token_id = NO_EOS
                self.assertEqual(self.graphs(), len(dec.decode_shapes()))

    def test_target_alone_precompile(self):
        backend, mode = COMPILE_CASES[0]
        dec = self.compiled(None, backend, mode)
        dec.precompile()
        self.assertEqual(self.graphs(), 1)
        with torch.compiler.set_stance("fail_on_recompile"):
            for inputs in Models.prompts:
                self.assertTrue(torch.equal(dec.generate(**inputs, max_new_tokens=20), hf_generate(Models.target, None, 0, inputs, 20)))

    def test_models_stay_eager(self):
        """Compiling a decoder never compiles the models: eager decoders and HF add no graphs."""
        backend, mode = COMPILE_CASES[0]
        target, draft = Models.target, Models.drafts["perturbed"]
        dec = self.compiled(draft, backend, mode)
        dec.precompile()
        dec.generate(**Models.prompts[0], max_new_tokens=12)
        before = self.graphs()
        SpecDecoder(target, draft, gamma=4).generate(**Models.prompts[0], max_new_tokens=12)
        SpecDecoder(target, draft, gamma=4, cache="static", max_cache_len=128).generate(**Models.prompts[0], max_new_tokens=12)
        hf_generate(target, draft, 4, Models.prompts[0], 12)
        self.assertEqual(self.graphs(), before)

    def test_compiled_profiling(self):
        backend, mode = COMPILE_CASES[0]
        dec = self.compiled(Models.drafts["perturbed"], backend, mode)
        dec.precompile()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            out, rec = custom_rounds(dec, Models.prompts[1], 30)
        counts = {e.key: e.count for e in prof.key_averages()}
        for phase in ("draft", "verify", "accept"):
            self.assertEqual(counts.get(phase), len(rec.rounds), phase)
        summary = rec.summarize(out.shape[1] - Models.prompts[1]["input_ids"].shape[1])
        self.assertGreater(summary["verify_ms_per_round"], 0)

    def test_invalid_settings(self):
        with self.assertRaises(ValueError):
            SpecDecoder(Models.target, cache="dynamic", compile_mode="default")
        with self.assertRaises(ValueError):
            SpecDecoder(Models.target, cache="static", max_cache_len=64, compile_mode="fastest")
        self.assertEqual(SpecDecoder(Models.target, cache="static", max_cache_len=64).precompile(), 0.0)


class TestBenchCompile(CompileTestCase):
    """bench_compile.py's core on tiny models (main() only adds model loading and file output)."""

    prompts = [{"question_id": f"q{i}", "category": f"c{i % 2}", "inputs": p} for i, p in enumerate(Models.prompts)]

    def run_all(self, configs, drafts, max_cache_len=128):
        backend = COMPILE_CASES[0][0]
        saved = []
        results = bench_compile.run_all(
            configs, Models.target, drafts, 4, self.prompts, 12, 2, max_cache_len,
            compile_backend=backend, on_result=lambda r: saved.append(len(r)),
        )
        self.assertEqual(saved, list(range(1, len(results) + 1)))  # saved after every config
        return results

    def test_configs_agree(self):
        configs = ["eager-dynamic", "hf", "eager-static", "compile-default"]
        results = self.run_all(configs, [Models.drafts["perturbed"], None])
        self.assertEqual([(r["config"], r["speculative"]) for r in results],
                         [(c, s) for s in (True, False) for c in configs])
        for r in results:
            with self.subTest(config=r["config"], speculative=r["speculative"]):
                self.assertEqual(r["status"], "ok", r.get("error"))
                self.assertEqual(len(r["rows"]), len(self.prompts) * 2)
                self.assertEqual(r["vs_reference"]["match_rate"], 1.0)
                self.assertEqual(r["recompiles_in_measured_runs"], 0)
                self.assertEqual(r["graphs_compiled_in_warmup"], 0)
                self.assertIn("speedup_vs_hf", r)
                self.assertIn("speedup_vs_eager-dynamic", r)
                if r["speculative"]:
                    self.assertIn("alpha", r["summary"])
                if r["config"] != "compile-default":
                    self.assertEqual(r["graphs"], 0)
                elif r["speculative"]:
                    # 7 decode shapes; the perturbed draft shares the target's 1-token graph.
                    self.assertEqual(r["graphs"], 6)
                else:
                    self.assertEqual(r["graphs"], 1)
        spec = {r["config"]: r["summary"] for r in results if r["speculative"]}
        self.assertEqual(spec["hf"]["alpha"], spec["eager-dynamic"]["alpha"])
        self.assertEqual(spec["compile-default"]["tau"], spec["eager-dynamic"]["tau"])

    def test_failing_config_is_recorded(self):
        # 17-token prompt + 12 new tokens overflow a 20-token static cache; dynamic still runs.
        results = self.run_all(["eager-dynamic", "eager-static"], [Models.drafts["perturbed"]], max_cache_len=20)
        self.assertEqual(results[0]["status"], "ok")
        self.assertEqual(results[1]["status"], "failed")
        self.assertIn("exceeds the static cache", results[1]["error"])

    def test_cli(self):
        with mock.patch.object(sys, "argv", ["bench_compile.py", "--smoke"]):
            args = bench_compile.parse_args()
        self.assertEqual((args.per_category, args.max_new_tokens, args.runs), (1, 32, 1))
        self.assertEqual(args.configs, bench_compile.SMOKE_CONFIGS)
        with mock.patch.object(sys, "argv", ["bench_compile.py", "--configs", "compile-default"]):
            self.assertEqual(bench_compile.parse_args().configs, ["eager-dynamic", "compile-default"])
        with mock.patch.object(sys, "argv", ["bench_compile.py", "--configs", "turbo"]), \
             mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            bench_compile.parse_args()


# --------------------------------------------------------------------------- #
# BF16 and model loading (GPTQ)
# --------------------------------------------------------------------------- #
class TestBF16(unittest.TestCase):
    """--dtype bf16: the engine still reproduces HF in BF16."""

    @classmethod
    def setUpClass(cls):
        cls.target = copy.deepcopy(Models.target).to(torch.bfloat16)
        cls.draft = copy.deepcopy(Models.drafts["perturbed"]).to(torch.bfloat16)

    def test_matches_hf(self):
        for gamma in (3, 4):
            for i, inputs in enumerate(Models.prompts):
                ref, hf_rec = hf_rounds(self.target, self.draft, gamma, inputs, 30)
                greedy = hf_generate(self.target, None, 0, inputs, 30)
                for cache in ("dynamic", "static"):
                    with self.subTest(gamma=gamma, prompt=i, cache=cache):
                        dec = SpecDecoder(self.target, self.draft, gamma=gamma, cache=cache, max_cache_len=128)
                        out, rec = custom_rounds(dec, inputs, 30)
                        self.assertTrue(torch.equal(out, ref))
                        self.assertEqual([r["accepted"] for r in rec.rounds], [int(r["accepted"]) for r in hf_rec.rounds])
                        alone = SpecDecoder(self.target, None, cache=cache, max_cache_len=128).generate(**inputs, max_new_tokens=30)
                        self.assertTrue(torch.equal(alone, greedy))

    def test_compiled(self):
        torch.compiler.reset()
        backend, mode = COMPILE_CASES[0]
        dec = SpecDecoder(self.target, self.draft, gamma=3, cache="static", max_cache_len=128,
                          compile_mode=mode, compile_backend=backend, fullgraph=True)
        dec.precompile()
        try:
            with torch.compiler.set_stance("fail_on_recompile"):
                for inputs in Models.prompts:
                    out = dec.generate(**inputs, max_new_tokens=30)
                    self.assertTrue(torch.equal(out, hf_generate(self.target, self.draft, 3, inputs, 30)))
        finally:
            torch.compiler.reset()


class MarlinLinear(torch.nn.Module):
    """Stand-in for gptqmodel's Marlin layer (only its class name is checked)."""


class TestLoadModel(unittest.TestCase):
    """baseline.load_model: GPTQ directories go to gptqmodel with the Marlin backend."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.gptq_dir = Path(self.tmp.name) / "Llama-3.1-8B-Instruct-GPTQ-4bit-1"
        self.gptq_dir.mkdir()
        (self.gptq_dir / "gptq_manifest.json").write_text(json.dumps({"bits": 4}))

    def tearDown(self):
        self.tmp.cleanup()

    def fake_gptqmodel(self, kernel_cls):
        """A gptqmodel module whose GPTQModel.load records its call and returns a tiny model."""
        model = copy.deepcopy(Models.drafts["random"])
        model.model.layers[0].self_attn.q_proj = kernel_cls()
        calls = []

        def load(path, **kwargs):
            calls.append((path, kwargs))
            return types.SimpleNamespace(model=model)

        module = types.SimpleNamespace(
            BACKEND=types.SimpleNamespace(MARLIN="marlin"),
            GPTQModel=types.SimpleNamespace(load=load),
        )
        return module, model, calls

    def test_detects_checkpoint(self):
        self.assertTrue(baseline.is_gptq_checkpoint(str(self.gptq_dir)))
        self.assertFalse(baseline.is_gptq_checkpoint("meta-llama/Llama-3.1-8B-Instruct"))
        self.assertFalse(baseline.is_gptq_checkpoint(None))
        self.assertEqual(baseline.precision_label(str(self.gptq_dir), torch.bfloat16), "gptq-w4a16")
        self.assertEqual(baseline.precision_label("meta-llama/Llama-3.2-1B-Instruct", torch.bfloat16), "bf16")
        self.assertEqual(baseline.precision_label("meta-llama/Llama-3.2-1B-Instruct"), "fp16")
        self.assertEqual(baseline.model_size(str(self.gptq_dir)), "8B")

    def test_gptq_uses_marlin_and_dtype(self):
        module, model, calls = self.fake_gptqmodel(MarlinLinear)
        with mock.patch.dict(sys.modules, {"gptqmodel": module}), mock.patch("sys.stdout"):
            loaded = baseline.load_model(str(self.gptq_dir), torch.device("cuda", 0), torch.bfloat16)
        self.assertIs(loaded, model)
        self.assertFalse(loaded.training)
        self.assertEqual(calls, [(str(self.gptq_dir), {"device": "cuda:0", "backend": "marlin", "dtype": torch.bfloat16})])
        self.assertEqual(baseline.linear_kernel(loaded), "MarlinLinear")

    def test_gptq_rejects_other_kernels(self):
        module, _, _ = self.fake_gptqmodel(torch.nn.Identity)
        with mock.patch.dict(sys.modules, {"gptqmodel": module}), mock.patch("sys.stdout"), \
             self.assertRaisesRegex(RuntimeError, "Expected a Marlin kernel"):
            baseline.load_model(str(self.gptq_dir), torch.device("cuda", 0), torch.bfloat16)

    def test_hf_model_gets_dtype(self):
        fake = mock.MagicMock()
        with mock.patch.object(baseline.AutoModelForCausalLM, "from_pretrained", return_value=fake) as fp:
            baseline.load_model("meta-llama/Llama-3.2-1B-Instruct", torch.device("cpu"), torch.bfloat16)
        fp.assert_called_once_with("meta-llama/Llama-3.2-1B-Instruct", dtype=torch.bfloat16)
        fake.to.assert_called_once_with(torch.device("cpu"))


# --------------------------------------------------------------------------- #
# baseline.py arguments
# --------------------------------------------------------------------------- #
class TestBaselineArgs(unittest.TestCase):
    def parse(self, *argv):
        with mock.patch.object(sys, "argv", ["baseline.py", *argv]):
            return parse_args()

    def test_defaults_keep_hf(self):
        args = self.parse()
        self.assertEqual((args.engine, args.cache), ("hf", "dynamic"))

    def test_custom_static(self):
        args = self.parse("--engine", "custom", "--cache", "static", "--max-cache-len", "4096")
        self.assertEqual((args.engine, args.cache, args.max_cache_len), ("custom", "static", 4096))

    def test_compile_flag(self):
        args = self.parse("--engine", "custom", "--cache", "static", "--compile", "reduce-overhead")
        self.assertEqual(args.compile, "reduce-overhead")
        for argv in (("--compile", "default"), ("--engine", "custom", "--compile", "default")):
            with self.subTest(argv=argv), mock.patch("sys.stderr"), self.assertRaises(SystemExit):
                self.parse(*argv)

    def test_dtype(self):
        self.assertEqual(self.parse().dtype, "fp16")
        self.assertEqual(self.parse("--dtype", "bf16").dtype, "bf16")
        with mock.patch.object(sys, "argv", ["bench_compile.py", "--dtype", "bf16"]):
            self.assertEqual(bench_compile.parse_args().dtype, "bf16")
        with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            self.parse("--dtype", "fp8")

    def test_hf_rejects_static(self):
        with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            self.parse("--engine", "hf", "--cache", "static")


if __name__ == "__main__":
    unittest.main()
