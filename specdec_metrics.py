"""Shared measurement helpers for the speculative decoding baselines (R0-R2).

- TokenTimingStreamer: timestamps the first token burst from generate() (HF or
  specdec_engine.SpecDecoder; TTFT, TPOT).
- SpecDecRecorder: per-round acceptance counts and CUDA-event timings for HF
  assisted generation (draft / verify / overhead), plus NVTX ranges for Nsight.
  specdec_engine.EngineRecorder records the same rounds for our own loop;
  summarize_rounds() turns either into per-request stats.
- Byte-count helpers for achieved memory bandwidth.
- Aggregation helpers (mean / median / p95, per category).
"""

import contextlib
import math
import time

import numpy as np
import torch
from transformers.generation.candidate_generator import AssistedCandidateGenerator
from transformers.generation.streamers import BaseStreamer

A6000_PEAK_BW_GBPS = 768.0


# --------------------------------------------------------------------------- #
# Token timing (TTFT / TPOT)
# --------------------------------------------------------------------------- #
class TokenTimingStreamer(BaseStreamer):
    """Records when the first burst of new tokens leaves generate(), and its size.

    generate() first puts the prompt, then each new token (plain decoding) or each
    accepted burst of up to gamma + 1 tokens (assisted decoding). Every put follows
    a .cpu() copy, so the GPU work for that burst is finished when the timestamp
    is taken.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self._prompt_seen = False
        self.first_time = None
        self.first_burst = 0

    def put(self, value):
        if not self._prompt_seen:
            self._prompt_seen = True
        elif self.first_time is None:
            self.first_time = time.perf_counter()
            self.first_burst = int(value.numel())

    def end(self):
        pass


def ttft_tpot(start, end, streamer, generated_tokens):
    """TTFT = time to the first burst; TPOT = (E2E - TTFT) / (N - first burst).

    The first burst is 1 token in plain decoding (so TPOT = (E2E - TTFT) / (N - 1))
    and up to gamma + 1 tokens in speculative decoding, so the time after TTFT is
    divided by the tokens produced in that time.
    """
    if streamer.first_time is None:
        return end - start, float("nan")
    ttft = streamer.first_time - start
    rest = generated_tokens - streamer.first_burst
    tpot = (end - start - ttft) / rest if rest > 0 else float("nan")
    return ttft, tpot


# --------------------------------------------------------------------------- #
# Speculative decoding round recorder
# --------------------------------------------------------------------------- #
class _HostEvent:
    """CPU stand-in for torch.cuda.Event (same elapsed_time API, in ms)."""

    def __init__(self):
        self.time = time.perf_counter()

    def elapsed_time(self, end):
        return (end.time - self.time) * 1e3


def _event():
    """A recorded timing event: a CUDA event on GPU (no host sync), else a host timestamp."""
    if not torch.cuda.is_available():
        return _HostEvent()
    e = torch.cuda.Event(enable_timing=True)
    e.record()
    return e


def _nvtx_push(name):
    if torch.cuda.is_available():
        torch.cuda.nvtx.range_push(name)


def _nvtx_pop():
    if torch.cuda.is_available():
        torch.cuda.nvtx.range_pop()


class SpecDecRecorder(contextlib.AbstractContextManager):
    """Collects per-round stats from HF assisted generation for one generate() call.

    Patches AssistedCandidateGenerator.get_candidates (draft phase) and
    update_candidate_strategy (end of round, receives the accepted count), and
    hooks the target model's forward (verify phase). Timings use CUDA events on GPU
    (host timestamps on CPU), so no extra host syncs are added. Read results with
    summarize() after the generate() call returns (it synchronizes once).

    A round runs from one draft start to the next (the last round ends when
    generate() returns), so overhead = round - draft - verify includes HF's
    accept/reject, cache bookkeeping, stopping checks and host syncs.
    Round 1 also contains both models' prefill, so it is reported separately.
    """

    def __init__(self, target_model, nvtx=False):
        for name in ("get_candidates", "update_candidate_strategy"):
            if not hasattr(AssistedCandidateGenerator, name):
                raise RuntimeError(
                    f"transformers' AssistedCandidateGenerator has no '{name}'; "
                    "SpecDecRecorder needs updating for this transformers version."
                )
        self.target_model = target_model
        self.nvtx = nvtx
        self.rounds = []
        self._cur = None

    def __enter__(self):
        rec = self
        cls = AssistedCandidateGenerator
        self._orig_get = cls.get_candidates
        self._orig_update = cls.update_candidate_strategy

        def get_candidates(gen, input_ids, **kwargs):
            if rec.nvtx:
                _nvtx_push("draft")
            start = _event()
            # A round ends where the next begins, so the bookkeeping HF does after
            # update_candidate_strategy (kwargs update, stopping checks, host syncs)
            # lands in that round's overhead.
            rec._close_last_round(start)
            out = rec._orig_get(gen, input_ids, **kwargs)
            draft_end = _event()
            if rec.nvtx:
                _nvtx_pop()
            rec._cur = {
                "start": start,
                "draft_end": draft_end,
                "proposed": int(out[0].shape[-1] - input_ids.shape[-1]),
            }
            return out

        def update_candidate_strategy(gen, input_ids, scores, num_matches):
            cur = rec._cur
            if cur is not None:
                cur["accepted"] = num_matches  # tensor or int; converted in summarize()
                rec.rounds.append(cur)
                rec._cur = None
            return rec._orig_update(gen, input_ids, scores, num_matches)

        def pre_hook(module, args):
            if rec._cur is not None:
                if rec.nvtx:
                    _nvtx_push("verify")
                rec._cur["verify_start"] = _event()

        def post_hook(module, args, output):
            if rec._cur is not None and "verify_start" in rec._cur:
                rec._cur["verify_end"] = _event()
                if rec.nvtx:
                    _nvtx_pop()

        cls.get_candidates = get_candidates
        cls.update_candidate_strategy = update_candidate_strategy
        self._hooks = [
            self.target_model.register_forward_pre_hook(pre_hook),
            self.target_model.register_forward_hook(post_hook),
        ]
        return self

    def _close_last_round(self, end_event):
        if self.rounds and "end" not in self.rounds[-1]:
            self.rounds[-1]["end"] = end_event

    def __exit__(self, *exc):
        # The last round ends when generate() returns.
        self._close_last_round(_event())
        AssistedCandidateGenerator.get_candidates = self._orig_get
        AssistedCandidateGenerator.update_candidate_strategy = self._orig_update
        for h in self._hooks:
            h.remove()
        return False

    def summarize(self, generated_tokens):
        """Per-request acceptance and timing stats (milliseconds)."""
        if not self.rounds:
            raise RuntimeError(
                "No speculative rounds were recorded: generate() did not use "
                "AssistedCandidateGenerator (check that assistant_model was passed)."
            )
        return summarize_rounds(self.rounds, generated_tokens)


def summarize_rounds(rounds, generated_tokens):
    """Per-request acceptance and timing stats (milliseconds) from recorded rounds.

    Each round is a dict with timing events start, draft_end, verify_start, verify_end,
    end and the counts proposed, accepted. Synchronizes once (CUDA) to read the events.
    """
    if not rounds:
        raise RuntimeError("No speculative rounds were recorded.")
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    proposed = [r["proposed"] for r in rounds]
    accepted = [int(r["accepted"]) for r in rounds]
    round_ms = [r["start"].elapsed_time(r["end"]) for r in rounds]
    draft_ms = [r["start"].elapsed_time(r["draft_end"]) for r in rounds]
    verify_ms = [r["verify_start"].elapsed_time(r["verify_end"]) for r in rounds]
    overhead_ms = [t - d - v for t, d, v in zip(round_ms, draft_ms, verify_ms)]

    steady = slice(1, None)  # round 1 includes both prefills
    n_steady = len(rounds) - 1
    steady_proposed = sum(proposed[steady])

    def steady_mean(xs):
        return float(np.mean(xs[steady])) if n_steady > 0 else float("nan")

    draft_per_token = (sum(draft_ms[steady]) / steady_proposed) if steady_proposed else float("nan")
    verify_per_round = steady_mean(verify_ms)
    return {
        "rounds": len(rounds),
        "proposed_tokens": sum(proposed),
        "accepted_tokens": sum(accepted),
        "alpha": sum(accepted) / sum(proposed) if sum(proposed) else float("nan"),
        "tau": generated_tokens / len(rounds),
        "first_round_ms": round_ms[0],
        "round_ms": steady_mean(round_ms),
        "draft_ms_per_round": steady_mean(draft_ms),
        "verify_ms_per_round": verify_per_round,
        "overhead_ms_per_round": steady_mean(overhead_ms),
        "draft_ms_per_token": draft_per_token,
        # In-run cost ratio: one draft step vs one verify pass (gamma+1 tokens).
        # The outline's c uses R1 and R0 step times; this is the in-run proxy.
        "c_inrun": draft_per_token / verify_per_round if verify_per_round else float("nan"),
        "accepted_per_round": accepted,
    }


# --------------------------------------------------------------------------- #
# Bytes read per decode step (achieved bandwidth)
# --------------------------------------------------------------------------- #
def weight_bytes_per_step(model):
    """Bytes of weights read by one decode step.

    All parameters, except an untied input embedding table, which is only
    gathered one row per token. A tied embedding is the LM head, read in full.
    """
    total = sum(p.numel() * p.element_size() for p in model.parameters())
    emb = model.get_input_embeddings().weight
    out = model.get_output_embeddings()
    tied = out is not None and out.weight.data_ptr() == emb.data_ptr()
    if not tied:
        total -= emb.numel() * emb.element_size()
    return total


def kv_bytes_per_token(model):
    """K and V bytes per cached token across all layers."""
    cfg = model.config
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    kv_heads = getattr(cfg, "num_key_value_heads", None) or cfg.num_attention_heads
    return 2 * cfg.num_hidden_layers * kv_heads * head_dim * model.dtype.itemsize


def achieved_bandwidth_gbps(weight_bytes, kv_per_token, prompt_tokens, generated_tokens, tpot_s):
    """(weights + KV at mean decode context) / TPOT, in GB/s."""
    if not tpot_s or tpot_s != tpot_s:  # 0 or NaN
        return float("nan")
    mean_context = prompt_tokens + generated_tokens / 2
    return (weight_bytes + kv_per_token * mean_context) / tpot_s / 1e9


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #
def _finite(values):
    return [float(v) for v in values if v is not None and v == v]


def describe(values, prefix):
    """mean / median / p95 of a metric, NaNs dropped."""
    vals = _finite(values)
    if not vals:
        return {f"mean_{prefix}": None, f"median_{prefix}": None, f"p95_{prefix}": None}
    return {
        f"mean_{prefix}": float(np.mean(vals)),
        f"median_{prefix}": float(np.median(vals)),
        f"p95_{prefix}": float(np.percentile(vals, 95)),
    }


def mean_of(rows, key):
    vals = _finite(row.get(key) for row in rows)
    return float(np.mean(vals)) if vals else None


def aggregate(rows):
    """Summary metrics for a list of per-generation rows (overall or one category)."""
    out = {
        "num_prompts": len({row["question_id"] for row in rows}),
        "num_generations": len(rows),
    }
    for key in ("latency_s", "ttft_s", "tpot_s"):
        out.update(describe([row[key] for row in rows], key))
    for key in ("tokens_per_sec", "peak_memory_gib", "prompt_tokens", "generated_tokens", "achieved_bw_gbps"):
        out[f"mean_{key}"] = mean_of(rows, key)
    out["max_peak_memory_gib"] = max(row["peak_memory_gib"] for row in rows)
    if out["mean_achieved_bw_gbps"] is not None:
        out["bw_fraction_of_peak"] = out["mean_achieved_bw_gbps"] / A6000_PEAK_BW_GBPS

    spec = [row for row in rows if "rounds" in row]
    if spec:
        proposed = sum(row["proposed_tokens"] for row in spec)
        accepted = sum(row["accepted_tokens"] for row in spec)
        out["alpha"] = accepted / proposed if proposed else None  # pooled over tokens
        out["tau"] = sum(row["generated_tokens"] for row in spec) / sum(row["rounds"] for row in spec)
        out["mean_alpha_per_request"] = mean_of(spec, "alpha")
        for key in (
            "rounds",
            "first_round_ms",
            "round_ms",
            "draft_ms_per_round",
            "verify_ms_per_round",
            "overhead_ms_per_round",
            "draft_ms_per_token",
            "c_inrun",
        ):
            out[f"mean_{key}"] = mean_of(spec, key)
    return out


def json_safe(obj):
    """Replace NaN and inf with None (null) at any depth, so the file is standard JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    return obj


def aggregate_by_category(rows):
    return {
        category: aggregate([row for row in rows if row["category"] == category])
        for category in sorted({row["category"] for row in rows})
    }
