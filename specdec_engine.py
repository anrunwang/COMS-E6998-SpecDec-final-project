"""Speculative decoding loop equivalent to HF assisted generation (greedy, batch 1).

SpecDecoder.generate() is a drop-in for `model.generate(**inputs, assistant_model=draft,
max_new_tokens=..., do_sample=False, streamer=...)` in transformers 5.13: same arguments,
same return value (prompt + new tokens as one LongTensor), same streamer calls and the
same tokens. Unlike HF it accepts a StaticCache, can torch.compile the decode steps
(CUDA graphs with mode="reduce-overhead"), and records per-round timings itself (no
monkeypatching). It only calls `model(input_ids, past_key_values, logits_to_keep)` and
reads `model.config`, so quantized HF models (GPTQ, TorchAO) should work unchanged
(untested). Tested in FP32 on CPU (test_specdec_engine.py); FP16 runs on the GPU are
checked with baseline.py and bench_compile.py.

Relies on transformers 5.13 internals (pinned in requirements.txt): StaticCache layers'
`cumulative_length` (see rollback).

Each round reproduces transformers' _assisted_decoding / AssistedCandidateGenerator:
  1. Draft k = min(gamma, max_length - L - 1) tokens greedily (L = tokens so far). The
     draft cache is rolled back to L - 2 and fed the last 2 tokens, then 1 token per step
     (round 1: the whole prompt). HF stops the draft at EOS with a host sync per token;
     here all k are drafted on device and cut after the first EOS with one host read.
  2. Verify: one target pass on [last token, c_1..c_k] (round 1: prompt + candidates, so
     the target has no separate prefill), logits for the last k + 1 positions, argmax.
  3. Accept the longest matching prefix n (minus 1 if the candidates end in EOS and all
     match), append the target's n + 1 tokens, roll the target cache back to L' - 1.

With draft=None, generate() is plain greedy decoding with the same caches.

Compilation (compile_mode, static cache only): prefill-shaped passes (the draft's prompt
prefill, the target's round-1 pass on prompt + candidates, greedy prefill) run eagerly;
every decode pass goes through torch.compile(model.forward, dynamic=False), so each input
length gets its own static graph: draft 1 and 2 tokens, target 1..gamma+1 tokens (a draft
with the target's architecture shares the target's graph for equal shapes). The models
themselves are never modified. precompile() builds all of these graphs up front so
no compilation lands in timed runs.
"""

import contextlib
import time

import torch
from transformers import DynamicCache, StaticCache

import specdec_metrics as sm

CACHE_KINDS = ("dynamic", "static")
COMPILE_MODES = ("default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs")
CUDAGRAPH_MODES = ("reduce-overhead", "max-autotune")


# --------------------------------------------------------------------------- #
# Caches
# --------------------------------------------------------------------------- #
def make_cache(model, kind, max_cache_len=None):
    if kind == "dynamic":
        return DynamicCache(config=model.config)
    if kind == "static":
        if not max_cache_len:
            raise ValueError("A static cache needs max_cache_len.")
        return StaticCache(config=model.config, max_cache_len=max_cache_len)
    raise ValueError(f"Unknown cache kind {kind!r}; expected one of {CACHE_KINDS}.")


def cache_length(cache):
    """Tokens currently held by the cache (an int)."""
    return int(cache.get_seq_length())


def rollback(cache, length):
    """Keep only the first `length` cached tokens.

    DynamicCache drops the rest. StaticCache (transformers 5.13) writes at each layer's
    `cumulative_length` and derives positions and the causal mask from it, so moving that
    counter back is enough: entries past it are masked and later overwritten. It is
    changed in place, so the buffers keep their addresses (needed for CUDA graphs).
    """
    if isinstance(cache, StaticCache):
        for layer in cache.layers:
            layer.cumulative_length.fill_(length)
    else:
        cache.crop(length)


# --------------------------------------------------------------------------- #
# Phase markers: torch.profiler ranges always, NVTX when asked for (CUDA only)
# --------------------------------------------------------------------------- #
@contextlib.contextmanager
def _phase(name, nvtx):
    use_nvtx = nvtx and torch.cuda.is_available()
    if use_nvtx:
        torch.cuda.nvtx.range_push(name)
    try:
        with torch.profiler.record_function(name):
            yield
    finally:
        if use_nvtx:
            torch.cuda.nvtx.range_pop()


class EngineRecorder(contextlib.AbstractContextManager):
    """Per-round stats for one SpecDecoder.generate() call.

    Same interface as specdec_metrics.SpecDecRecorder: wrap the generate() call in
    `with recorder:` and read summarize(generated_tokens) afterwards. Rounds use the same
    fields and boundaries (a round ends where the next begins; the last one when
    generate() returns), so the summaries are directly comparable.
    """

    def __init__(self, decoder, nvtx=False):
        self.decoder = decoder
        self.nvtx = nvtx
        self.rounds = []

    def __enter__(self):
        self.rounds = []
        self.decoder._recorder = self
        return self

    def __exit__(self, *exc):
        self.close_last_round(sm._event())
        self.decoder._recorder = None
        return False

    def close_last_round(self, end_event):
        if self.rounds and "end" not in self.rounds[-1]:
            self.rounds[-1]["end"] = end_event

    def summarize(self, generated_tokens):
        return sm.summarize_rounds(self.rounds, generated_tokens)


# --------------------------------------------------------------------------- #
# Decoder
# --------------------------------------------------------------------------- #
class SpecDecoder:
    """Greedy speculative decoding (draft -> target), or plain greedy with draft=None.

    cache: "dynamic" (a new DynamicCache per request, as HF does) or "static" (one
    StaticCache per role of max_cache_len tokens, allocated on first use and reused:
    each request only resets its length, so no allocation lands in timed regions).

    compile_mode: None (eager) or a torch.compile mode from COMPILE_MODES; needs
    cache="static" (a growing DynamicCache changes shape every step). compile_backend is
    passed to torch.compile; `mode` only applies to "inductor" (tests use "aot_eager" on
    CPU). fullgraph=True makes any graph break an error.
    """

    def __init__(
        self,
        target,
        draft=None,
        gamma=4,
        cache="dynamic",
        max_cache_len=None,
        compile_mode=None,
        compile_backend="inductor",
        fullgraph=False,
    ):
        if cache not in CACHE_KINDS:
            raise ValueError(f"Unknown cache kind {cache!r}; expected one of {CACHE_KINDS}.")
        if cache == "static" and not max_cache_len:
            raise ValueError("cache='static' needs max_cache_len.")
        if draft is not None and gamma < 1:
            raise ValueError("gamma must be at least 1.")
        if compile_mode is not None:
            if compile_mode not in COMPILE_MODES:
                raise ValueError(f"Unknown compile_mode {compile_mode!r}; expected one of {COMPILE_MODES}.")
            if cache != "static":
                raise ValueError("compile_mode needs cache='static'.")
        self.target = target
        self.draft = draft
        self.gamma = gamma
        self.cache_kind = cache
        self.max_cache_len = max_cache_len
        self._static = {}  # role ("target" / "draft") -> StaticCache; a role, not a model, so draft == target works
        self._recorder = None
        # Caches of the last generate() call, for inspection (tests, debugging).
        self.target_cache = None
        self.draft_cache = None

        self.compile_mode = compile_mode
        self._compiled = {}
        self._mark_cudagraph_step = compile_mode in CUDAGRAPH_MODES and compile_backend == "inductor"
        if compile_mode is not None:
            # Draft and target share one forward() code object, and each decode length is
            # its own graph (up to gamma + 3), more than dynamo's default limit of 8.
            torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 64)
            kwargs = {"backend": compile_backend, "fullgraph": fullgraph, "dynamic": False}
            if compile_backend == "inductor":
                kwargs["mode"] = compile_mode
            # Private compiled callables: the models stay eager for anyone else.
            self._compiled["target"] = torch.compile(target.forward, **kwargs)
            if draft is not None:
                self._compiled["draft"] = torch.compile(draft.forward, **kwargs)

    def recorder(self, nvtx=False):
        return EngineRecorder(self, nvtx=nvtx)

    # ----------------------------------------------------------------------- #
    def _fresh_cache(self, role):
        model = self.target if role == "target" else self.draft
        if self.cache_kind == "dynamic":
            return make_cache(model, "dynamic")
        cache = self._static.get(role)
        if cache is None:
            cache = self._static[role] = make_cache(model, "static", self.max_cache_len)
        rollback(cache, 0)
        return cache

    def _eos_ids(self, eos_token_id):
        if eos_token_id is None:
            eos_token_id = self.target.generation_config.eos_token_id
        if eos_token_id is None:
            return set()
        if isinstance(eos_token_id, torch.Tensor):
            eos_token_id = eos_token_id.tolist()
        return {int(eos_token_id)} if isinstance(eos_token_id, int) else {int(e) for e in eos_token_id}

    def _greedy(self, role, input_ids, cache, logits_to_keep, decode=True):
        """One forward pass of `role`'s model; argmax token ids at the last logits_to_keep positions.

        decode=True uses the compiled forward when compiling; prefill passes stay eager.
        argmax runs outside the graph, so no CUDA-graph-owned output outlives the next replay.
        """
        compiled = self._compiled.get(role) if decode else None
        if compiled is not None:
            if self._mark_cudagraph_step:
                torch.compiler.cudagraph_mark_step_begin()
            # Graphs are specialized on strides too; a slice like output[:, -2:] keeps the
            # parent's row stride (growing every round), and .contiguous() leaves it as is.
            input_ids = input_ids.clone(memory_format=torch.contiguous_format)
            forward = compiled
        else:
            forward = self.target if role == "target" else self.draft
        logits = forward(input_ids=input_ids, past_key_values=cache, use_cache=True, logits_to_keep=logits_to_keep).logits
        return logits.argmax(dim=-1)

    def decode_shapes(self):
        """(role, input length) of every compiled decode pass."""
        if self.draft is None:
            return [("target", 1)]
        return [("draft", 1), ("draft", 2)] + [("target", n) for n in range(1, self.gamma + 2)]

    @torch.inference_mode()
    def precompile(self, repeats=3):
        """Compile (and for CUDA-graph modes, record) every decode shape now; returns seconds.

        Runs under inference_mode like generate(), since dynamo guards on it. Each shape runs
        `repeats` times (CUDA graph trees warm up before recording) on the static caches,
        which are left empty afterwards. No-op without compile_mode.
        """
        if self.compile_mode is None:
            return 0.0
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        device = self.target.device
        prefix = 4
        for role in ("target", "draft") if self.draft is not None else ("target",):
            cache = self._fresh_cache(role)
            # Eager prefill: allocates the static cache (outside any graph) and gives the
            # decode passes a few cached positions to attend to.
            self._greedy(role, torch.zeros((1, prefix), dtype=torch.long, device=device), cache, 1, decode=False)
            for shape_role, n in self.decode_shapes():
                if shape_role != role:
                    continue
                ids = torch.zeros((1, n), dtype=torch.long, device=device)
                keep = n if role == "target" else 1
                for _ in range(repeats):
                    rollback(cache, prefix)
                    self._greedy(role, ids, cache, keep)
            rollback(cache, 0)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return time.perf_counter() - start

    # ----------------------------------------------------------------------- #
    @torch.inference_mode()
    def generate(
        self,
        input_ids,
        attention_mask=None,
        max_new_tokens=None,
        do_sample=False,
        pad_token_id=None,
        streamer=None,
        eos_token_id=None,
        assistant_model=None,
    ):
        """Same call and result as HF generate() for greedy batch-1 decoding.

        Returns a LongTensor [1, prompt_len + new_tokens] (prompt included). The streamer
        gets the prompt, then each accepted burst, then end(), as in HF. pad_token_id is
        accepted for call compatibility (batch 1 never pads). assistant_model, if given,
        must be the decoder's own draft.
        """
        if do_sample:
            raise NotImplementedError("SpecDecoder implements greedy decoding only (do_sample=False).")
        if input_ids.dim() != 2 or input_ids.shape[0] != 1:
            raise ValueError("SpecDecoder supports batch size 1 only.")
        if attention_mask is not None and not bool(attention_mask.all()):
            raise ValueError("SpecDecoder does not support padded inputs (attention_mask must be all ones).")
        if assistant_model is not None and assistant_model is not self.draft:
            raise ValueError("assistant_model differs from the SpecDecoder's draft model.")
        if max_new_tokens is None:
            raise ValueError("max_new_tokens is required.")

        prompt_len = input_ids.shape[1]
        max_length = prompt_len + max_new_tokens
        if self.cache_kind == "static" and max_length > self.max_cache_len:
            raise ValueError(
                f"prompt ({prompt_len}) + max_new_tokens ({max_new_tokens}) = {max_length} tokens "
                f"exceeds the static cache ({self.max_cache_len}); raise max_cache_len."
            )
        eos = self._eos_ids(eos_token_id)

        if streamer is not None:
            streamer.put(input_ids.cpu())
        if self.draft is None:
            output = self._greedy_loop(input_ids, max_length, eos, streamer)
        else:
            output = self._speculative_loop(input_ids, max_length, eos, streamer)
        if streamer is not None:
            streamer.end()
        return output

    # ----------------------------------------------------------------------- #
    def _greedy_loop(self, input_ids, max_length, eos, streamer):
        cache = self.target_cache = self._fresh_cache("target")
        self.draft_cache = None
        output = input_ids
        step_input = input_ids
        while True:
            next_token = self._greedy("target", step_input, cache, 1, decode=step_input is not input_ids)[:, -1:]
            output = torch.cat((output, next_token), dim=-1)
            token = int(next_token)  # host sync, as in HF (stopping check)
            if streamer is not None:
                streamer.put(next_token[:, 0].cpu())  # shape [batch], as HF's greedy loop
            if token in eos or output.shape[1] >= max_length:
                return output
            step_input = next_token

    def _speculative_loop(self, input_ids, max_length, eos, streamer):
        target_cache = self.target_cache = self._fresh_cache("target")
        draft_cache = self.draft_cache = self._fresh_cache("draft")
        rec = self._recorder
        nvtx = rec is not None and rec.nvtx
        output = input_ids
        first_round = True
        # Cache lengths are tracked on the host: reading a StaticCache's length would sync.

        while True:
            cur_len = output.shape[1]
            k = min(self.gamma, max_length - cur_len - 1)

            if rec is not None:
                start = sm._event()
                rec.close_last_round(start)

            # 1. Draft k candidates.
            with _phase("draft", nvtx):
                if k > 0:
                    if first_round:
                        step_input = output  # round 1: draft prefill
                    else:
                        rollback(draft_cache, cur_len - 2)
                        step_input = output[:, -2:]
                    drafted = []
                    for i in range(k):
                        decode = not (first_round and i == 0)
                        step_input = self._greedy("draft", step_input, draft_cache, 1, decode=decode)[:, -1:]
                        drafted.append(step_input)
                    candidates = torch.cat(drafted, dim=-1)
                    cand_list = candidates[0].tolist()  # one host read per round
                    for i, token in enumerate(cand_list):
                        if token in eos:  # HF's draft stops at EOS
                            candidates = candidates[:, : i + 1]
                            cand_list = cand_list[: i + 1]
                            break
                else:
                    candidates = output[:, :0]
                    cand_list = []
            proposed = len(cand_list)

            if rec is not None:
                draft_end = sm._event()

            # 2. Verify: target pass on the uncached tokens + candidates.
            with _phase("verify", nvtx):
                if rec is not None:
                    verify_start = sm._event()
                cached = 0 if first_round else cur_len - 1
                verify_input = torch.cat((output[:, cached:], candidates), dim=-1)
                selected = self._greedy("target", verify_input, target_cache, proposed + 1, decode=not first_round)
                if rec is not None:
                    verify_end = sm._event()

            # 3. Accept the matching prefix plus the target's next token.
            with _phase("accept", nvtx):
                selected_list = selected[0].tolist()  # host sync, as in HF
                n = 0
                while n < proposed and cand_list[n] == selected_list[n]:
                    n += 1
                if n == proposed and proposed > 0 and cand_list[-1] in eos:
                    n -= 1  # never accept past an EOS candidate (HF: is_done_candidate)
                valid = selected[:, : n + 1]
                output = torch.cat((output, valid), dim=-1)
                if streamer is not None:
                    streamer.put(valid.cpu())
                rollback(target_cache, output.shape[1] - 1)
                first_round = False

            if rec is not None:
                rec.rounds.append({
                    "start": start,
                    "draft_end": draft_end,
                    "verify_start": verify_start,
                    "verify_end": verify_end,
                    "proposed": proposed,
                    "accepted": n,
                })

            if selected_list[n] in eos or output.shape[1] >= max_length:
                return output
