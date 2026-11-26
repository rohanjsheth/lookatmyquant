"""Streaming serial and DSpark block-8/tree/N-gram speculative decoding for packed Inkling-2-Mini on Apple Silicon."""
from __future__ import annotations

import math
import statistics
import time
from typing import Any, Iterator, Sequence

import mlx.core as mx
import numpy as np

from .dflash2 import DYNAMIC_TREE_WIDTHS
from .drafter import TREE_TOPOLOGIES, DSparkDrafterMLX
from .fast_kernels import make_tree_spec
from .model import Inkling2LoopPackedMLX, Inkling2MLXModel, logits_to_probs, softcap


def _unwrap_model(model: Inkling2LoopPackedMLX | Inkling2MLXModel) -> Inkling2LoopPackedMLX:
    return model.inner if isinstance(model, Inkling2MLXModel) else model


# One-pass prefill on Inkling-2-Mini 5.4 GB uses about 0.6 GB of temporary
# memory per thousand tokens. Use a conservative estimate and leave room for
# other allocations when comparing against MLX's recommended working-set size.
PREFILL_CHUNK = -1
_PREFILL_BYTES_PER_TOKEN = 700_000
_PREFILL_RESERVE_BYTES = 3_000_000_000
_PREFILL_DEFAULT_STEP = 2048

TOK_MSG_MODEL = 200001
TOK_CONTENT_TEXT = 200004
TOK_CONTENT_THINK = 200008
TOK_END_MSG = 200010
THINK_BREAK_TOKENS = (198, 68014, 13)
FORCED_THINK_EXIT = (TOK_END_MSG, TOK_MSG_MODEL, TOK_CONTENT_TEXT)


class _ThinkCapState:
    """Deterministic `<|content_thinking|>` budget tracker shared by `stream_serial` and `stream_dspark`."""

    __slots__ = ("cap", "soft_start", "in_thinking", "count", "capped")

    def __init__(self, max_thinking_tokens: int):
        if max_thinking_tokens < 0:
            raise ValueError(f"max_thinking_tokens must be >= 0 or None, got {max_thinking_tokens}")
        self.cap = int(max_thinking_tokens)
        grace = min(24, self.cap // 4)
        self.soft_start = self.cap - grace
        self.in_thinking = False
        self.count = 0
        self.capped = False

    def in_check_zone(self) -> bool:
        if self.capped:
            return False
        if self.cap == 0:
            return True
        return self.in_thinking and (self.count + 1 >= self.soft_start)

    def step(self, tok: int, eos: set[int]) -> bool:
        if self.capped or tok in eos:
            self.in_thinking = False
            return False
        if tok == TOK_CONTENT_THINK and not self.in_thinking:
            self.in_thinking = True
            self.count = 0
            if self.cap == 0:
                self.in_thinking = False
                self.capped = True
                return True
            return False
        if self.in_thinking:
            if tok in (TOK_END_MSG, TOK_CONTENT_TEXT):
                self.in_thinking = False
                return False
            self.count += 1
            if self.count >= self.cap or (self.count >= self.soft_start and tok in THINK_BREAK_TOKENS):
                self.in_thinking = False
                self.capped = True
                return True
        return False


def _prefill_step(length: int, chunk: int | None) -> int:
    if chunk is None or chunk == 0:
        return length
    if chunk > 0:
        return chunk
    if chunk != PREFILL_CHUNK:
        raise ValueError("prefill_chunk must be -1 (automatic), 0, None, or a positive integer")
    if length <= _PREFILL_DEFAULT_STEP:
        return length
    budget = mx.device_info().get("max_recommended_working_set_size", 0)
    if not budget:
        return _PREFILL_DEFAULT_STEP
    available = max(0, budget - mx.get_active_memory() - _PREFILL_RESERVE_BYTES)
    if length * _PREFILL_BYTES_PER_TOKEN <= available:
        return length
    return min(_PREFILL_DEFAULT_STEP, max(256, available // _PREFILL_BYTES_PER_TOKEN))


def _chunk_inputs_embeds(
    m: Inkling2LoopPackedMLX,
    chunk_ids: Sequence[int],
    chunk_abs_start: int,
    image_spans: Sequence[dict[str, Any]] | None,
    encode_image_fn=None,
) -> mx.array | None:
    """Build `[T, H]` embeddings with image slots scattered in, ONLY for chunks overlapping an uncached image."""
    if not image_spans:
        return None
    c_start = chunk_abs_start
    c_end = c_start + len(chunk_ids)
    overlapping = [sp for sp in image_spans if int(sp["start"]) < c_end and (int(sp["start"]) + int(sp["count"])) > c_start]
    if not overlapping:
        return None
    h = m.embed(chunk_ids)[0]  # [T, H]
    for sp in overlapping:
        emb = sp.get("embeds")
        if emb is None:
            if encode_image_fn is None:
                raise RuntimeError("image_spans provided without precomputed embeds or encode_image_fn")
            emb = encode_image_fn(sp)
            sp["embeds"] = emb
        s0 = int(sp["start"])
        lo = max(c_start, s0)
        hi = min(c_end, s0 + int(sp["count"]))
        h[lo - c_start : hi - c_start] = emb[lo - s0 : hi - s0].astype(h.dtype)
    return h


def _prefill(
    m: Inkling2LoopPackedMLX,
    prompt_ids: Sequence[int],
    cache,
    *,
    ordered: bool,
    prefill_chunk: int | None,
    tap_visits: tuple[int, ...] = (),
    drafter: DSparkDrafterMLX | None = None,
    pos0: int = 0,
    output_head: bool = True,
    image_spans: Sequence[dict[str, Any]] | None = None,
    encode_image_fn=None,
):
    """Prefill `prompt_ids` into `cache`, `prefill_chunk` tokens per forward pass.

    `pos0` is the absolute position of `prompt_ids[0]` when `cache` already holds earlier tokens.

    Every chunk but the last is evaluated before the next is built, so activation memory is bounded
    by one chunk; KV and conv state carry across chunks exactly as they do between decode steps.
    With `output_head`, the last chunk runs `forward_ordered_logits` when `ordered`, otherwise
    `forward_argmax`. With
    `drafter`, taps of every chunk but the last are pushed to it as they are produced.

    Returns `(out, cache, taps, taps_start)` for the last chunk: `taps` is `None` without
    `tap_visits`, and the caller pushes it with `start_pos=taps_start`. A prompt no longer than one
    chunk takes exactly the unchunked path (one forward, `taps_start == 0`).
    """
    ids = list(prompt_ids)
    n = len(ids)
    if n == 0:
        raise ValueError("prompt must contain at least one token")
    step = _prefill_step(n, prefill_chunk)
    state_only = getattr(m, "forward_prefill_chunk", m.forward_argmax)
    start = 0
    while True:
        end = min(start + step, n)
        last = end >= n
        if last and output_head:
            fwd = m.forward_ordered_logits if ordered else m.forward_argmax
        else:
            fwd = state_only
        chunk = ids[start:end]
        emb = _chunk_inputs_embeds(m, chunk, pos0 + start, image_spans, encode_image_fn)
        kw_emb = {"inputs_embeds": emb} if emb is not None else {}
        if tap_visits:
            out, cache, taps = fwd(chunk, cache=cache, tap_visits=tap_visits, **kw_emb)
        else:
            out, cache = fwd(chunk, cache=cache, **kw_emb)
            taps = None
        if last:
            return out, cache, taps, pos0 + start
        pending = list(cache.state)
        if drafter is not None and taps is not None:
            drafter.push_context(taps, start_pos=pos0 + start)
            pending.extend(x for x in (*drafter.ctx_k, *drafter.ctx_v, drafter.f_rnn) if x is not None)
        mx.eval(*pending)
        mx.clear_cache()
        start = end


class PromptCache:
    """Reuse prefilled state across generations whose prompts share a prefix (multi-turn chat, agent loops).

    Each prefill through a `PromptCache` snapshots the target cache, and the drafter context when
    drafting, at `len(prompt) - 1` tokens. A later prompt that starts with a snapshot's tokens
    restores it and prefills only the rest, so an agent turn that appends a tool result costs just
    those new tokens; an identical prompt (a retry) re-runs one token. A snapshot that a newer one
    extends is dropped, and at most `max_entries` are kept, least recently used evicted first. Each
    entry is a full copy of the KV state at its length, so memory grows with prompt length.

    Matching is exact-prefix only: the sliding-window layers keep only their last window of KV, so
    a snapshot cannot be rolled back to an earlier divergence point.
    """

    def __init__(self, max_entries: int = 2, min_tokens: int = 256):
        self.max_entries = int(max_entries)
        self.min_tokens = int(min_tokens)
        self._entries: list[dict] = []  # {"tokens", "cache", "drafter", "used"}
        self._clock = 0
        self._owner = None

    def __len__(self) -> int:
        return len(self._entries)

    def clear(self) -> None:
        self._entries.clear()
        self._owner = None

    def _match(self, ids: list[int], drafting: bool) -> dict | None:
        best = None
        for e in self._entries:
            n = len(e["tokens"])
            if (e["drafter"] is not None) == drafting and n < len(ids) and (best is None or n > len(best["tokens"])):
                if ids[:n] == e["tokens"]:
                    best = e
        return best

    def _store(self, tokens: list[int], cache, drafter: DSparkDrafterMLX | None) -> None:
        if self.max_entries <= 0 or len(tokens) < self.min_tokens:
            return
        n = len(tokens)
        self._entries = [e for e in self._entries if not (len(e["tokens"]) <= n and tokens[: len(e["tokens"])] == e["tokens"])]
        self._clock += 1
        self._entries.append(
            {"tokens": list(tokens), "cache": cache.clone(), "drafter": drafter.context_state() if drafter is not None else None,
             "used": self._clock}
        )
        self._entries.sort(key=lambda e: e["used"], reverse=True)
        del self._entries[self.max_entries :]

    def prefill(
        self,
        m: Inkling2LoopPackedMLX,
        prompt_ids: Sequence[int],
        *,
        ordered: bool,
        prefill_chunk: int | None = PREFILL_CHUNK,
        tap_visits: tuple[int, ...] = (),
        drafter: DSparkDrafterMLX | None = None,
        cache_key_ids: Sequence[int] | None = None,
        image_spans: Sequence[dict[str, Any]] | None = None,
        encode_image_fn=None,
    ):
        """Like `_prefill` on a fresh cache, reusing a snapshot when one matches.

        Returns `(out, cache, taps, taps_start, reused_tokens)`. With `drafter`, its context covers
        every prompt token except the returned `taps`, which the caller pushes at `taps_start`.
        """
        ids = list(prompt_ids)
        key_ids = list(cache_key_ids) if cache_key_ids is not None else ids
        n = len(ids)
        drafting = drafter is not None
        if (self.max_entries <= 0 and not getattr(self, "_disk_backed", False)) or n - 1 < max(1, self.min_tokens):
            return _prefill_prompt(m, ids, ordered=ordered, prefill_chunk=prefill_chunk,
                                   prompt_cache=None, tap_visits=tap_visits, drafter=drafter,
                                   image_spans=image_spans, encode_image_fn=encode_image_fn)
        owner = (m, drafter)
        if self._owner is None or any(a is not b for a, b in zip(owner, self._owner)):
            self.clear()
            self._owner = owner
        hit = self._match(key_ids, drafting)
        if hit is not None:
            self._clock += 1
            hit["used"] = self._clock
            cache = hit["cache"] if hit.get("_ephemeral") else hit["cache"].clone()
            if drafting:
                drafter.restore_context(hit["drafter"])
            start = len(hit["tokens"])
        else:
            cache = m.make_cache()
            if drafting:
                drafter.reset()
            start = 0
        if start < n - 1:  # prefill up to the snapshot point, then snapshot
            _, cache, taps, taps_start = _prefill(
                m, ids[start : n - 1], cache, ordered=False, prefill_chunk=prefill_chunk,
                tap_visits=tap_visits, drafter=drafter, pos0=start, output_head=False,
                image_spans=image_spans, encode_image_fn=encode_image_fn,
            )
            if drafting:
                drafter.push_context(taps, start_pos=taps_start)
            self._store(key_ids[: n - 1], cache, drafter)
            start = n - 1
        out, cache, taps, taps_start = _prefill(
            m, ids[start:], cache, ordered=ordered, prefill_chunk=prefill_chunk,
            tap_visits=tap_visits, drafter=drafter, pos0=start,
            image_spans=image_spans, encode_image_fn=encode_image_fn,
        )
        return out, cache, taps, taps_start, (len(hit["tokens"]) if hit is not None else 0)


def _prefill_prompt(
    m: Inkling2LoopPackedMLX,
    prompt_ids: Sequence[int],
    *,
    ordered: bool,
    prefill_chunk: int | None,
    prompt_cache: PromptCache | None,
    tap_visits: tuple[int, ...] = (),
    drafter: DSparkDrafterMLX | None = None,
    cache_key_ids: Sequence[int] | None = None,
    image_spans: Sequence[dict[str, Any]] | None = None,
    encode_image_fn=None,
):
    """Prefill a whole prompt from scratch, or through `prompt_cache`. Returns `(out, cache, taps, taps_start, reused)`."""
    if prompt_cache is not None:
        return prompt_cache.prefill(
            m, prompt_ids, ordered=ordered, prefill_chunk=prefill_chunk, tap_visits=tap_visits, drafter=drafter,
            cache_key_ids=cache_key_ids, image_spans=image_spans, encode_image_fn=encode_image_fn,
        )
    if drafter is not None:
        drafter.reset()
    out, cache, taps, taps_start = _prefill(
        m, prompt_ids, m.make_cache(), ordered=ordered, prefill_chunk=prefill_chunk, tap_visits=tap_visits, drafter=drafter,
        image_spans=image_spans, encode_image_fn=encode_image_fn,
    )
    return out, cache, taps, taps_start, 0


def _sample_next(logits_1d: mx.array, temp: float = 0.0, top_p: float = 1.0, top_k: int = 0) -> int:
    if temp <= 0.0:
        return int(mx.argmax(logits_1d))
    probs = logits_to_probs(logits_1d, temp=temp, top_p=top_p, top_k=top_k)
    logp = mx.where(probs > 0.0, mx.log(mx.maximum(probs, 1e-38)), -float("inf"))
    return int(mx.random.categorical(logp))


def _sample_ordered_gpu(
    ordered_logits_1d: mx.array,
    order_mx: mx.array,
    *,
    cap: float | None,
    temp: float,
    top_p: float = 1.0,
    top_k: int = 0,
) -> mx.array:
    """Sample one vocab token ID on GPU directly from bucket-ordered pre-softcap logits (no 200K `inv_order` gather)."""
    if temp <= 0.0:
        return order_mx[mx.argmax(ordered_logits_1d)].astype(mx.int32)
    probs = logits_to_probs(softcap(ordered_logits_1d, cap), temp=temp, top_p=top_p, top_k=top_k)
    logp = mx.where(probs > 0.0, mx.log(mx.maximum(probs, 1e-38)), -float("inf"))
    return order_mx[mx.random.categorical(logp)].astype(mx.int32)


class NgramDraftIndex:
    """Lossless pure-Python suffix-match prompt/history lookup drafter (`n in (5, 4, 3)`).

    Maintains `self.tokens` (the full committed prompt + generated sequence ending with the current `anchor`),
    incremental n-gram tables indexed lazily up to `_indexed_end`, an O(1) `_cursor` fast path across
    contiguous copy spans, and first-token-reject invalidation (`tables[hit_n][hit_key] = None`).
    """

    def __init__(self, initial_tokens: Sequence[int] = ()):
        self.tokens: list[int] = [int(t) for t in initial_tokens]
        self._t3: dict[tuple[int, ...], int | None] = {}
        self._t4: dict[tuple[int, ...], int | None] = {}
        self._t5: dict[tuple[int, ...], int | None] = {}
        self.tables: dict[int, dict[tuple[int, ...], int | None]] = {
            3: self._t3,
            4: self._t4,
            5: self._t5,
        }
        self._indexed_end: int = 3
        self._cursor: int | None = None
        self._last_hit: tuple[int, tuple[int, ...] | None, int] | None = None
        self._has_tombstones: bool = False

    def extend(self, toks: Sequence[int]) -> None:
        if toks:
            self.tokens.extend(int(t) for t in toks)

    def _sync_index(self, min_cont: int = 2) -> None:
        toks = self.tokens
        stop = len(toks) - max(1, min_cont) + 1
        start = self._indexed_end
        if stop <= start:
            return
        t3 = self._t3
        t4 = self._t4
        t5 = self._t5
        if not self._has_tombstones:
            if start == 3 and start < stop:
                t3[(toks[0], toks[1], toks[2])] = 3
                start = 4
            if start == 4 and start < stop:
                a, b, c, d = toks[0], toks[1], toks[2], toks[3]
                t3[(b, c, d)] = 4
                t4[(a, b, c, d)] = 4
                start = 5
            if start < stop:
                a = toks[start - 5]
                b = toks[start - 4]
                c = toks[start - 3]
                d = toks[start - 2]
                for end in range(start, stop):
                    e = toks[end - 1]
                    t3[(c, d, e)] = end
                    t4[(b, c, d, e)] = end
                    t5[(a, b, c, d, e)] = end
                    a, b, c, d = b, c, d, e
        else:
            if start == 3 and start < stop:
                k3 = (toks[0], toks[1], toks[2])
                if t3.get(k3, 0) is not None:
                    t3[k3] = 3
                start = 4
            if start == 4 and start < stop:
                a, b, c, d = toks[0], toks[1], toks[2], toks[3]
                k3 = (b, c, d)
                k4 = (a, b, c, d)
                if t3.get(k3, 0) is not None:
                    t3[k3] = 4
                if t4.get(k4, 0) is not None:
                    t4[k4] = 4
                start = 5
            if start < stop:
                a = toks[start - 5]
                b = toks[start - 4]
                c = toks[start - 3]
                d = toks[start - 2]
                for end in range(start, stop):
                    e = toks[end - 1]
                    k3 = (c, d, e)
                    k4 = (b, c, d, e)
                    k5 = (a, b, c, d, e)
                    if t3.get(k3, 0) is not None:
                        t3[k3] = end
                    if t4.get(k4, 0) is not None:
                        t4[k4] = end
                    if t5.get(k5, 0) is not None:
                        t5[k5] = end
                    a, b, c, d = b, c, d, e
        self._indexed_end = stop

    def _extract_cont(self, pos: int, max_cont: int, min_cont: int, eos: set[int] | frozenset[int]) -> list[int] | None:
        toks = self.tokens
        n_toks = len(toks)
        if pos < 0 or pos + min_cont > n_toks:
            return None
        end_lim = pos + max_cont
        if end_lim > n_toks:
            end_lim = n_toks
        if eos:
            cont: list[int] = []
            for i in range(pos, end_lim):
                t = toks[i]
                if t in eos:
                    break
                cont.append(t)
        else:
            cont = toks[pos:end_lim]
        return cont if len(cont) >= min_cont else None

    def propose(
        self,
        anchor: int,
        max_draft: int = 8,
        min_cont: int = 2,
        eos: set[int] | frozenset[int] = frozenset(),
        *,
        min_n: int = 3,
    ) -> list[int] | None:
        """Propose `[anchor, c1, ..., c_m]` (length `<= max_draft`) if a continuation of `>= min_cont` exists."""
        max_cont = max_draft - 1
        if max_cont < min_cont:
            self._last_hit = None
            return None
        toks = self.tokens
        n_toks = len(toks)
        if n_toks < 3:
            self._last_hit = None
            return None
        anc = int(anchor)

        # 1. O(1) contiguous-copy cursor fast path
        cur = self._cursor
        if cur is not None:
            if 0 < cur < n_toks and toks[cur - 1] == anc:
                cont = self._extract_cont(cur, max_cont, min_cont, eos)
                if cont is not None:
                    self._last_hit = (0, None, cur)
                    return [anc, *cont]
            self._cursor = None

        # 2. Lazily advance n-gram index watermark up to `n_toks - min_cont`
        self._sync_index(min_cont)

        # 3. Single-probe 3-gram existence check (if 3-gram absent from t3, no 4/5-gram suffix can exist)
        c = toks[n_toks - 3]
        d = toks[n_toks - 2]
        e = toks[n_toks - 1]
        key3 = (c, d, e)
        p3 = self._t3.get(key3, -1)
        if p3 == -1:
            self._last_hit = None
            return None

        # 4. Longest-match priority: n = 5 > 4 > 3
        if n_toks >= 5 and min_n <= 5:
            key5 = (toks[n_toks - 5], toks[n_toks - 4], c, d, e)
            p5 = self._t5.get(key5)
            if p5 is not None:
                cont = self._extract_cont(p5, max_cont, min_cont, eos)
                if cont is not None:
                    self._last_hit = (5, key5, p5)
                    return [anc, *cont]
        if n_toks >= 4 and min_n <= 4:
            key4 = (toks[n_toks - 4], c, d, e)
            p4 = self._t4.get(key4)
            if p4 is not None:
                cont = self._extract_cont(p4, max_cont, min_cont, eos)
                if cont is not None:
                    self._last_hit = (4, key4, p4)
                    return [anc, *cont]
        if min_n <= 3 and p3 is not None:
            cont = self._extract_cont(p3, max_cont, min_cont, eos)
            if cont is not None:
                self._last_hit = (3, key3, p3)
                return [anc, *cont]

        self._last_hit = None
        return None

    def observe(self, raw: Sequence[int], k_match: int, block_size: int, was_ngram: bool) -> None:
        """Update token history, cursor fast path, and first-token-reject invalidation after one verify round."""
        hit = self._last_hit
        self._last_hit = None
        if not raw:
            self._cursor = None
            return
        self.extend(raw)
        if not was_ngram or hit is None:
            self._cursor = None
            return
        hit_n, hit_key, hit_pos = hit
        if k_match == 0 and hit_n > 0 and hit_key is not None:
            self.tables[hit_n][hit_key] = None
            self._has_tombstones = True
            self._cursor = None
            return
        if k_match == block_size - 1 and block_size > 1 and len(raw) == k_match + 1:
            bonus_idx = hit_pos + k_match
            if bonus_idx < len(self.tokens) - 1 and self.tokens[bonus_idx] == int(raw[-1]):
                self._cursor = bonus_idx + 1
                return
        self._cursor = None


def verify_spec_sample_gpu(
    ordered_logits: mx.array,
    order_mx: mx.array,
    draft_ord: mx.array,
    q_probs: mx.array | tuple | None,
    *,
    cap: float | None,
    temp: float,
    top_p: float = 1.0,
    top_k: int = 0,
) -> tuple[mx.array, mx.array]:
    """Exact Chen/Leviathan unbiased speculative sampling verification on GPU in bucket-ordered space.

    Handles dense shortlist/full `q_probs: float32[K, S]` (`S <= V`, aligned with `ordered_logits[:, :S]`),
    sparse DFlash 2 `("sparse", cand_ord: int32[K, M], q_rows: float32[K, M], q_d: float32[K])`,
    and one-hot N-gram drafts (`q_probs=None`, `q(x) = 1[x == draft_ord]`). Computes the residual
    `max(0, p_row - q_row)` ONLY for the single selected row `p_ord[k_match]` and returns scalar
    `(k_match_i32, final_tok_i32)` with zero CPU syncs.
    """
    if ordered_logits.ndim == 3:
        ordered_logits = ordered_logits[0]
    T, V = int(ordered_logits.shape[0]), int(ordered_logits.shape[1])
    K = T - 1

    p_ord = logits_to_probs(softcap(ordered_logits, cap), temp=temp, top_p=top_p, top_k=top_k)  # [T, V]
    rows = mx.arange(K, dtype=mx.int32)
    draft_ord_i32 = draft_ord.reshape(K).astype(mx.int32)
    p_d = p_ord[rows, draft_ord_i32]  # [K]
    is_sparse = isinstance(q_probs, tuple) and len(q_probs) == 4 and q_probs[0] == "sparse"
    if is_sparse:
        q_d = q_probs[3].reshape(K).astype(mx.float32)
    elif q_probs is not None:
        q_d = q_probs[rows, draft_ord_i32]
    else:
        q_d = mx.ones((K,), dtype=mx.float32)

    # Strict `<` guarantees `p_d == 0` is NEVER accepted (even if `u == 0.0`).
    u = mx.random.uniform(shape=(K,), dtype=mx.float32)
    accept = (u * q_d) < p_d
    k_match = mx.sum(mx.cumprod(accept.astype(mx.int32), axis=0)).astype(mx.int32)

    all_accepted = k_match == K
    rej_idx = mx.minimum(k_match, K - 1)
    p_row = p_ord[k_match]  # [V]

    if is_sparse:
        _, cand_ord, q_rows, _ = q_probs
        q_full = mx.put_along_axis(
            mx.zeros((V,), dtype=mx.float32),
            cand_ord[rej_idx].astype(mx.int32),
            q_rows[rej_idx].astype(mx.float32),
            axis=0,
        )
        res_row = mx.maximum(p_row - q_full, 0.0)
    elif q_probs is not None:
        S = int(q_probs.shape[1])
        q_sel = q_probs[rej_idx]  # [S]
        if S == V:
            res_row = mx.maximum(p_row - q_sel, 0.0)
        else:
            res_row = mx.concatenate([mx.maximum(p_row[:S] - q_sel, 0.0), p_row[S:]], axis=0)
    else:
        rej_ord = draft_ord_i32[rej_idx]
        res_row = mx.where(mx.arange(V, dtype=mx.int32) == rej_ord, 0.0, p_row)

    res_sum = mx.sum(res_row)
    safe_res = mx.where(res_sum > 0.0, res_row / mx.maximum(res_sum, 1e-38), p_row)
    dist = mx.where(all_accepted, p_row, safe_res)
    log_dist = mx.where(dist > 0.0, mx.log(mx.maximum(dist, 1e-38)), -float("inf"))
    final_ord = mx.random.categorical(log_dist).astype(mx.int32)
    final_tok = order_mx[final_ord].astype(mx.int32)
    return k_match, final_tok


def tree_rrs_walk(
    children: Sequence[Sequence[int]],
    child_cidx: Sequence[int],
    q_nodes: np.ndarray,
    pc_nodes: np.ndarray,
    uniforms: np.ndarray,
) -> tuple[list[int], int, np.ndarray | None, float]:
    """Lossless multi-draft tree verification by recursive rejection sampling (sampling without replacement).

    Each node `n` drafted its children (in `children[n]` order) by sampling WITHOUT replacement from the
    proposal `q_nodes[n]` over a K-candidate set; `child_cidx[c]` is child `c`'s index in its parent's
    candidate set. `pc_nodes[n]` is the target distribution `p_n` restricted to that candidate set
    (`p_n` is the target conditional given the path to `n`). Walking from the root, a node's children are
    tried in order: accept child `x` w.p. `min(1, p_i(x) / q_i(x))`; on rejection the target becomes the
    residual `norm(max(0, p_i - q_i))` and `x` is removed from the proposal (`q_{i+1} = norm(q_i - x)`),
    which keeps the emitted token exactly `~ p_n`. Because proposals live on the candidate set, the
    residual is tracked as `r_C` (K values) plus a scalar `m` scaling `p_n` outside the set.

    Returns `(accepted_path, final_node, r_C, m)`: the final token is drawn at `final_node`, from `p_n`
    itself when `r_C is None` (the walk reached a leaf) and otherwise from the residual `x -> r_C[x]` on
    the candidate set and `m * p_n(x)` elsewhere (every child of `final_node` was rejected).
    """
    path = [0]
    cur = 0
    ui = 0
    while True:
        kids = children[cur]
        if not kids:
            return path, cur, None, 1.0
        r_c = pc_nodes[cur].astype(np.float64).copy()
        out_p = max(0.0, 1.0 - float(r_c.sum()))
        m = 1.0
        q = q_nodes[cur].astype(np.float64).copy()
        nxt = -1
        for c in kids:
            x = int(child_cidx[c])
            q_sum = float(q.sum())
            z = float(r_c.sum()) + m * out_p
            if q_sum <= 0.0 or z <= 0.0:
                break
            q_i = q / q_sum
            p_x = r_c[x] / z
            if uniforms[ui] * q_i[x] < p_x:  # strict: never accept p_x == 0
                ui += 1
                nxt = c
                break
            ui += 1
            r_c = np.maximum(r_c / z - q_i, 0.0)
            m = m / z
            q[x] = 0.0
        if nxt < 0:
            return path, cur, r_c, m
        path.append(nxt)
        cur = nxt


def tree_final_sample_gpu(p_row: mx.array, cset: mx.array, r_c: np.ndarray | None, m: float) -> mx.array:
    """Draw the final token (bucket-ordered index) at the walk's last node: from `p_row` or from the residual."""
    if r_c is None:
        dist = p_row
    else:
        dist = p_row * float(m)
        dist = mx.put_along_axis(dist, cset.astype(mx.int32), mx.array(r_c.astype(np.float32)), axis=0)
    log_dist = mx.where(dist > 0.0, mx.log(mx.maximum(dist, 1e-38)), -float("inf"))
    return mx.random.categorical(log_dist).astype(mx.int32)


def verify_margin_greedy_gpu(
    ordered_logits: mx.array,
    order_mx: mx.array,
    inv_order: mx.array,
    draft_ids: mx.array,
    *,
    cap: float | None,
    margin: float,
) -> tuple[mx.array, mx.array]:
    """Tight-margin greedy verification on GPU in bucket-ordered space (zero 200K gather, zero 200K softcap)."""
    if ordered_logits.ndim == 3:
        ordered_logits = ordered_logits[0]
    ids = draft_ids.reshape(-1).astype(mx.int32)
    K = int(ordered_logits.shape[0]) - 1
    best_ord = mx.argmax(ordered_logits, axis=-1).astype(mx.int32)
    draft_ord = inv_order[ids[1:]].astype(mx.int32)
    if margin <= 0.0:
        accept = draft_ord == best_ord[:-1]
    else:
        rows = mx.arange(K, dtype=mx.int32)
        draft_raw = ordered_logits[rows, draft_ord].astype(mx.float32)
        max_raw = ordered_logits[rows, best_ord[:-1]].astype(mx.float32)
        accept = (draft_ord == best_ord[:-1]) | (softcap(draft_raw, cap) >= (softcap(max_raw, cap) - float(margin)))
    k_match = mx.sum(mx.cumprod(accept.astype(mx.int32), axis=0)).astype(mx.int32)
    bonus_tok = order_mx[best_ord[k_match]].astype(mx.int32)
    return k_match, bonus_tok


def _compile_margin(max_logit_gap: float, min_prob_ratio: float | None) -> float:
    if max_logit_gap < 0.0:
        raise ValueError(f"max_logit_gap must be >= 0, got {max_logit_gap}")
    if min_prob_ratio is not None:
        if not (0.0 < min_prob_ratio <= 1.0):
            raise ValueError(f"min_prob_ratio must be in (0, 1], got {min_prob_ratio}")
        ratio_margin = -math.log(min_prob_ratio)
        return min(float(max_logit_gap), ratio_margin) if max_logit_gap > 0.0 else ratio_margin
    return float(max_logit_gap)


def stream_serial(
    model: Inkling2LoopPackedMLX | Inkling2MLXModel,
    prompt_ids: Sequence[int],
    *,
    max_tokens: int = 256,
    eos_ids: set[int] | Sequence[int] = (200006,),
    temp: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    max_thinking_tokens: int | None = None,
    stats_out: dict[str, Any] | None = None,
    prefill_chunk: int | None = PREFILL_CHUNK,
    prompt_cache: PromptCache | None = None,
    cache_key_ids: Sequence[int] | None = None,
    image_spans: Sequence[dict[str, Any]] | None = None,
    encode_image_fn=None,
) -> Iterator[list[int]]:
    """Stream single-token serial generation from a packed Inkling-2-Mini model."""
    if temp < 0.0:
        raise ValueError(f"temp must be >= 0, got {temp}")
    th_state = _ThinkCapState(max_thinking_tokens) if max_thinking_tokens is not None else None
    m = _unwrap_model(model)
    eos = set(int(x) for x in eos_ids)
    greedy = temp <= 0.0
    old_wire = mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
    t0: float | None = None
    t1: float | None = None
    emitted = 0
    step_ms: list[float] = []
    next_pending: mx.array | None = None
    reused = 0
    try:
        t0 = time.perf_counter()
        if greedy:
            nxt_mx, cache, _, _, reused = _prefill_prompt(
                m, prompt_ids, ordered=False, prefill_chunk=prefill_chunk, prompt_cache=prompt_cache,
                cache_key_ids=cache_key_ids, image_spans=image_spans, encode_image_fn=encode_image_fn,
            )
            nxt_mx = nxt_mx[0, -1]
            nxt = int(nxt_mx)
        else:
            ord_logits, cache, _, _, reused = _prefill_prompt(
                m, prompt_ids, ordered=True, prefill_chunk=prefill_chunk, prompt_cache=prompt_cache,
                cache_key_ids=cache_key_ids, image_spans=image_spans, encode_image_fn=encode_image_fn,
            )
            nxt_mx = _sample_ordered_gpu(
                ord_logits[0, -1], m.lm_head.order_mx, cap=m.lm_head.cap, temp=temp, top_p=top_p, top_k=top_k
            )
            nxt = int(nxt_mx)
        t1 = time.perf_counter()

        emitted = 1
        trig0 = th_state.step(nxt, eos) if th_state is not None else False
        yield [nxt]
        init_feed: list[int] = [nxt]
        if trig0 and emitted < max_tokens:
            forced0 = list(FORCED_THINK_EXIT[: max_tokens - emitted])
            emitted += len(forced0)
            yield forced0
            init_feed.extend(forced0)

        if nxt not in eos and emitted < max_tokens:
            if greedy:
                # 1-step async_eval pipeline overlaps Python enqueue of step k+1 with GPU execution of step k!
                cur_tok_mx = mx.array(init_feed, dtype=mx.int32)
                pending_mx, cache = m.forward_argmax(cur_tok_mx, cache=cache)
                pending_mx = pending_mx[0, -1]
                mx.async_eval(pending_mx)
                ts = time.perf_counter()
                while emitted < max_tokens:
                    if th_state is not None and th_state.in_check_zone():
                        nxt = int(pending_mx)
                        now = time.perf_counter()
                        step_ms.append((now - ts) * 1e3)
                        ts = now
                        emitted += 1
                        trig = th_state.step(nxt, eos)
                        yield [nxt]
                        if nxt in eos or emitted >= max_tokens:
                            pending_mx = None
                            break
                        feed_ids = [nxt]
                        if trig:
                            forced = list(FORCED_THINK_EXIT[: max_tokens - emitted])
                            emitted += len(forced)
                            yield forced
                            if emitted >= max_tokens:
                                pending_mx = None
                                break
                            feed_ids.extend(forced)
                        pending_mx, cache = m.forward_argmax(feed_ids, cache=cache)
                        pending_mx = pending_mx[0, -1]
                        mx.async_eval(pending_mx)
                        continue

                    next_pending = None
                    if emitted + 1 < max_tokens:
                        next_pending, cache = m.forward_argmax(pending_mx.reshape(1), cache=cache)
                        next_pending = next_pending[0, -1]
                        mx.async_eval(next_pending)
                    nxt = int(pending_mx)
                    now = time.perf_counter()
                    step_ms.append((now - ts) * 1e3)
                    ts = now
                    if th_state is not None:
                        th_state.step(nxt, eos)
                    emitted += 1
                    yield [nxt]
                    if nxt in eos or emitted >= max_tokens:
                        break
                    pending_mx = next_pending
                    next_pending = None
            else:
                pending_feed = init_feed
                while emitted < max_tokens:
                    ts = time.perf_counter()
                    ord_logits, cache = m.forward_ordered_logits(pending_feed, cache=cache)
                    nxt_mx = _sample_ordered_gpu(
                        ord_logits[0, -1], m.lm_head.order_mx, cap=m.lm_head.cap, temp=temp, top_p=top_p, top_k=top_k
                    )
                    nxt = int(nxt_mx)
                    step_ms.append((time.perf_counter() - ts) * 1e3)
                    trig = th_state.step(nxt, eos) if th_state is not None else False
                    emitted += 1
                    yield [nxt]
                    if nxt in eos or emitted >= max_tokens:
                        break
                    pending_feed = [nxt]
                    if trig:
                        forced = list(FORCED_THINK_EXIT[: max_tokens - emitted])
                        emitted += len(forced)
                        yield forced
                        if emitted >= max_tokens:
                            break
                        pending_feed.extend(forced)
    finally:
        if next_pending is not None:
            mx.eval(next_pending)
        if stats_out is not None and t0 is not None and t1 is not None:
            t2 = time.perf_counter()
            decode_s = max(t2 - t1, 1e-9)
            decode_toks = max(emitted - 1, 0)
            stats_out.update(
                {
                    "mode": "serial",
                    "prompt_tokens": len(prompt_ids),
                    "prompt_cached_tokens": reused,
                    "tokens": decode_toks,
                    "generated_tokens": emitted,
                    "prompt_s": round(t1 - t0, 4),
                    "rounds_s": round(decode_s, 4),
                    "decode_tok_s": round(decode_toks / decode_s, 2) if decode_toks else 0.0,
                    "median_step_ms": round(statistics.median(step_ms), 2) if step_ms else 0.0,
                    "temp": temp,
                    "top_p": top_p,
                    "top_k": top_k,
                    "thinking_capped": bool(th_state.capped) if th_state is not None else False,
                    "thinking_tokens": int(th_state.count) if th_state is not None else 0,
                    "active_gb": round(mx.get_active_memory() / 1e9, 3),
                    "peak_gb": round(mx.get_peak_memory() / 1e9, 3),
                }
            )
        mx.set_wired_limit(old_wire)


def stream_dspark(
    model: Inkling2LoopPackedMLX | Inkling2MLXModel,
    drafter: DSparkDrafterMLX,
    prompt_ids: Sequence[int],
    *,
    max_tokens: int = 256,
    eos_ids: set[int] | Sequence[int] = (200006,),
    adaptive: bool = True,
    draft_len: int | None = None,
    short_draft_len: int | None = 6,
    short_draft_until: int = 16384,
    spec_threshold: float | None = None,
    tree: str | None = None,
    temp: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    max_logit_gap: float = 0.0,
    min_prob_ratio: float | None = None,
    ngram: bool = False,
    ngram_max_draft: int = 8,
    ngram_min_match: int = 5,
    max_thinking_tokens: int | None = None,
    stats_out: dict[str, Any] | None = None,
    prefill_chunk: int | None = PREFILL_CHUNK,
    prompt_cache: PromptCache | None = None,
    cache_key_ids: Sequence[int] | None = None,
    image_spans: Sequence[dict[str, Any]] | None = None,
    encode_image_fn=None,
) -> Iterator[list[int]]:
    """Stream hybrid N-gram + DSpark speculative decoding (exact greedy, tight-margin greedy, or exact unbiased `temp > 0`)."""
    if temp < 0.0:
        raise ValueError(f"temp must be >= 0, got {temp}")
    if spec_threshold is not None and not (0.0 <= float(spec_threshold) <= 1.0):
        raise ValueError(f"spec_threshold must be in [0, 1], got {spec_threshold}")
    spec_thr = float(spec_threshold) if (spec_threshold is not None and float(spec_threshold) > 0.0) else 0.0
    th_state = _ThinkCapState(max_thinking_tokens) if max_thinking_tokens is not None else None
    eff_margin = _compile_margin(max_logit_gap, min_prob_ratio)
    is_dflash2 = getattr(drafter, "drafter_kind", "") == "dflash2"
    dynamic_tree_n: int | None = None
    if tree is not None:
        if tree in DYNAMIC_TREE_WIDTHS:
            if not is_dflash2:
                raise ValueError(f"Dynamic best-first tree {tree!r} requires a DFlash 2 drafter")
            dynamic_tree_n = DYNAMIC_TREE_WIDTHS[tree]
        elif tree not in TREE_TOPOLOGIES:
            raise ValueError(
                f"Unknown tree topology {tree!r}; expected one of {(*TREE_TOPOLOGIES, *DYNAMIC_TREE_WIDTHS)}"
            )
    if temp > 0.0 and eff_margin > 0.0:
        raise ValueError("temp > 0 cannot be combined with max_logit_gap/min_prob_ratio")
    if temp > 0.0 and tree is not None and not (is_dflash2 and tree in TREE_TOPOLOGIES):
        raise ValueError(
            "temp > 0 tree verification needs a DFlash 2 drafter and a static topology "
            f"{tuple(TREE_TOPOLOGIES)} (lossless recursive rejection sampling over its candidate lattice)"
        )

    m = _unwrap_model(model)
    eos = set(int(x) for x in eos_ids)
    stochastic = temp > 0.0
    tap_ids = drafter.target_layer_ids  # (5, 23, 41, 48)
    fixed_block = None if draft_len is None else max(2, min(int(draft_len), drafter.block_size))
    cur_block = fixed_block if fixed_block is not None else min(6, drafter.block_size)
    # Context-dependent draft length: with a fixed `draft_len`, contexts below `short_draft_until` tokens draft
    # `short_draft_len` instead (wide verifies are cheap and acceptance is higher there; measured +9-18% on short
    # code prompts, while >=30k agent contexts are fastest at 4). Adaptive mode (no `draft_len`) already moves
    # between 6 and 8 and is left alone; `short_draft_len` of None/0 disables this.
    short_block = (
        max(2, min(int(short_draft_len), drafter.block_size))
        if (short_draft_len and fixed_block is not None and tree is None)
        else None
    )
    short_until = int(short_draft_until)
    short_rounds = 0
    ngram_cap = max(2, min(int(ngram_max_draft), 8))
    tree_spec = make_tree_spec(TREE_TOPOLOGIES[tree]) if (tree is not None and dynamic_tree_n is None) else None
    tree_parents_mx = (
        mx.array(np.array(TREE_TOPOLOGIES[tree][1:], dtype=np.int32))
        if (tree is not None and dynamic_tree_n is None)
        else None
    )

    draft_head = None
    draft_head_topk = None
    draft_head_sampler = None
    dflash_head = None
    if is_dflash2:
        dflash_head = m.lm_head.get_draft_head_raw_topk(full_vocab=bool(getattr(drafter, "full_vocab_head", False)))
    elif stochastic:
        draft_head_sampler = m.lm_head.get_draft_head_sampler(temp=temp, top_p=top_p, top_k=top_k)
    elif tree_spec is not None:
        draft_head_topk = m.lm_head.get_draft_head_topk()
    else:
        draft_head = m.lm_head.get_draft_head_argmax()

    old_wire = mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
    t0: float | None = None
    t1: float | None = None
    t2: float | None = None
    emitted_total = 0
    accepted_per_round: list[int] = []
    round_ms: list[float] = []
    serial_steps = 0
    branch_hits = 0
    ngram_rounds = 0
    ngram_accepted = 0
    ngram_first_rejects = 0
    reused = 0
    try:
        t0 = time.perf_counter()
        if stochastic:
            first_ord_logits, cache, taps, taps_start, reused = _prefill_prompt(
                m, prompt_ids, ordered=True, prefill_chunk=prefill_chunk, prompt_cache=prompt_cache,
                tap_visits=tap_ids, drafter=drafter,
                cache_key_ids=cache_key_ids, image_spans=image_spans, encode_image_fn=encode_image_fn,
            )
            first_mx = _sample_ordered_gpu(
                first_ord_logits[0, -1], m.lm_head.order_mx, cap=m.lm_head.cap, temp=temp, top_p=top_p, top_k=top_k
            )
            mx.eval(first_mx, taps)
            first = int(first_mx)
        else:
            first_mx, cache, taps, taps_start, reused = _prefill_prompt(
                m, prompt_ids, ordered=False, prefill_chunk=prefill_chunk, prompt_cache=prompt_cache,
                tap_visits=tap_ids, drafter=drafter,
                cache_key_ids=cache_key_ids, image_spans=image_spans, encode_image_fn=encode_image_fn,
            )
            first_mx = first_mx[0, -1]
            mx.eval(first_mx, taps)
            first = int(first_mx)
        t1 = time.perf_counter()

        def _run_forced_bridge(trigger_tok: int) -> list[int]:
            nonlocal cache
            rem = max_tokens - emitted_total
            forced = list(FORCED_THINK_EXIT[:rem])
            if len(forced) < 3 or emitted_total + 3 >= max_tokens:
                return forced
            bridge = [trigger_tok, *FORCED_THINK_EXIT]
            if stochastic:
                b_ord, cache, taps_b = m.forward_ordered_logits(bridge, cache=cache, tap_visits=tap_ids)
                after_mx = _sample_ordered_gpu(
                    b_ord[0, -1], m.lm_head.order_mx, cap=m.lm_head.cap, temp=temp, top_p=top_p, top_k=top_k
                )
            else:
                after_mx, cache, taps_b = m.forward_argmax(bridge, cache=cache, tap_visits=tap_ids)
                after_mx = after_mx[0, -1]
            mx.eval(after_mx, taps_b)
            after_tok = int(after_mx)
            if th_state is not None:
                th_state.step(after_tok, eos)
            drafter.push_context(taps_b, start_pos=cache.seq_len - 4)
            return [*FORCED_THINK_EXIT, after_tok]

        drafter.push_context(taps, start_pos=taps_start)
        ngram_idx = NgramDraftIndex(prompt_ids) if ngram else None
        mx.eval(drafter.f_rnn)
        t2 = time.perf_counter()

        emitted_total = 1
        anchor = first
        trig_first = th_state.step(first, eos) if th_state is not None else False
        first_chunk = [first]
        if trig_first and emitted_total < max_tokens:
            extra0 = _run_forced_bridge(first)
            if extra0:
                first_chunk.extend(extra0)
                emitted_total += len(extra0)
                anchor = extra0[-1]
        if ngram_idx is not None:
            ngram_idx.extend(first_chunk)
            ngram_idx._sync_index(max(2, ngram_min_match))
        yield first_chunk

        dspark_rounds = 0
        ewma_accept = 3.0
        serial_cooldown = 0
        serial_burst_len = 8

        # Pending planned next step: (source, draft_gpu, draft_list, draft_ord, q_probs, dyn_tree, block_size)
        pending_source: str | None = None
        pending_draft: mx.array | None = None
        pending_draft_list: list[int] | None = None
        pending_draft_ord: mx.array | None = None
        pending_q_probs: mx.array | tuple | None = None
        pending_dyn_tree: tuple[mx.array, mx.array, mx.array, mx.array] | None = None
        pending_block_size: int = cur_block

        def _plan_next_draft():
            nonlocal short_rounds
            in_cooldown = adaptive and serial_cooldown > 0
            blk = cur_block
            if short_block is not None and cache.seq_len < short_until:
                blk = short_block
            if ngram_idx is not None:
                # Require high-precision suffix match + continuation so boilerplate never preempts DSpark/DFlash2.
                mn = max(3, min(5, int(ngram_min_match)))
                ng_list = ngram_idx.propose(anchor, max_draft=ngram_cap, min_cont=mn, eos=eos, min_n=mn)
                if ng_list is not None:
                    ng_mx = mx.array(ng_list, dtype=mx.int32)
                    ng_ord = m.lm_head.inv_order[ng_mx[1:]] if stochastic else None
                    return "ngram", ng_mx, ng_list, ng_ord, None, None, len(ng_list)
            if in_cooldown:
                return "serial", None, None, None, None, None, 1
            if short_block is not None and blk == short_block != cur_block and tree is None:
                short_rounds += 1
            if is_dflash2:
                if stochastic and tree_spec is not None:
                    d_ids, tree_q = drafter.propose_tree_sample_gpu(
                        anchor, m.embed, dflash_head, topology=tree, temp=temp
                    )
                    return "dspark", d_ids, None, None, tree_q, None, tree_spec["T"]
                if stochastic:
                    d_ids, d_ord, q_p = drafter.propose_sample_gpu(
                        anchor, m.embed, dflash_head, draft_len=blk, temp=temp
                    )
                    return "dspark", d_ids, None, d_ord, q_p, None, blk
                if dynamic_tree_n is not None:
                    d_ids, d_par, d_dep, d_mask, d_lag = drafter.propose_best_first_tree_gpu(
                        anchor, m.embed, dflash_head, n_nodes=dynamic_tree_n
                    )
                    return "dspark", d_ids, None, None, None, (d_par, d_dep, d_mask, d_lag), dynamic_tree_n + 1
                if tree_spec is not None:
                    d_ids = drafter.propose_tree8_gpu(anchor, m.embed, dflash_head, topology=tree)
                    return "dspark", d_ids, None, None, None, None, tree_spec["T"]
                d_ids = drafter.propose_gpu(anchor, m.embed, dflash_head, draft_len=blk)
                return "dspark", d_ids, None, None, None, None, blk
            if stochastic:
                d_ids, d_ord, q_p = drafter.propose_sample_gpu(
                    anchor, m.embed, draft_head_sampler, draft_len=blk
                )
                return "dspark", d_ids, None, d_ord, q_p, None, blk
            if tree_spec is not None:
                d_ids = drafter.propose_tree8_gpu(anchor, m.embed, draft_head_topk, topology=tree)
                return "dspark", d_ids, None, None, None, None, tree_spec["T"]
            d_ids = drafter.propose_gpu(anchor, m.embed, draft_head, draft_len=blk)
            return "dspark", d_ids, None, None, None, None, blk

        def _collect_pending_arrays(
            d_arr, d_ord, q_p, d_tree
        ) -> list[mx.array]:
            out: list[mx.array] = []
            if d_arr is not None:
                out.append(d_arr)
            if d_ord is not None:
                out.append(d_ord)
            if isinstance(q_p, tuple):
                out.extend(x for x in q_p if isinstance(x, mx.array))
            elif q_p is not None:
                out.append(q_p)
            if d_tree is not None:
                out.extend(d_tree)
            return out

        def _async_eval_drafter_and_pending() -> None:
            eval_list: list[mx.array] = [drafter.f_rnn]
            eval_list.extend(x for x in drafter.ctx_k if x is not None)
            eval_list.extend(x for x in drafter.ctx_v if x is not None)
            if pending_source == "dspark":
                eval_list.extend(
                    _collect_pending_arrays(pending_draft, pending_draft_ord, pending_q_probs, pending_dyn_tree)
                )
            elif pending_source == "ngram" and pending_draft_ord is not None:
                eval_list.append(pending_draft_ord)
            mx.async_eval(*eval_list)

        while emitted_total < max_tokens and anchor not in eos:
            tr0 = time.perf_counter()
            if pending_source is None:
                (
                    pending_source,
                    pending_draft,
                    pending_draft_list,
                    pending_draft_ord,
                    pending_q_probs,
                    pending_dyn_tree,
                    pending_block_size,
                ) = _plan_next_draft()
                if pending_source == "dspark":
                    init_eval = _collect_pending_arrays(
                        pending_draft, pending_draft_ord, pending_q_probs, pending_dyn_tree
                    )
                    if init_eval:
                        mx.async_eval(*init_eval)

            round_source = pending_source
            draft_gpu = pending_draft
            draft_list = pending_draft_list
            draft_ord = pending_draft_ord
            q_probs = pending_q_probs
            dyn_tree = pending_dyn_tree
            block_size = pending_block_size
            pending_source = None
            pending_draft = None
            pending_draft_list = None
            pending_draft_ord = None
            pending_q_probs = None
            pending_dyn_tree = None

            if round_source == "serial":
                if stochastic:
                    nxt_ord_logits, cache, taps = m.forward_ordered_logits([anchor], cache=cache, tap_visits=tap_ids)
                    nxt_mx = _sample_ordered_gpu(
                        nxt_ord_logits[0, -1], m.lm_head.order_mx, cap=m.lm_head.cap, temp=temp, top_p=top_p, top_k=top_k
                    )
                    mx.eval(nxt_mx, taps)
                else:
                    nxt_mx, cache, taps = m.forward_argmax([anchor], cache=cache, tap_visits=tap_ids)
                    nxt_mx = nxt_mx[0, -1]
                    mx.eval(nxt_mx, taps)
                nxt = int(nxt_mx)
                emitted_total += 1
                anchor = nxt
                serial_steps += 1
                serial_cooldown -= 1
                trig_ser = th_state.step(nxt, eos) if th_state is not None else False
                drafter.push_context(taps, start_pos=cache.seq_len - 1)
                ser_chunk = [nxt]
                if trig_ser and emitted_total < max_tokens:
                    extra_s = _run_forced_bridge(nxt)
                    if extra_s:
                        ser_chunk.extend(extra_s)
                        emitted_total += len(extra_s)
                        anchor = extra_s[-1]
                        if ngram_idx is not None:
                            ngram_idx.extend(ser_chunk)
                            ngram_idx._sync_index(max(2, ngram_min_match))
                    elif ngram_idx is not None:
                        ngram_idx.observe([nxt], 0, 1, False)
                elif ngram_idx is not None:
                    ngram_idx.observe([nxt], 0, 1, False)
                if emitted_total < max_tokens and anchor not in eos:
                    (
                        pending_source,
                        pending_draft,
                        pending_draft_list,
                        pending_draft_ord,
                        pending_q_probs,
                        pending_dyn_tree,
                        pending_block_size,
                    ) = _plan_next_draft()
                _async_eval_drafter_and_pending()
                yield ser_chunk
                continue

            if (
                spec_thr > 0.0
                and round_source == "dspark"
                and stochastic
                and draft_gpu is not None
                and draft_ord is not None
                and q_probs is not None
                and block_size > 2
            ):
                if isinstance(q_probs, tuple) and len(q_probs) == 4 and q_probs[0] == "sparse":
                    p_samp = q_probs[3]
                else:
                    p_samp = q_probs[mx.arange(block_size - 1, dtype=mx.int32), draft_ord]
                mx.eval(p_samp)
                p_list = np.array(p_samp, dtype=np.float32).tolist()
                eff_block = 2
                while eff_block < block_size and p_list[eff_block - 2] >= spec_thr:
                    eff_block += 1
                if eff_block < block_size:
                    draft_gpu = draft_gpu[:eff_block]
                    draft_ord = draft_ord[: eff_block - 1]
                    if isinstance(q_probs, tuple) and len(q_probs) == 4 and q_probs[0] == "sparse":
                        q_probs = (
                            "sparse",
                            q_probs[1][: eff_block - 1],
                            q_probs[2][: eff_block - 1],
                            q_probs[3][: eff_block - 1],
                        )
                    else:
                        q_probs = q_probs[: eff_block - 1]
                    block_size = eff_block

            base_pos = cache.seq_len
            cache.begin_spec_verify()

            if stochastic and round_source == "dspark" and isinstance(q_probs, tuple) and q_probs[0] == "tree":
                # Lossless temp > 0 tree: one tree-masked verify, recursive rejection sampling down the tree
                # (CPU, on the K-candidate restrictions of p), final token from p or the residual (GPU).
                _, child_cidx_mx, q_nodes_mx, cset_mx = q_probs
                ord_logits, cache, ver_taps = m.forward_all_ordered_logits(
                    draft_gpu, cache=cache, tap_visits=tap_ids, tree_spec=tree_spec
                )
                p_all = logits_to_probs(softcap(ord_logits[0], m.lm_head.cap), temp=temp, top_p=top_p, top_k=top_k)
                pc_mx = mx.take_along_axis(p_all, cset_mx, axis=1)
                u_mx = mx.random.uniform(shape=(block_size * int(cset_mx.shape[1]),), dtype=mx.float32)
                mx.eval(draft_gpu, pc_mx, q_nodes_mx, child_cidx_mx, u_mx, ver_taps)
                draft_block = np.array(draft_gpu, dtype=np.int32).tolist()
                accepted_path, fin_node, r_c, m_out = tree_rrs_walk(
                    tree_spec["children"],
                    np.array(child_cidx_mx, dtype=np.int32).tolist(),
                    np.array(q_nodes_mx, dtype=np.float32),
                    np.array(pc_mx, dtype=np.float32),
                    np.array(u_mx, dtype=np.float32),
                )
                fin_ord = tree_final_sample_gpu(p_all[fin_node], cset_mx[fin_node], r_c, m_out)
                final_tok = int(m.lm_head.order_mx[fin_ord].item())
                k_match = len(accepted_path) - 1
                is_contiguous = accepted_path == list(range(len(accepted_path)))
                if not is_contiguous:
                    branch_hits += 1
                taps_commit = (
                    ver_taps[: len(accepted_path)]
                    if is_contiguous
                    else ver_taps[mx.array(np.array(accepted_path, dtype=np.int32))]
                )
                raw = [draft_block[n] for n in accepted_path[1:]] + [final_tok]
                commit_fn = lambda ap=accepted_path, bs=block_size: cache.commit_tree_verify(ap, bs)
            elif stochastic:
                ord_logits, cache, ver_taps = m.forward_all_ordered_logits(
                    draft_gpu, cache=cache, tap_visits=tap_ids
                )
                k_match_mx, final_tok_mx = verify_spec_sample_gpu(
                    ord_logits[0],
                    m.lm_head.order_mx,
                    draft_ord,
                    q_probs,
                    cap=m.lm_head.cap,
                    temp=temp,
                    top_p=top_p,
                    top_k=top_k,
                )
                if draft_list is not None:
                    mx.eval(k_match_mx, final_tok_mx, ver_taps)
                    draft_block = draft_list
                else:
                    mx.eval(draft_gpu, k_match_mx, final_tok_mx, ver_taps)
                    draft_block = np.array(draft_gpu, dtype=np.int32).tolist()
                k_match = int(k_match_mx)
                final_tok = int(final_tok_mx)
                k_commit = k_match + 1
                taps_commit = ver_taps[:k_commit]
                raw = draft_block[1 : k_match + 1] + [final_tok]
                commit_fn = lambda kc=k_commit, bs=block_size: cache.commit_spec_verify(kc, bs)
            elif (tree_spec is not None or dyn_tree is not None) and round_source == "dspark":
                if dyn_tree is not None:
                    d_par, d_dep, d_mask, d_lag = dyn_tree
                    cur_tree_spec = {"T": block_size, "depth_mx": d_dep, "mask_mx": d_mask, "lag_mx": d_lag}
                    cur_parents_mx = d_par[1:]
                else:
                    d_par = None
                    cur_tree_spec = tree_spec
                    cur_parents_mx = tree_parents_mx
                if eff_margin > 0.0:
                    ord_logits, cache, ver_taps = m.forward_all_ordered_logits(
                        draft_gpu, cache=cache, tap_visits=tap_ids, tree_spec=cur_tree_spec
                    )
                    ol = ord_logits[0]
                    best_ord = mx.argmax(ol, axis=-1).astype(mx.int32)
                    ver_preds_mx = m.lm_head.order_mx[best_ord]
                    rows_t = mx.arange(block_size, dtype=mx.int32)
                    max_sc_mx = softcap(ol[rows_t, best_ord].astype(mx.float32), m.lm_head.cap)
                    child_ord = m.lm_head.inv_order[draft_gpu[1:]].astype(mx.int32)
                    child_sc_mx = softcap(ol[cur_parents_mx, child_ord].astype(mx.float32), m.lm_head.cap)
                    eval_t = [draft_gpu, ver_preds_mx, max_sc_mx, child_sc_mx, ver_taps]
                    if d_par is not None:
                        eval_t.append(d_par)
                    mx.eval(*eval_t)
                    draft_block = np.array(draft_gpu, dtype=np.int32).tolist()
                    preds = np.array(ver_preds_mx, dtype=np.int32).tolist()
                    max_sc = np.array(max_sc_mx, dtype=np.float32).tolist()
                    child_sc = np.array(child_sc_mx, dtype=np.float32).tolist()
                else:
                    ver_preds_mx, cache, ver_taps = m.forward_all_argmax(
                        draft_gpu, cache=cache, tap_visits=tap_ids, tree_spec=cur_tree_spec
                    )
                    ver_preds_mx = ver_preds_mx[0]
                    eval_t = [draft_gpu, ver_preds_mx, ver_taps]
                    if d_par is not None:
                        eval_t.append(d_par)
                    mx.eval(*eval_t)
                    draft_block = np.array(draft_gpu, dtype=np.int32).tolist()
                    preds = np.array(ver_preds_mx, dtype=np.int32).tolist()
                    max_sc = None
                    child_sc = None

                accepted_path = [0]
                if d_par is not None:
                    par_list = np.array(d_par, dtype=np.int32).tolist()
                    children_tbl: list[list[int]] = [[] for _ in range(block_size)]
                    for node_i in range(1, block_size):
                        children_tbl[par_list[node_i]].append(node_i)
                else:
                    children_tbl = tree_spec["children"]
                cur = 0
                while True:
                    want = preds[cur]
                    nxt_node = -1
                    for ch in children_tbl[cur]:
                        if draft_block[ch] == want:
                            nxt_node = ch
                            break
                    if nxt_node < 0 and eff_margin > 0.0 and max_sc is not None and child_sc is not None:
                        thresh = max_sc[cur] - eff_margin
                        best_ch_sc = -float("inf")
                        for ch in children_tbl[cur]:
                            sc_v = child_sc[ch - 1]
                            if sc_v >= thresh and sc_v > best_ch_sc:
                                best_ch_sc = sc_v
                                nxt_node = ch
                    if nxt_node < 0:
                        break
                    accepted_path.append(nxt_node)
                    cur = nxt_node
                k_match = len(accepted_path) - 1
                is_contiguous = accepted_path == list(range(len(accepted_path)))
                if not is_contiguous:
                    branch_hits += 1
                taps_commit = (
                    ver_taps[: len(accepted_path)]
                    if is_contiguous
                    else ver_taps[mx.array(np.array(accepted_path, dtype=np.int32))]
                )
                raw = [draft_block[n] for n in accepted_path[1:]] + [preds[accepted_path[-1]]]
                commit_fn = lambda ap=accepted_path, bs=block_size: cache.commit_tree_verify(ap, bs)
            elif eff_margin > 0.0:
                ord_logits, cache, ver_taps = m.forward_all_ordered_logits(
                    draft_gpu, cache=cache, tap_visits=tap_ids
                )
                k_match_mx, bonus_tok_mx = verify_margin_greedy_gpu(
                    ord_logits[0],
                    m.lm_head.order_mx,
                    m.lm_head.inv_order,
                    draft_gpu,
                    cap=m.lm_head.cap,
                    margin=eff_margin,
                )
                if draft_list is not None:
                    mx.eval(k_match_mx, bonus_tok_mx, ver_taps)
                    draft_block = draft_list
                else:
                    mx.eval(draft_gpu, k_match_mx, bonus_tok_mx, ver_taps)
                    draft_block = np.array(draft_gpu, dtype=np.int32).tolist()
                k_match = int(k_match_mx)
                bonus_tok = int(bonus_tok_mx)
                k_commit = k_match + 1
                taps_commit = ver_taps[:k_commit]
                raw = draft_block[1 : k_match + 1] + [bonus_tok]
                commit_fn = lambda kc=k_commit, bs=block_size: cache.commit_spec_verify(kc, bs)
            else:
                ver_preds_mx, cache, ver_taps = m.forward_all_argmax(draft_gpu, cache=cache, tap_visits=tap_ids)
                ver_preds_mx = ver_preds_mx[0]
                if draft_list is not None:
                    mx.eval(ver_preds_mx, ver_taps)
                    draft_block = draft_list
                else:
                    mx.eval(draft_gpu, ver_preds_mx, ver_taps)
                    draft_block = np.array(draft_gpu, dtype=np.int32).tolist()
                preds = np.array(ver_preds_mx, dtype=np.int32).tolist()

                k_match = 0
                for j in range(1, block_size):
                    if preds[j - 1] == draft_block[j]:
                        k_match += 1
                    else:
                        break
                k_commit = k_match + 1
                taps_commit = ver_taps[:k_commit]
                raw = draft_block[1 : k_match + 1] + [preds[k_match]]
                commit_fn = lambda kc=k_commit, bs=block_size: cache.commit_spec_verify(kc, bs)

            chunk: list[int] = []
            cap_idx: int | None = None
            for idx_r, tok in enumerate(raw):
                if emitted_total >= max_tokens:
                    break
                chunk.append(tok)
                emitted_total += 1
                anchor = tok
                trig_r = th_state.step(tok, eos) if th_state is not None else False
                if tok in eos:
                    break
                if trig_r:
                    cap_idx = idx_r
                    break

            accepted_per_round.append(len(chunk) if cap_idx is not None else len(raw))
            if round_source == "ngram":
                ngram_rounds += 1
                ngram_accepted += min(k_match, cap_idx) if cap_idx is not None else k_match
                if k_match == 0:
                    ngram_first_rejects += 1
            else:
                dspark_rounds += 1
                ewma_accept = 0.7 * ewma_accept + 0.3 * (len(chunk) if cap_idx is not None else len(raw))
                if adaptive:
                    if tree_spec is None and dynamic_tree_n is None and fixed_block is None:
                        # Adapt between block 6 (best on medium/high-entropy) and block 8 (best on high-acceptance spans)
                        cur_block = drafter.block_size if ewma_accept >= 3.6 else min(6, drafter.block_size)
                    if dspark_rounds >= 5 and ewma_accept < 1.35:
                        serial_cooldown = serial_burst_len
                        serial_burst_len = min(16, serial_burst_len * 2)
                        ewma_accept = 2.0

            if cap_idx is not None:
                k_keep = cap_idx + 1
                if (tree_spec is not None or dyn_tree is not None) and round_source == "dspark":
                    sub_ap = accepted_path[:k_keep]
                    cache.commit_tree_verify(sub_ap, block_size)
                    taps_sub = (
                        ver_taps[:k_keep]
                        if sub_ap == list(range(k_keep))
                        else ver_taps[mx.array(np.array(sub_ap, dtype=np.int32))]
                    )
                else:
                    cache.commit_spec_verify(k_keep, block_size)
                    taps_sub = ver_taps[:k_keep]
                drafter.push_context(taps_sub, start_pos=base_pos)
                if emitted_total < max_tokens:
                    extra_r = _run_forced_bridge(anchor)
                    if extra_r:
                        chunk.extend(extra_r)
                        emitted_total += len(extra_r)
                        anchor = extra_r[-1]
                if ngram_idx is not None:
                    ngram_idx.extend(chunk)
                    ngram_idx._sync_index(max(2, ngram_min_match))
                if emitted_total < max_tokens and anchor not in eos:
                    (
                        pending_source,
                        pending_draft,
                        pending_draft_list,
                        pending_draft_ord,
                        pending_q_probs,
                        pending_dyn_tree,
                        pending_block_size,
                    ) = _plan_next_draft()
                _async_eval_drafter_and_pending()
                round_ms.append((time.perf_counter() - tr0) * 1e3)
                if chunk:
                    yield chunk
                continue

            # Observe committed tokens in N-gram index BEFORE planning next round so N-gram hits
            # never launch a wasted DSpark GPU proposal and all 4 DSpark<->N-gram transitions stay bubble-free.
            if ngram_idx is not None:
                ngram_idx.observe(raw, k_match, block_size, round_source == "ngram")

            # Always push committed taps into DSpark (including N-gram rounds) so its KV stays 100% synced.
            drafter.push_context(taps_commit, start_pos=base_pos)
            if emitted_total < max_tokens and anchor not in eos:
                (
                    pending_source,
                    pending_draft,
                    pending_draft_list,
                    pending_draft_ord,
                    pending_q_probs,
                    pending_dyn_tree,
                    pending_block_size,
                ) = _plan_next_draft()
            _async_eval_drafter_and_pending()

            commit_fn()
            round_ms.append((time.perf_counter() - tr0) * 1e3)
            if chunk:
                yield chunk
    finally:
        if stats_out is not None and t0 is not None and t1 is not None and t2 is not None:
            t3 = time.perf_counter()
            decode_s = max(t3 - t2, 1e-9)
            decode_toks = max(emitted_total - 1, 0)
            mean_acc = sum(accepted_per_round) / max(len(accepted_per_round), 1)
            prefix = "dflash2" if is_dflash2 else "dspark"
            mode_name = f"{prefix}_tree_{tree}" if tree is not None else (f"{prefix}_adaptive" if adaptive else prefix)
            if stochastic:
                mode_name = f"{mode_name}_sample"
            elif eff_margin > 0.0:
                mode_name = f"{mode_name}_margin"
            stats_out.update(
                {
                    "mode": mode_name,
                    "prompt_tokens": len(prompt_ids),
                    "prompt_cached_tokens": reused,
                    "tokens": decode_toks,
                    "generated_tokens": emitted_total,
                    "prompt_s": round(t1 - t0, 4),
                    "drafter_prompt_s": round(t2 - t1, 4),
                    "rounds_s": round(decode_s, 4),
                    "decode_tok_s": round(decode_toks / decode_s, 2) if decode_toks else 0.0,
                    "rounds": len(accepted_per_round),
                    "tokens_per_check": round(mean_acc, 2),
                    "branch_hits": branch_hits,
                    "ngram_rounds": ngram_rounds,
                    "short_draft_rounds": short_rounds,
                    "ngram_accepted": ngram_accepted,
                    "ngram_first_rejects": ngram_first_rejects,
                    "median_round_ms": round(statistics.median(round_ms), 2) if round_ms else 0.0,
                    "serial_steps": serial_steps,
                    "temp": temp,
                    "top_p": top_p,
                    "top_k": top_k,
                    "eff_margin": round(eff_margin, 6),
                    "thinking_capped": bool(th_state.capped) if th_state is not None else False,
                    "thinking_tokens": int(th_state.count) if th_state is not None else 0,
                    "active_gb": round(mx.get_active_memory() / 1e9, 3),
                    "peak_gb": round(mx.get_peak_memory() / 1e9, 3),
                }
            )
        mx.set_wired_limit(old_wire)


def generate_serial(
    model: Inkling2LoopPackedMLX | Inkling2MLXModel,
    prompt_ids: Sequence[int],
    max_tokens: int = 128,
    eos_ids: Sequence[int] = (200006,),
    temp: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    prefill_chunk: int | None = PREFILL_CHUNK,
    max_thinking_tokens: int | None = None,
) -> tuple[list[int], dict[str, Any]]:
    stats: dict[str, Any] = {}
    out: list[int] = []
    for chunk in stream_serial(
        model,
        prompt_ids,
        max_tokens=max_tokens,
        eos_ids=eos_ids,
        temp=temp,
        top_p=top_p,
        top_k=top_k,
        max_thinking_tokens=max_thinking_tokens,
        stats_out=stats,
        prefill_chunk=prefill_chunk,
    ):
        out.extend(chunk)
    return out, stats


def generate_dspark(
    model: Inkling2LoopPackedMLX | Inkling2MLXModel,
    drafter: DSparkDrafterMLX,
    prompt_ids: Sequence[int],
    max_tokens: int = 128,
    eos_ids: Sequence[int] = (200006,),
    adaptive: bool = True,
    draft_len: int | None = None,
    spec_threshold: float | None = None,
    tree: str | None = None,
    temp: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    max_logit_gap: float = 0.0,
    min_prob_ratio: float | None = None,
    ngram: bool = False,
    ngram_max_draft: int = 8,
    ngram_min_match: int = 5,
    prefill_chunk: int | None = PREFILL_CHUNK,
    max_thinking_tokens: int | None = None,
) -> tuple[list[int], dict[str, Any]]:
    stats: dict[str, Any] = {}
    out: list[int] = []
    for chunk in stream_dspark(
        model,
        drafter,
        prompt_ids,
        max_tokens=max_tokens,
        eos_ids=eos_ids,
        adaptive=adaptive,
        draft_len=draft_len,
        spec_threshold=spec_threshold,
        tree=tree,
        temp=temp,
        top_p=top_p,
        top_k=top_k,
        max_logit_gap=max_logit_gap,
        min_prob_ratio=min_prob_ratio,
        ngram=ngram,
        ngram_max_draft=ngram_max_draft,
        ngram_min_match=ngram_min_match,
        max_thinking_tokens=max_thinking_tokens,
        stats_out=stats,
        prefill_chunk=prefill_chunk,
    ):
        out.extend(chunk)
    return out, stats
