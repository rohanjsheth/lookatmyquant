"""Inco AI DFlash 2 speculative drafter for Inkling-2-Mini in Apple Silicon MLX (BF16 or 4-bit ~260 MB).

Matches `incoai/Inkling-2-Mini-DFlash2` (`sglang_inkling_dflash2.py` + SGLang `dflash.py` / `dflash_worker_v2.py`):
  - Reads the same 4 target hidden taps (`target_layer_ids = [5, 23, 41, 48]`).
  - Projects concatenated taps `[T, 4*2304]` through `fc` -> `hidden_norm`, then stores projected K/V
    (shared `k_proj`, `v_proj`, `k_norm`, RoPE `theta=10000`) into 5 sliding-window (`2048`) caches
    (O(1) bounded ~42 MB even at 200k context).
  - Runs 5 bidirectional-block Qwen3 layers wrapped with 2-tap `DFlashGroupedConv` (pre/post attention
    and pre/post MLP, zero-padded at block position 0) over `[anchor_embed, mask_token_embed x 7]`.
  - Runs `CandidateSelector`: takes top-16 raw target-head candidates per mask slot, adds the bilinear
    transition score `<A[pred] * hidden_proj(h), B[cand]>`, applies `final_logit_softcapping=30.0`
    (`after_correction`), and walks either a greedy chain, a lossless sampled chain (`temp > 0`),
    a static tree (`TREE_TOPOLOGIES`), or a GPU best-first dynamic tree (`bf-3`, `bf-5`, `bf-7`).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from .drafter import TREE_TOPOLOGIES, _QEmbedding, _QLinear, _silu_mul_compiled
from .model import softcap

DYNAMIC_TREE_WIDTHS: dict[str, int] = {
    "bf-2": 2,
    "bf-3": 3,
    "bf-4": 4,
    "bf-5": 5,
    "bf-6": 6,
    "bf-7": 7,
}


def quantize_dflash2_to_4bit(
    src_safetensors: str | Path,
    dst_safetensors: str | Path,
    *,
    group_size: int = 64,
    bits: int = 4,
    quantize_codebooks: bool = True,
) -> dict[str, Any]:
    """Quantize BF16 `incoai/Inkling-2-Mini-DFlash2` `model.safetensors` (990 MB) to 4-bit MLX (~260 MB)."""
    src_w = mx.load(str(src_safetensors))
    out: dict[str, mx.array] = {}
    q_keys: list[str] = []
    for k, v in src_w.items():
        is_cb = "codebook" in k
        if is_cb and not quantize_codebooks:
            out[k] = v
            continue
        if v.ndim == 2 and v.shape[1] % group_size == 0 and v.nbytes >= 1_000_000:
            wq, sc, bi = mx.quantize(v, group_size=group_size, bits=bits)
            out[k] = wq
            out[k + ".scales"] = sc
            out[k + ".biases"] = bi
            q_keys.append(k)
        else:
            out[k] = v
    mx.eval(out)
    dst = Path(dst_safetensors)
    dst.parent.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(dst), out)
    raw_mb = sum(v.nbytes for v in src_w.values()) / 1e6
    q_mb = sum(v.nbytes for v in out.values()) / 1e6
    return {
        "src_mb": round(raw_mb, 2),
        "dst_mb": round(q_mb, 2),
        "compression": round(raw_mb / q_mb, 2),
        "quantized_matrices": len(q_keys),
        "quantize_codebooks": quantize_codebooks,
        "bits": bits,
        "group_size": group_size,
    }


def _quantize_weights_in_memory(
    weights: dict[str, mx.array],
    *,
    bits: int = 4,
    group_size: int = 64,
    quantize_codebooks: bool = True,
) -> dict[str, mx.array]:
    """Quantize BF16 DFlash 2 weights in memory on load (no extra disk copy required)."""
    out: dict[str, mx.array] = {}
    for k, v in weights.items():
        if (k + ".scales") in weights or k.endswith((".scales", ".biases")):
            out[k] = v
            continue
        is_cb = "codebook" in k
        if is_cb and not quantize_codebooks:
            out[k] = v
            continue
        if v.ndim == 2 and v.shape[1] % group_size == 0 and v.nbytes >= 1_000_000:
            wq, sc, bi = mx.quantize(v, group_size=group_size, bits=bits)
            out[k] = wq
            out[k + ".scales"] = sc
            out[k + ".biases"] = bi
        else:
            out[k] = v
    return out


@mx.compile
def _grouped_conv_t2_compiled(x: mx.array, base_side: mx.array, delta: mx.array) -> mx.array:
    """2-tap dynamic grouped depthwise conv on block rows `x: [L, H]`, `base_side: [1, 2, G, S]`, `delta: [L, 2, G]`."""
    L, H = x.shape
    G = base_side.shape[2]
    S = base_side.shape[3]
    xg = x.reshape(L, G, S)
    coeff = base_side + delta[..., None]  # [L, 2, G, S]
    shifted = mx.concatenate([mx.zeros((1, G, S), dtype=xg.dtype), xg[:-1]], axis=0)
    out = coeff[:, 0] * xg + coeff[:, 1] * shifted
    return out.reshape(L, H)


def _walk_greedy(scores: mx.array, cand_ids: mx.array) -> mx.array:
    """In-graph greedy chain walk over `[g, K, K]` transition lattice -> `int32[g]`."""
    g = int(scores.shape[0])
    idx = mx.argmax(scores[0, 0]).astype(mx.int32)
    picks = [cand_ids[0, idx]]
    for s in range(1, g):
        idx = mx.argmax(scores[s, idx]).astype(mx.int32)
        picks.append(cand_ids[s, idx])
    return mx.stack(picks, axis=0).astype(mx.int32)


def _walk_sampled(
    scores: mx.array,
    cand_ids: mx.array,
    cand_ord: mx.array,
    uniforms: mx.array,
    temperature: float,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """In-graph sampled chain walk over `[g, K, K]` lattice.

    Returns `(draft_ids [g], draft_ord [g], q_rows [g, K], q_d [g])` where `q_rows[s]` is the exact
    proposal distribution over `cand_ord[s]` from which `draft_ord[s]` was drawn with prob `q_d[s]`.
    """
    g, k = int(cand_ids.shape[0]), int(cand_ids.shape[1])
    inv_t = 1.0 / max(float(temperature), 1e-5)
    init = mx.softmax(scores[0, 0] * inv_t, axis=-1)  # [K]
    idx = mx.minimum(mx.sum(uniforms[0] >= mx.cumsum(init, axis=-1)), k - 1).astype(mx.int32)
    picks = [cand_ids[0, idx]]
    ords = [cand_ord[0, idx]]
    q_rows = [init]
    q_ds = [init[idx]]
    if g > 1:
        trans = mx.softmax(scores[1:] * inv_t, axis=-1)  # [g-1, K, K]
        maps = mx.minimum(
            mx.sum(uniforms[1:, None, None] >= mx.cumsum(trans, axis=-1), axis=-1),
            k - 1,
        ).astype(mx.int32)
        for s in range(1, g):
            row_q = trans[s - 1, idx]
            q_rows.append(row_q)
            idx = maps[s - 1, idx]
            picks.append(cand_ids[s, idx])
            ords.append(cand_ord[s, idx])
            q_ds.append(row_q[idx])
    return (
        mx.stack(picks, axis=0).astype(mx.int32),
        mx.stack(ords, axis=0).astype(mx.int32),
        mx.stack(q_rows, axis=0).astype(mx.float32),
        mx.stack(q_ds, axis=0).astype(mx.float32),
    )


def _device_best_first_tree_impl(
    cand_ids: mx.array,
    scores: mx.array,
    anchor: mx.array,
    *,
    n_nodes: int,
    conv_k: int = 4,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
    """Compiled GPU best-first top-`n_nodes` tree + main-path-first relayout + `make_tree_spec` GPU arrays.

    Returns `(tokens [W], parent [W], depth_u32 [W], mask_u32 [W], lag_i32 [W*4])` with zero CPU sync.
    """
    S, K = int(cand_ids.shape[0]), int(cand_ids.shape[1])
    W = n_nodes + 1
    NEG = -1e30
    scores_f = scores.astype(mx.float32)
    lp0 = scores_f[0, 0] - mx.logsumexp(scores_f[0, 0])
    lps = scores_f - mx.logsumexp(scores_f, axis=-1, keepdims=True)  # [S, K, K]
    rows = mx.arange(W, dtype=mx.int32)
    cols = mx.arange(K, dtype=mx.int32)
    frontier = mx.concatenate([lp0[None, :], mx.full((W - 1, K), NEG, dtype=mx.float32)], axis=0)
    depth = mx.zeros((W,), dtype=mx.int32)
    cidx = mx.zeros((W,), dtype=mx.int32)
    parent = mx.full((W,), -1, dtype=mx.int32)
    for j in range(1, W):
        flat = frontier.reshape(-1)
        best = mx.argmax(flat)
        n = (best // K).astype(mx.int32)
        c = (best % K).astype(mx.int32)
        sc = flat[best]
        d = depth[n] + 1
        is_j = rows == j
        depth = mx.where(is_j, d, depth)
        cidx = mx.where(is_j, c, cidx)
        parent = mx.where(is_j, n, parent)
        frontier = mx.where((rows[:, None] == n) & (cols[None, :] == c), NEG, frontier)
        kids = mx.where(d < S, sc + lps[mx.minimum(d, S - 1), c], NEG)
        frontier = mx.where(is_j[:, None], kids[None, :], frontier)

    node_tok = mx.take(cand_ids.reshape(-1), mx.maximum(depth[1:] - 1, 0) * K + cidx[1:])
    tokens = mx.concatenate([anchor.reshape(1).astype(mx.int32), node_tok.astype(mx.int32)], axis=0)

    # Ancestor-or-self matrix via parent powers
    P = (parent[:, None] == rows[None, :]).astype(mx.float32)
    cur = mx.eye(W, dtype=mx.float32)
    acc = cur
    for _ in range(S):
        cur = cur @ P
        acc = acc + cur
    anc = acc > 0

    # Main-path-first preorder relayout so greedy chain occupies rows 1..d contiguously
    size = mx.sum(anc.astype(mx.float32), axis=0)
    earlier = (
        (parent[:, None] == parent[None, :])
        & (rows[None, :] < rows[:, None])
        & (parent[:, None] >= 0)
    ).astype(mx.float32)
    pre = (depth.astype(mx.float32) + anc.astype(mx.float32) @ (earlier @ size)).astype(mx.int32)
    order = mx.argsort(pre)
    tokens = tokens[order]
    depth = depth[order]
    par_old = parent[order]
    parent = mx.where(par_old < 0, -1, pre[mx.maximum(par_old, 0)]).astype(mx.int32)
    anc = anc[order][:, order]

    # Ancestor bitmasks for `gqa_relpos_sinks_sdpa_fast`
    bits = mx.sum(anc.astype(mx.uint32) * (mx.ones((W,), dtype=mx.uint32) << rows.astype(mx.uint32)), axis=-1)

    # 4-tap causal conv lags matching `make_tree_spec`: [p^3, p^2, p^1, t] with -1,-2,-3 past root
    k1 = conv_k - 1
    e = depth[:, None] + mx.arange(conv_k, dtype=mx.int32)[None, :]  # [W, 4]
    at = anc[:, :, None] & (depth[None, :, None] == mx.arange(S + 1, dtype=mx.int32)[None, None, :])
    anc_at = mx.argmax(at.astype(mx.int32), axis=1)  # [W, S+1]
    pick = mx.take_along_axis(anc_at, mx.clip(e - k1, 0, S), axis=1)
    lags = mx.where(e < k1, e - k1, pick).astype(mx.int32).reshape(-1)  # [W * 4]
    return tokens, parent, depth.astype(mx.uint32), bits.astype(mx.uint32), lags


_COMPILED_BF_TREES: dict[tuple[int, int], Any] = {}


def _build_device_best_first_tree(
    cand_ids: mx.array,
    scores: mx.array,
    anchor: mx.array,
    n_nodes: int,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
    S = int(cand_ids.shape[0])
    key = (int(n_nodes), S)
    fn = _COMPILED_BF_TREES.get(key)
    if fn is None:
        def _fn(c, sc, a, _n=key[0]):
            return _device_best_first_tree_impl(c, sc, a, n_nodes=_n, conv_k=4)
        fn = _COMPILED_BF_TREES[key] = mx.compile(_fn)
    return fn(cand_ids, scores, anchor)


class DFlash2DrafterMLX:
    """5-layer Inco AI DFlash 2 block-8 drafter for Inkling-2-Mini (BF16 or 4-bit quantized)."""

    drafter_kind: str = "dflash2"

    def __init__(
        self,
        weights_path: str | Path,
        config_path: str | Path,
        *,
        bits: int = 4,
        group_size: int = 64,
        quantize: bool | None = None,
        quantize_codebooks: bool = True,
        global_window: int | None = None,
        block_window: bool = True,
        full_vocab_head: bool | None = None,
    ):
        raw_cfg = json.loads(Path(config_path).read_text())
        dc = raw_cfg["dflash_config"]
        self.hidden_size = int(raw_cfg["hidden_size"])
        self.num_layers = int(raw_cfg["num_hidden_layers"])
        self.num_heads = int(raw_cfg["num_attention_heads"])
        self.num_kv_heads = int(raw_cfg["num_key_value_heads"])
        self.head_dim = int(raw_cfg["head_dim"])
        self.intermediate_size = int(raw_cfg["intermediate_size"])
        self.eps = float(raw_cfg.get("rms_norm_eps", 1e-6))
        rope_params = raw_cfg.get("rope_parameters") or {}
        self.rope_theta = float(rope_params.get("rope_theta", raw_cfg.get("rope_theta", 10000.0)))
        self.window = int(raw_cfg.get("sliding_window") or 2048)
        layer_types = tuple(raw_cfg.get("layer_types") or ("sliding_attention",) * self.num_layers)
        self.local_layers = {i for i, lt in enumerate(layer_types) if lt == "sliding_attention"}
        self._all_sliding = len(self.local_layers) == self.num_layers
        if global_window is None:
            raw_gw = os.environ.get("LAMQ_DRAFTER_WINDOW", "0").strip()
            global_window = int(raw_gw) if raw_gw else 0
        self.global_window = max(0, int(global_window))
        self.block_window = bool(block_window)

        self.block_size = int(dc.get("block_size", 8))
        self.mask_token_id = int(dc["mask_token_id"])
        self.target_layer_ids = tuple(int(x) for x in dc["target_layer_ids"])
        self.conv_taps = int(dc.get("conv_kernel_size", 2))
        self.conv_group_size = int(dc.get("conv_group_size", 16))
        self.conv_num_groups = self.hidden_size // self.conv_group_size
        self.selector_rank = int(dc.get("selector_rank", 256))
        self.selector_top_k = int(dc.get("selector_top_k", 16))
        self.softcap = float(dc.get("final_logit_softcapping") or 30.0)
        self.selector_softcap_mode = str(dc.get("selector_softcap_mode", "after_correction"))
        self._sdpa_scale = self.head_dim ** -0.5

        if full_vocab_head is None:
            env_hm = os.environ.get("LAMQ_DFLASH2_HEAD", "").strip().lower()
            full_vocab_head = env_hm in ("full", "200k", "1", "true")
        self.full_vocab_head = bool(full_vocab_head)

        w = dict(mx.load(str(weights_path)))
        already_quantized = any(k.endswith(".scales") for k in w)
        if quantize is None:
            env_bf16 = os.environ.get("LAMQ_DRAFTER_BF16", "").strip().lower()
            quantize = (not already_quantized) and env_bf16 not in ("1", "true", "yes")
        if quantize and not already_quantized:
            w = _quantize_weights_in_memory(
                w, bits=bits, group_size=group_size, quantize_codebooks=quantize_codebooks
            )
        self.is_quantized = already_quantized or bool(quantize)

        self.fc = _QLinear(w, "fc.weight", bits, group_size)
        self.hidden_norm = w["hidden_norm.weight"].astype(mx.bfloat16)
        self.final_norm = w["norm.weight"].astype(mx.bfloat16)

        self._q_dim = self.num_heads * self.head_dim
        self._kv_dim = self.num_kv_heads * self.head_dim
        self.layers: list[dict[str, Any]] = []
        for i in range(self.num_layers):
            p = f"layers.{i}."
            q_lin = _QLinear(w, p + "self_attn.q_proj.weight", bits, group_size)
            k_lin = _QLinear(w, p + "self_attn.k_proj.weight", bits, group_size)
            v_lin = _QLinear(w, p + "self_attn.v_proj.weight", bits, group_size)
            gate_lin = _QLinear(w, p + "mlp.gate_proj.weight", bits, group_size)
            up_lin = _QLinear(w, p + "mlp.up_proj.weight", bits, group_size)

            attn_base = w[p + "attention_conv.base_kernel"].astype(mx.bfloat16)
            mlp_base = w[p + "mlp_conv.base_kernel"].astype(mx.bfloat16)
            G, S = self.conv_num_groups, self.conv_group_size
            T_conv = self.conv_taps
            self.layers.append({
                "in_ln": w[p + "input_layernorm.weight"].astype(mx.bfloat16),
                "post_ln": w[p + "post_attention_layernorm.weight"].astype(mx.bfloat16),
                "q_norm": w[p + "self_attn.q_norm.weight"].astype(mx.bfloat16),
                "k_norm": w[p + "self_attn.k_norm.weight"].astype(mx.bfloat16),
                "q_proj": q_lin,
                "kv_proj": _QLinear.concat([k_lin, v_lin]),
                "o_proj": _QLinear(w, p + "self_attn.o_proj.weight", bits, group_size),
                "gate_up_proj": _QLinear.concat([gate_lin, up_lin]),
                "down_proj": _QLinear(w, p + "mlp.down_proj.weight", bits, group_size),
                "attn_conv_in": attn_base[0].reshape(1, T_conv, G, S),
                "attn_conv_out": attn_base[1].reshape(1, T_conv, G, S),
                "attn_conv_proj": _QLinear(w, p + "attention_conv.kernel_projection.weight", bits, group_size),
                "mlp_conv_in": mlp_base[0].reshape(1, T_conv, G, S),
                "mlp_conv_out": mlp_base[1].reshape(1, T_conv, G, S),
                "mlp_conv_proj": _QLinear(w, p + "mlp_conv.kernel_projection.weight", bits, group_size),
            })

        self.sel_hidden_proj = _QLinear(w, "candidate_selector.hidden_projection.weight", bits, group_size)
        self.sel_pred_cb = _QEmbedding(w, "candidate_selector.predecessor_codebook", bits, group_size)
        self.sel_succ_cb = _QEmbedding(w, "candidate_selector.successor_codebook", bits, group_size)

        # Evaluate all packed/fused parameters upfront so first draft round has zero lazy overhead
        eval_items: list[mx.array] = [self.hidden_norm, self.final_norm]
        for lin in (self.fc, self.sel_hidden_proj):
            eval_items.append(lin.w)
            if lin.quantized:
                eval_items.extend([lin.scales, lin.biases])
        for cb in (self.sel_pred_cb, self.sel_succ_cb):
            eval_items.append(cb.w)
            if cb.quantized:
                eval_items.extend([cb.scales, cb.biases])
        for L in self.layers:
            for nm in ("in_ln", "post_ln", "q_norm", "k_norm", "attn_conv_in", "attn_conv_out", "mlp_conv_in", "mlp_conv_out"):
                eval_items.append(L[nm])
            for nm in ("q_proj", "kv_proj", "o_proj", "gate_up_proj", "down_proj", "attn_conv_proj", "mlp_conv_proj"):
                lin = L[nm]
                eval_items.append(lin.w)
                if lin.quantized:
                    eval_items.extend([lin.scales, lin.biases])
        mx.eval(*eval_items)

        self._mask_emb_cache: tuple[int, mx.array] | None = None
        self.reset()

    def reset(self) -> None:
        self.ctx_k: list[mx.array | None] = [None] * self.num_layers
        self.ctx_v: list[mx.array | None] = [None] * self.num_layers
        self._ctx_cur: list[int] = [0] * self.num_layers
        self._ctx_cap: list[int] = [0] * self.num_layers
        self.ctx_len: int = 0
        # Compatibility sentinel for `generate.py` (`mx.eval(drafter.f_rnn)`) & `DiskPromptCache`
        self.f_rnn: mx.array = mx.zeros((1,), dtype=mx.float32)

    def context_state(self) -> dict[str, Any]:
        """Evaluated copy of the ingested target context for `PromptCache` / `DiskPromptCache`."""
        cp = lambda a: None if a is None else mx.array(a)  # noqa: E731
        st = {
            "ctx_k": [cp(a) for a in self.ctx_k],
            "ctx_v": [cp(a) for a in self.ctx_v],
            "_ctx_cur": list(self._ctx_cur),
            "_ctx_cap": list(self._ctx_cap),
            "ctx_len": self.ctx_len,
            "f_rnn": cp(self.f_rnn),
        }
        mx.eval(*[a for a in (*st["ctx_k"], *st["ctx_v"], st["f_rnn"]) if a is not None])
        return st

    def restore_context(self, state: dict[str, Any]) -> None:
        cp = lambda a: None if a is None else mx.array(a)  # noqa: E731
        self.ctx_k = [cp(a) for a in state["ctx_k"]]
        self.ctx_v = [cp(a) for a in state["ctx_v"]]
        self._ctx_cur = list(state["_ctx_cur"])
        self._ctx_cap = list(state["_ctx_cap"])
        self.ctx_len = int(state["ctx_len"])
        f_r = state.get("f_rnn")
        self.f_rnn = mx.zeros((1,), dtype=mx.float32) if f_r is None else mx.array(f_r)

    def _effective_window(self, layer_idx: int) -> int:
        if layer_idx in self.local_layers:
            win = self.window - 1
            if self.global_window > 0:
                win = min(win, self.global_window)
            return win
        return self.global_window

    def _ensure_ctx_cap(self, i: int, need: int) -> None:
        if self.ctx_k[i] is None or need > self._ctx_cap[i]:
            new_cap = ((need + 255) // 256) * 256
            K_new = mx.zeros((1, self.num_kv_heads, new_cap, self.head_dim), dtype=mx.float16)
            V_new = mx.zeros((1, self.num_kv_heads, new_cap, self.head_dim), dtype=mx.float16)
            cur = self._ctx_cur[i]
            if self.ctx_k[i] is not None and cur > 0:
                K_new[:, :, :cur, :] = self.ctx_k[i][:, :, :cur, :]
                V_new[:, :, :cur, :] = self.ctx_v[i][:, :, :cur, :]
            self.ctx_k[i] = K_new
            self.ctx_v[i] = V_new
            self._ctx_cap[i] = new_cap

    def push_context(self, target_taps: mx.array, start_pos: int) -> None:
        """Ingest committed target hidden taps `[T, 4, H]` starting at `start_pos`."""
        T = int(target_taps.shape[0])
        if T == 0:
            return
        # When all 5 layers are sliding (window 2048 -> keep 2047), skip oldest rows before `fc`
        if self._all_sliding:
            keep = self._effective_window(0)
            if keep > 0 and T > keep:
                drop = T - keep
                target_taps = target_taps[drop:]
                start_pos = start_pos + drop
                T = keep

        flat = target_taps.reshape(T, len(self.target_layer_ids) * self.hidden_size)
        h_ctx = mx.fast.rms_norm(self.fc(flat, out_dtype=mx.bfloat16), self.hidden_norm, self.eps)

        kv_dim = self._kv_dim
        for i, L in enumerate(self.layers):
            kv = L["kv_proj"](h_ctx, out_dtype=mx.bfloat16)
            k = kv[:, :kv_dim].reshape(1, T, self.num_kv_heads, self.head_dim)
            v = kv[:, kv_dim:].reshape(1, T, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3).astype(mx.float16)
            k = mx.fast.rms_norm(k, L["k_norm"], self.eps).transpose(0, 2, 1, 3)
            k = mx.fast.rope(
                k, self.head_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=start_pos
            ).astype(mx.float16)

            cur = self._ctx_cur[i]
            win = self._effective_window(i)
            need = cur + T + self.block_size
            if win > 0 and cur + T > win + 256:
                if T >= win:
                    self._ensure_ctx_cap(i, win + self.block_size)
                    self.ctx_k[i][:, :, :win, :] = k[:, :, T - win :, :]
                    self.ctx_v[i][:, :, :win, :] = v[:, :, T - win :, :]
                    self._ctx_cur[i] = win
                    continue
                if cur > win and self.ctx_k[i] is not None:
                    shift = cur - win
                    K_old, V_old = self.ctx_k[i], self.ctx_v[i]
                    new_cap = max(self._ctx_cap[i], ((win + T + self.block_size + 255) // 256) * 256)
                    K_new = mx.zeros((1, self.num_kv_heads, new_cap, self.head_dim), dtype=mx.float16)
                    V_new = mx.zeros((1, self.num_kv_heads, new_cap, self.head_dim), dtype=mx.float16)
                    K_new[:, :, :win, :] = K_old[:, :, shift:cur, :]
                    V_new[:, :, :win, :] = V_old[:, :, shift:cur, :]
                    self.ctx_k[i], self.ctx_v[i], self._ctx_cap[i] = K_new, V_new, new_cap
                    cur = win
                    need = cur + T + self.block_size
            self._ensure_ctx_cap(i, need)
            self.ctx_k[i][:, :, cur : cur + T, :] = k
            self.ctx_v[i][:, :, cur : cur + T, :] = v
            self._ctx_cur[i] = cur + T
        self.ctx_len = start_pos + T

    def _get_mask_emb(self, embed_fn) -> mx.array:
        fid = id(embed_fn)
        if self._mask_emb_cache is None or self._mask_emb_cache[0] != fid:
            me = embed_fn(mx.array([self.mask_token_id], dtype=mx.int32))[0, 0, :].astype(mx.bfloat16)
            mx.eval(me)
            self._mask_emb_cache = (fid, me)
        return self._mask_emb_cache[1]

    def _apply_conv(self, x: mx.array, base_side: mx.array, delta: mx.array) -> mx.array:
        if self.conv_taps == 2:
            return _grouped_conv_t2_compiled(x, base_side, delta)
        L, H = x.shape
        xg = x.reshape(L, self.conv_num_groups, self.conv_group_size)
        coeff = base_side + delta[..., None]
        out = coeff[:, 0] * xg
        for t in range(1, self.conv_taps):
            shifted = mx.pad(xg[:-t], ((t, 0), (0, 0), (0, 0)))
            out = out + coeff[:, t] * shifted
        return out.reshape(L, H)

    def _run_backbone(self, anc_mx: mx.array, embed_fn, cap: int) -> mx.array:
        """Run the full bidirectional block (`B_len = self.block_size = 8`) and return post-norm `hidden [cap, H]`."""
        B_len = self.block_size
        anc_emb = embed_fn(anc_mx)[0, 0, :].astype(mx.bfloat16)
        mask_emb = self._get_mask_emb(embed_fn)
        masks = mx.broadcast_to(mask_emb[None, :], (B_len - 1, self.hidden_size))
        h = mx.concatenate([anc_emb[None, :], masks], axis=0)

        kv_dim = self._kv_dim
        off = self.ctx_len
        G = self.conv_num_groups
        T_conv = self.conv_taps

        for i, L in enumerate(self.layers):
            a = mx.fast.rms_norm(h, L["in_ln"], self.eps)
            ac = L["attn_conv_proj"](a, out_dtype=mx.bfloat16).reshape(B_len, 2, T_conv, G)
            a = self._apply_conv(a, L["attn_conv_in"], ac[:, 0, :, :])

            q = L["q_proj"](a, out_dtype=mx.bfloat16).reshape(1, B_len, self.num_heads, self.head_dim)
            kv = L["kv_proj"](a, out_dtype=mx.bfloat16)
            k = kv[:, :kv_dim].reshape(1, B_len, self.num_kv_heads, self.head_dim)
            v = kv[:, kv_dim:].reshape(1, B_len, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3).astype(mx.float16)

            q = mx.fast.rope(
                mx.fast.rms_norm(q, L["q_norm"], self.eps).transpose(0, 2, 1, 3),
                self.head_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=off,
            ).astype(mx.float16)
            k = mx.fast.rope(
                mx.fast.rms_norm(k, L["k_norm"], self.eps).transpose(0, 2, 1, 3),
                self.head_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=off,
            ).astype(mx.float16)

            cur = self._ctx_cur[i]
            self._ensure_ctx_cap(i, cur + B_len)
            self.ctx_k[i][:, :, cur : cur + B_len, :] = k
            self.ctx_v[i][:, :, cur : cur + B_len, :] = v

            if i in self.local_layers:
                win_total = self.window
                if self.global_window > 0:
                    win_total = min(win_total, self.global_window + B_len)
                if self.block_window:
                    ctx_vis = min(cur, max(0, win_total - B_len))
                    lo = cur - ctx_vis
                    mask = None
                else:
                    ctx_vis = min(cur, max(0, win_total - 1))
                    lo = cur - ctx_vis
                    if ctx_vis + B_len <= win_total:
                        mask = None
                    else:
                        q_idx = ctx_vis + mx.arange(B_len, dtype=mx.int32)[:, None]
                        k_idx = mx.arange(ctx_vis + B_len, dtype=mx.int32)[None, :]
                        mask = ((k_idx < ctx_vis) & ((q_idx - k_idx) < win_total)) | (k_idx >= ctx_vis)
            else:
                lo = max(0, cur - self.global_window) if self.global_window > 0 else 0
                mask = None

            K_all = self.ctx_k[i][:, :, lo : cur + B_len, :]
            V_all = self.ctx_v[i][:, :, lo : cur + B_len, :]
            attn_out = mx.fast.scaled_dot_product_attention(q, K_all, V_all, scale=self._sdpa_scale, mask=mask)
            attn_out = attn_out.transpose(0, 2, 1, 3).reshape(B_len, self._q_dim).astype(mx.bfloat16)
            attn_out = L["o_proj"](attn_out, out_dtype=mx.bfloat16)
            attn_out = self._apply_conv(attn_out, L["attn_conv_out"], ac[:, 1, :, :])
            h = h + attn_out

            m_in = mx.fast.rms_norm(h, L["post_ln"], self.eps)
            mc = L["mlp_conv_proj"](m_in, out_dtype=mx.bfloat16).reshape(B_len, 2, T_conv, G)
            m_in = self._apply_conv(m_in, L["mlp_conv_in"], mc[:, 0, :, :])
            mlp_out = L["down_proj"](_silu_mul_compiled(L["gate_up_proj"](m_in, out_dtype=mx.bfloat16)), out_dtype=mx.bfloat16)
            mlp_out = self._apply_conv(mlp_out, L["mlp_conv_out"], mc[:, 1, :, :])
            h = h + mlp_out

        return mx.fast.rms_norm(h[1 : 1 + cap], self.final_norm, self.eps)

    def _compute_lattice(
        self,
        anc_mx: mx.array,
        embed_fn,
        head_raw_topk_fn,
        cap: int,
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Run backbone + target head top-K + CandidateSelector -> `(cand_ids [cap, K], cand_ord [cap, K], scores [cap, K, K])`."""
        hidden = self._run_backbone(anc_mx, embed_fn, cap)  # [cap, H] bf16
        cand_ids, cand_ord, unary = head_raw_topk_fn(hidden, self.selector_top_k)  # [cap, K]
        unary = unary.astype(mx.float32)
        if self.selector_softcap_mode == "before_correction" and self.softcap > 0:
            unary = softcap(unary, self.softcap)

        K = int(cand_ids.shape[1])
        h_proj = self.sel_hidden_proj(hidden, out_dtype=mx.bfloat16)  # [cap, rank]
        anc_row = mx.broadcast_to(anc_mx.reshape(1, 1).astype(mx.int32), (1, K))
        pred_ids = mx.concatenate([anc_row, cand_ids[:-1]], axis=0)  # [cap, K]
        pre = self.sel_pred_cb(pred_ids).astype(mx.bfloat16) * h_proj[:, None, :]  # [cap, K, rank]
        suc = self.sel_succ_cb(cand_ids).astype(mx.bfloat16)  # [cap, K, rank]
        bilinear = pre @ suc.transpose(0, 2, 1)  # [cap, K, K]
        scores = unary[:, None, :] + bilinear.astype(mx.float32)
        if self.selector_softcap_mode == "after_correction" and self.softcap > 0:
            scores = softcap(scores, self.softcap)
        return cand_ids, cand_ord, scores

    def propose_gpu(
        self,
        anchor_tok: int | mx.array,
        embed_fn,
        head_raw_topk_fn,
        draft_len: int | None = None,
    ) -> mx.array:
        """Zero-sync GPU greedy block proposal returning `int32[draft_len]` (`[anchor, d1, ..., d_{draft_len-1}]`)."""
        n_toks = self.block_size if draft_len is None else max(2, min(int(draft_len), self.block_size))
        cap = n_toks - 1
        anc_mx = (
            anchor_tok.reshape(1).astype(mx.int32)
            if isinstance(anchor_tok, mx.array)
            else mx.array([int(anchor_tok)], dtype=mx.int32)
        )
        cand_ids, _, scores = self._compute_lattice(anc_mx, embed_fn, head_raw_topk_fn, cap)
        picks = _walk_greedy(scores, cand_ids)
        return mx.concatenate([anc_mx, picks], axis=0)

    def propose_sample_gpu(
        self,
        anchor_tok: int | mx.array,
        embed_fn,
        head_raw_topk_fn,
        draft_len: int | None = None,
        *,
        temp: float = 1.0,
    ) -> tuple[mx.array, mx.array, tuple[str, mx.array, mx.array, mx.array]]:
        """Zero-sync stochastic GPU proposal for exact Chen/Leviathan speculative sampling (`temp > 0`).

        Returns `(draft_ids [n_toks], draft_ord [cap], ("sparse", cand_ord [cap, K], q_rows [cap, K], q_d [cap]))`.
        """
        n_toks = self.block_size if draft_len is None else max(2, min(int(draft_len), self.block_size))
        cap = n_toks - 1
        anc_mx = (
            anchor_tok.reshape(1).astype(mx.int32)
            if isinstance(anchor_tok, mx.array)
            else mx.array([int(anchor_tok)], dtype=mx.int32)
        )
        cand_ids, cand_ord, scores = self._compute_lattice(anc_mx, embed_fn, head_raw_topk_fn, cap)
        uniforms = mx.random.uniform(shape=(cap,), dtype=mx.float32)
        picks, draft_ord, q_rows, q_d = _walk_sampled(scores, cand_ids, cand_ord, uniforms, temp)
        return mx.concatenate([anc_mx, picks], axis=0), draft_ord, ("sparse", cand_ord, q_rows, q_d)

    def propose_tree8_gpu(
        self,
        anchor_tok: int | mx.array,
        embed_fn,
        head_raw_topk_fn,
        topology: str = "4-3",
    ) -> mx.array:
        """Zero-sync GPU static tree proposal from the single-pass DFlash 2 lattice (matching `TREE_TOPOLOGIES`)."""
        if topology not in TREE_TOPOLOGIES:
            raise ValueError(f"Unknown tree topology {topology!r}; expected one of {tuple(TREE_TOPOLOGIES)}")
        parents = TREE_TOPOLOGIES[topology]
        T = len(parents)
        depths = [0] * T
        child_rank = [0] * T
        child_count = [0] * T
        for r in range(1, T):
            p = parents[r]
            depths[r] = depths[p] + 1
            child_rank[r] = child_count[p]
            child_count[p] += 1
        cap = max(depths)

        anc_mx = (
            anchor_tok.reshape(1).astype(mx.int32)
            if isinstance(anchor_tok, mx.array)
            else mx.array([int(anchor_tok)], dtype=mx.int32)
        )
        cand_ids, _, scores = self._compute_lattice(anc_mx, embed_fn, head_raw_topk_fn, cap)

        node_cidx: list[mx.array | None] = [None] * T
        parent_sorted: dict[int, mx.array] = {}
        toks: list[mx.array] = [anc_mx]
        for r in range(1, T):
            p = parents[r]
            slot = depths[r] - 1
            row_scores = scores[0, 0] if p == 0 else scores[slot, node_cidx[p]]
            if child_count[p] == 1:
                cidx = mx.argmax(row_scores).astype(mx.int32)
            else:
                if p not in parent_sorted:
                    parent_sorted[p] = mx.argsort(-row_scores).astype(mx.int32)
                cidx = parent_sorted[p][child_rank[r]]
            node_cidx[r] = cidx
            toks.append(cand_ids[slot, cidx].reshape(1).astype(mx.int32))
        return mx.concatenate(toks, axis=0)

    def propose_tree_sample_gpu(
        self,
        anchor_tok: int | mx.array,
        embed_fn,
        head_raw_topk_fn,
        topology: str = "4-2-1",
        *,
        temp: float = 1.0,
    ) -> tuple[mx.array, tuple[str, mx.array, mx.array, mx.array]]:
        """Zero-sync stochastic static-tree proposal for lossless `temp > 0` tree verification.

        Every node's children are an ordered sample WITHOUT replacement (Gumbel-top-c) from the node's own
        proposal `q_n = softmax(transition_scores / temp)` over its child slot's K candidates, which is what
        `generate.tree_rrs_walk` needs. Returns `(tokens [T], ("tree", child_cidx [T], q_nodes [T, K],
        cset_nodes [T, K]))`: `child_cidx[c]` is node `c`'s index in its parent's candidate set (-1 for the
        root); `q_nodes[n]` / `cset_nodes[n]` are the proposal and bucket-ordered candidate set of `n`'s
        children (zeros for leaves).
        """
        if topology not in TREE_TOPOLOGIES:
            raise ValueError(f"Unknown tree topology {topology!r}; expected one of {tuple(TREE_TOPOLOGIES)}")
        parents = TREE_TOPOLOGIES[topology]
        T = len(parents)
        depths = [0] * T
        child_rank = [0] * T
        child_count = [0] * T
        for r in range(1, T):
            p = parents[r]
            depths[r] = depths[p] + 1
            child_rank[r] = child_count[p]
            child_count[p] += 1
        cap = max(depths)
        inv_t = 1.0 / max(float(temp), 1e-5)

        anc_mx = (
            anchor_tok.reshape(1).astype(mx.int32)
            if isinstance(anchor_tok, mx.array)
            else mx.array([int(anchor_tok)], dtype=mx.int32)
        )
        cand_ids, cand_ord, scores = self._compute_lattice(anc_mx, embed_fn, head_raw_topk_fn, cap)
        K = int(cand_ids.shape[1])

        node_cidx: list[mx.array | None] = [None] * T
        rows: dict[int, mx.array] = {}  # parent node -> tempered logits of its children's proposal
        order: dict[int, mx.array] = {}  # parent node -> Gumbel-top-K order (ordered sampling w/o replacement)
        toks: list[mx.array] = [anc_mx]
        for r in range(1, T):
            p = parents[r]
            slot = depths[r] - 1
            if p not in rows:
                rows[p] = (scores[0, 0] if p == 0 else scores[slot, node_cidx[p]]) * inv_t
                u = mx.random.uniform(low=1e-7, high=1.0, shape=(K,), dtype=mx.float32)
                order[p] = mx.argsort(-(rows[p] - mx.log(-mx.log(u)))).astype(mx.int32)
            cidx = order[p][child_rank[r]]
            node_cidx[r] = cidx
            toks.append(cand_ids[slot, cidx].reshape(1).astype(mx.int32))

        zeros_q = mx.zeros((K,), dtype=mx.float32)
        zeros_c = mx.zeros((K,), dtype=mx.int32)
        q_nodes = mx.stack([mx.softmax(rows[n], axis=-1).astype(mx.float32) if n in rows else zeros_q for n in range(T)])
        cset_nodes = mx.stack([cand_ord[depths[n]].astype(mx.int32) if n in rows else zeros_c for n in range(T)])
        child_cidx = mx.stack([mx.array(-1, dtype=mx.int32)] + [node_cidx[r].astype(mx.int32) for r in range(1, T)])
        return mx.concatenate(toks, axis=0), ("tree", child_cidx, q_nodes, cset_nodes)

    def propose_best_first_tree_gpu(
        self,
        anchor_tok: int | mx.array,
        embed_fn,
        head_raw_topk_fn,
        n_nodes: int = 7,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
        """Zero-sync GPU dynamic best-first tree (`W = n_nodes + 1 <= 8`) from the full 7-slot DFlash 2 lattice.

        Returns `(tokens [W], parent [W], depth_u32 [W], mask_u32 [W], lag_i32 [W*4])`.
        """
        n_nodes = max(1, min(int(n_nodes), self.block_size - 1))
        cap = self.block_size - 1
        anc_mx = (
            anchor_tok.reshape(1).astype(mx.int32)
            if isinstance(anchor_tok, mx.array)
            else mx.array([int(anchor_tok)], dtype=mx.int32)
        )
        cand_ids, _, scores = self._compute_lattice(anc_mx, embed_fn, head_raw_topk_fn, cap)
        return _build_device_best_first_tree(cand_ids, scores, anc_mx, n_nodes)
