"""Profile Inkling-2-Mini decoding on Apple Silicon: where the time in each verify round goes.

Three layers, each a subcommand (`all` runs micro + stages + e2e):

  micro   The target model alone at fixed context lengths x verify widths T. For each (context, T):
          natural wall time, graph-build time vs eval time (async_eval disabled while building),
          custom Metal kernel launches per forward, distinct experts per layer visit, and peak memory.
          Context is real text (this repo's source) prefilled once and extended in place, so the
          largest context costs exactly one prefill. Prefill tok/s per segment is recorded too.

  stages  The same forwards with a sync after every kernel-level call: per-stage ms and an estimated
          GB/s against a measured bandwidth ceiling. Syncing serializes the GPU, so stage totals are
          higher than the micro wall time; use it for attribution, not absolute speed.

  e2e     Real speculative decoding (`stream_dspark`, serve defaults) on fixed prompts. Natural runs
          give true tok/s and acceptance; one extra attributed run times draft / verify / accept /
          commit / drafter-context per round (each forced to finish before the next starts).

The global KV format is fixed per process by `LAMQ_GLOBAL_KV`, so sweep it with separate runs:

  LAMQ_GLOBAL_KV=fp8 .venv/bin/python -m runtime_mlx.inkling.decode_profile all --out results/profile/fp8.json
  LAMQ_GLOBAL_KV=q4  .venv/bin/python -m runtime_mlx.inkling.decode_profile micro --contexts 512,32k,128k,200k \\
      --out results/profile/q4_long.json

For true GPU idle gaps between command buffers, wrap a micro run in Instruments:

  xcrun xctrace record --template 'Metal System Trace' --output /tmp/lamq.trace --launch -- \\
      .venv/bin/python -m runtime_mlx.inkling.decode_profile micro --contexts 8k --widths 5 --reps 10
"""
from __future__ import annotations

import argparse
import json
import re
import platform
import statistics
import sys
import time
import types
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator

import mlx.core as mx
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = "shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-11.2GB"
DEFAULT_DRAFTER = "shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-drafter"
DEFAULT_TAPS = (5, 23, 41, 48)
N_EXPERTS = 128


# ----------------------------------------------------------------------------- small helpers


def _now() -> float:
    return time.perf_counter()


def _sync() -> None:
    mx.synchronize()


def _arrays(obj: Any, out: list[mx.array] | None = None, depth: int = 0) -> list[mx.array]:
    """Flatten the mx.arrays in nested tuples / lists / dicts (not object attributes)."""
    if out is None:
        out = []
    if isinstance(obj, mx.array):
        out.append(obj)
    elif depth < 4 and isinstance(obj, (tuple, list)):
        for x in obj:
            _arrays(x, out, depth + 1)
    elif depth < 4 and isinstance(obj, dict):
        for x in obj.values():
            _arrays(x, out, depth + 1)
    return out


def _pct(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    return s[min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))]


def _summ(xs: list[float]) -> dict[str, float]:
    return {
        "median": round(statistics.median(xs), 3) if xs else 0.0,
        "p10": round(_pct(xs, 0.1), 3),
        "p90": round(_pct(xs, 0.9), 3),
        "n": len(xs),
    }


def _parse_len(s: str) -> int:
    s = s.strip().lower()
    if s.endswith("k"):
        return int(float(s[:-1]) * 1024)
    return int(s)


def _parse_list(s: str, fn: Callable[[str], Any] = _parse_len) -> list:
    return [fn(x) for x in s.split(",") if x.strip()]


def _gb(n_bytes: float) -> float:
    return n_bytes / 1e9


# ----------------------------------------------------------------------------- kernel launch counter
#
# Every custom kernel is built lazily by a `_make_*` factory calling `mx.fast.metal_kernel`, so patching it
# before the first forward wraps every kernel the model creates. Built-in MLX ops (matmul, concatenate,
# gathers, slice updates) are not custom kernels and are not counted.

class _KernelCounter:
    def __init__(self) -> None:
        self.on = False
        self.counts: Counter[str] = Counter()
        self._orig = None

    def install(self) -> None:
        if self._orig is not None:
            return
        self._orig = orig = mx.fast.metal_kernel
        counter = self

        def counting_metal_kernel(*a, **kw):
            kern = orig(*a, **kw)
            name = kw.get("name") or (a[0] if a else "?")

            def call(*ca, **ckw):
                if counter.on:
                    counter.counts[name] += 1
                return kern(*ca, **ckw)

            return call

        mx.fast.metal_kernel = counting_metal_kernel

    @contextmanager
    def counting(self) -> Iterator[Counter[str]]:
        self.counts = Counter()
        self.on = True
        try:
            yield self.counts
        finally:
            self.on = False


KERNELS = _KernelCounter()


@contextmanager
def _no_async_eval() -> Iterator[dict[str, int]]:
    """Make `mx.async_eval` a no-op and count `mx.eval` calls, so a forward only builds its graph."""
    orig_async, orig_eval = mx.async_eval, mx.eval
    seen = {"eval_calls": 0}

    def counting_eval(*a, **kw):
        seen["eval_calls"] += 1
        return orig_eval(*a, **kw)

    mx.async_eval = lambda *a, **kw: None
    mx.eval = counting_eval
    try:
        yield seen
    finally:
        mx.async_eval, mx.eval = orig_async, orig_eval


# ----------------------------------------------------------------------------- bandwidth ceiling


def measure_bandwidth(gb: float = 1.0, reps: int = 8) -> float:
    """Best-of-N read bandwidth (GB/s) of a full fp16 max-reduction, a practical ceiling for streaming kernels."""
    n = int(gb * 1e9) // 2
    x = mx.random.uniform(shape=(n,), dtype=mx.float16)
    mx.eval(x)
    best = float("inf")
    for _ in range(reps):
        _sync()
        t0 = _now()
        mx.eval(mx.max(x))
        _sync()
        best = min(best, _now() - t0)
    nbytes = x.nbytes
    del x
    mx.clear_cache()
    return round(_gb(nbytes) / best, 1)


# ----------------------------------------------------------------------------- corpus & prompts


def _repo_source_text() -> str:
    parts: list[str] = []
    roots = [REPO_ROOT / "runtime_mlx", REPO_ROOT / "runtime_cuda", REPO_ROOT]
    seen: set[Path] = set()
    for root in roots:
        if not root.exists():
            continue
        files = sorted(root.rglob("*.py")) if root != REPO_ROOT else sorted(root.glob("*.py"))
        for f in files:
            # Skip this profiler: it holds the recall prompt template, which must not leak into the haystack.
            if f in seen or f.name == Path(__file__).name or ".venv" in f.parts or "site-packages" in f.parts:
                continue
            seen.add(f)
            try:
                parts.append(f"\n\n# ===== FILE: {f.relative_to(REPO_ROOT)} =====\n" + f.read_text(errors="replace"))
            except OSError:
                continue
    return "".join(parts)


def build_corpus_ids(tok, need: int) -> tuple[list[int], bool]:
    """Real code tokens (this repo's source), repeated only if the repo is shorter than `need`."""
    ids = list(tok.encode(_repo_source_text()))
    repeated = False
    if len(ids) < need:
        repeated = True
        reps = need // max(len(ids), 1) + 1
        ids = (ids * reps)[:need]
    return ids, repeated


def _decode(tok, ids: list[int]) -> str:
    return tok.decode(ids)


def builtin_prompts(tok, corpus_ids: list[int]) -> dict[str, dict[str, Any]]:
    edit_src = (REPO_ROOT / "runtime_mlx" / "prompt_cache_disk.py").read_text().splitlines()[:150]
    edit_text = "\n".join(edit_src)
    edit_old, edit_new = "tensors", "snapshot_tensors"
    # Guard: the rename target must actually occur in the snippet (an absent target makes the model deliberate
    # instead of copying, which swings n-gram hit rates and tok/s by run-to-run luck).
    n_hits = len(re.findall(rf"\b{edit_old}\b", edit_text))
    if n_hits < 3:
        raise RuntimeError(f"code_edit prompt invalid: `{edit_old}` occurs {n_hits}x in the snippet")

    def ctx_text(n: int) -> str:
        return _decode(tok, corpus_ids[:n])

    prompts: dict[str, dict[str, Any]] = {
        "chat": {
            "messages": [{"role": "user", "content": "Explain how speculative decoding works and why it does not change the output distribution, in about 200 words."}],
            "max_tokens": 384,
        },
        "code_write": {
            "messages": [{"role": "user", "content": "Write a Python function that merges overlapping intervals in a list of (start, end) pairs, with a docstring and three test cases."}],
            "max_tokens": 512,
        },
        "code_edit": {
            "messages": [{"role": "user", "content": f"Rename the variable `{edit_old}` to `{edit_new}` everywhere in this code and return the complete updated code with no commentary.\n\n```python\n" + edit_text + "\n```"}],
            "max_tokens": 1024,
        },
    }
    for n in (8_000, 16_000, 24_000, 30_000, 60_000):
        prompts[f"agent_{n // 1000}k"] = {
            "lazy_messages": (lambda n=n: [{"role": "user", "content": "Here is part of a codebase:\n\n" + ctx_text(n) + "\n\nIn this code, what does `commit_tree_verify` do and when is it called? Answer briefly."}]),
            "max_tokens": 384,
        }

    # The passphrase is generated here (seeded, never written in any source file), so the haystack cannot contain it.
    words = ("amber", "falcon", "quartz", "cobalt", "lumen", "harbor", "violet", "ember", "summit", "glacier", "orchid", "zephyr")
    rng = np.random.default_rng(20261126)
    secret = f"{rng.choice(words)}-{rng.choice(words)}-{int(rng.integers(1000, 9999))}-{rng.choice(words)}"

    def recall_messages() -> list[dict[str, str]]:
        n = 200_000
        half = ctx_text(n // 2)
        rest = _decode(tok, corpus_ids[n // 2 : n])
        needle = f"\n# The deployment passphrase is: {secret}.\n"
        return [{"role": "user", "content": half + needle + rest + "\n\nWhat is the deployment passphrase mentioned in the code above? Reply with just the passphrase."}]

    prompts["recall_200k"] = {"lazy_messages": recall_messages, "max_tokens": 1024, "expect": secret}
    return prompts


def load_prompt_file(path: Path) -> dict[str, dict[str, Any]]:
    """JSONL: one object per line with `name` and either `messages` (chat list) or `prompt` (string)."""
    out: dict[str, dict[str, Any]] = {}
    for i, line in enumerate(path.read_text().splitlines()):
        if not line.strip():
            continue
        obj = json.loads(line)
        name = obj.get("name") or f"file_{i}"
        msgs = obj.get("messages") or [{"role": "user", "content": obj["prompt"]}]
        out[name] = {"messages": msgs, "max_tokens": int(obj.get("max_tokens", 384))}
    return out


# ----------------------------------------------------------------------------- model loading


def load_stack(args, need_drafter: bool):
    from ..runtime import resolve_path
    from . import load_inkling

    KERNELS.install()
    if args.mlx_cache_limit_mb is not None:
        mx.set_cache_limit(max(0, int(args.mlx_cache_limit_mb)) * 1024 * 1024)
    t0 = _now()
    model_path = resolve_path(args.model)
    outer, tok = load_inkling(model_path)
    inner = outer.inner
    drafter = None
    if need_drafter:
        drafter_path = resolve_path(args.drafter)
        try:  # newer runtimes auto-detect DSpark vs DFlash 2
            from . import load_drafter

            drafter = load_drafter(drafter_path, fallback_config=model_path / "config.json", global_window=args.drafter_window)
        except ImportError:
            from .drafter import DSparkDrafterMLX, resolve_drafter_files

            w_path, cfg_path = resolve_drafter_files(drafter_path, fallback_config=model_path / "config.json")
            drafter = DSparkDrafterMLX(w_path, cfg_path, global_window=args.drafter_window)
    if drafter is not None and args.extra_drafters:
        from . import load_drafter

        drafter = [drafter]
        for spec in args.extra_drafters.split(","):
            path, _, flag = spec.partition("@")
            kw = {"quantize": False} if flag == "bf16" else {}
            drafter.append(load_drafter(resolve_path(path), fallback_config=model_path / "config.json", global_window=args.drafter_window, **kw))
    return outer, inner, tok, drafter, round(_now() - t0, 2), str(model_path)


# ----------------------------------------------------------------------------- SDPA kernel toggle


def _set_kernels(v: dict[str, Any]) -> None:
    """Apply a variant's kernel toggles: mma (SDPA), rht (fused RHT-out), moe (0 = pre-retune M4 MoE dispatch), dense, osg8."""
    from . import fast_kernels as fk

    _set_mma(v.get("mma"))
    fk._RHT_OUT_FAST = bool(v.get("rht", 1))
    fk._MSG_GATE_FAST = bool(v.get("fuse", 1))  # fused message gates + paired K/V RHT
    fk._DENSE_STAGE_FAST = bool(v.get("dense", 1))  # lm_head M4 ntg + DenseStage rtr4 TG staging
    fk._O_SG8_FAST = bool(v.get("osg8", 1))  # o_stage sg8 at 6<=T<=8 on M4
    fk._MOE_OVERRIDE.pop("legacy", None)
    if v.get("moe", 1) == 0:
        fk._MOE_OVERRIDE["legacy"] = 1


def _reset_kernels() -> None:
    _set_kernels({})


def _set_mma(mode: Any) -> None:
    """Force the MMA SDPA path on (1) / off (0), or `None` to follow `LAMQ_SDPA_MMA`."""
    from . import fast_kernels as fk

    fk._SDPA_SPLIT_OVERRIDE.pop("mma", None)
    if mode is not None:
        fk._SDPA_SPLIT_OVERRIDE["mma"] = int(mode)


def _mma_modes(arg: str) -> list[Any]:
    return {"env": [None], "off": [0], "on": [1], "ab": [0, 1]}[arg]


# ----------------------------------------------------------------------------- layer 1: micro


def _verify_fn(inner, head: str):
    return inner.forward_all_ordered_logits if head == "ordered" else inner.forward_all_argmax


def _one_verify(inner, cache, corpus_ids: list[int], T: int, taps: tuple[int, ...], head: str, build_only: bool = False):
    """One verify-shaped forward of the next T corpus tokens, then keep 1 token (like a fully rejected draft).

    Returns `(build_s, eval_s, wall_s)`. With `build_only`, async_eval is disabled while the graph is
    built so `build_s` is pure Python/graph construction and `eval_s` is encode + GPU time.
    """
    p = cache.seq_len
    block = corpus_ids[p : p + T]
    if len(block) < T:
        raise RuntimeError("corpus exhausted; raise the corpus margin")
    fwd = _verify_fn(inner, head)
    _sync()
    cache.begin_spec_verify()
    t0 = _now()
    if build_only:
        with _no_async_eval() as seen:
            out = fwd(block, cache=cache, tap_visits=taps)
        t1 = _now()
        hidden_syncs = seen["eval_calls"]
    else:
        out = fwd(block, cache=cache, tap_visits=taps)
        t1 = _now()
        hidden_syncs = 0
    mx.eval(_arrays(out[0]), _arrays(out[2]) if len(out) > 2 else [])
    _sync()
    t2 = _now()
    cache.commit_spec_verify(1, T)
    mx.eval(cache.state)
    return t1 - t0, t2 - t1, t2 - t0, hidden_syncs


@contextmanager
def _record_experts(model_mod) -> Iterator[list[tuple[int, mx.array]]]:
    """Capture the routed expert ids of every MoE call during one forward."""
    rec: list[tuple[int, mx.array]] = []
    names = ("sigmoid_top8_norm_and_plan_fast", "sigmoid_top8_norm_fast")
    saved = {n: getattr(model_mod, n) for n in names}

    def wrap(fn):
        def inner(logits_f16, *a, **kw):
            res = fn(logits_f16, *a, **kw)
            rec.append((int(logits_f16.shape[0]), res[0]))
            return res

        return inner

    for n, fn in saved.items():
        setattr(model_mod, n, wrap(fn))
    try:
        yield rec
    finally:
        for n, fn in saved.items():
            setattr(model_mod, n, fn)


def _expert_stats(rec: list[tuple[int, mx.array]]) -> dict[str, float]:
    if not rec:
        return {}
    mx.eval([e for _, e in rec])
    uniq = []
    for _, e in rec:
        v = np.array(e).reshape(-1)
        uniq.append(len(np.unique(v[v < N_EXPERTS])))
    return {
        "moe_calls": len(rec),
        "distinct_experts_mean": round(float(np.mean(uniq)), 2),
        "distinct_experts_max": int(np.max(uniq)),
        "expert_reads_vs_T1": round(float(np.mean(uniq)) / 8.0, 2),
    }


def bench_context(inner, cache, corpus_ids, T, taps, args, model_mod, stage_prof=None) -> dict[str, Any]:
    head = args.head
    for _ in range(args.warmup):
        _one_verify(inner, cache, corpus_ids, T, taps, head)
    mx.reset_peak_memory()
    walls: list[float] = []
    for _ in range(args.reps):
        walls.append(_one_verify(inner, cache, corpus_ids, T, taps, head)[2] * 1e3)
    builds, evals, syncs = [], [], 0
    for _ in range(args.reps):
        b, e, _, s = _one_verify(inner, cache, corpus_ids, T, taps, head, build_only=True)
        builds.append(b * 1e3)
        evals.append(e * 1e3)
        syncs = max(syncs, s)
    with KERNELS.counting() as counts:
        _one_verify(inner, cache, corpus_ids, T, taps, head)
    launches = sum(counts.values())
    with _record_experts(model_mod) as rec:
        _one_verify(inner, cache, corpus_ids, T, taps, head)
    row: dict[str, Any] = {
        "context": cache.seq_len,
        "T": T,
        "wall_ms": _summ(walls),
        "build_ms": _summ(builds),
        "eval_after_build_ms": _summ(evals),
        "build_share_of_wall": round(statistics.median(builds) / max(statistics.median(walls), 1e-9), 3),
        "hidden_syncs_during_build": syncs,
        "custom_kernel_launches": launches,
        "top_kernels": counts.most_common(8),
        "peak_gb": round(_gb(mx.get_peak_memory()), 3),
        "active_gb": round(_gb(mx.get_active_memory()), 3),
        **_expert_stats(rec),
    }
    if stage_prof is not None:
        row["stages"] = stage_prof.profile(lambda: _one_verify(inner, cache, corpus_ids, T, taps, head), reps=args.stage_reps)
    return row


def run_micro(args, inner, tok, model_mod, bw_gbs: float, with_stages: bool) -> dict[str, Any]:
    from .generate import _prefill

    contexts = sorted(set(args.contexts))
    widths = sorted(set(args.widths))
    mma_modes = _mma_modes(args.mma)
    per_ctx_tokens = (args.warmup + 2 * args.reps + 2 + (args.stage_reps if with_stages else 0)) * len(widths) * len(mma_modes)
    need = max(contexts) + per_ctx_tokens * len(contexts) + 4096
    corpus_ids, repeated = build_corpus_ids(tok, need)
    taps = DEFAULT_TAPS
    stage_prof = StageProfiler(model_mod, bw_gbs) if with_stages else None

    cache = inner.make_cache()
    rows: list[dict[str, Any]] = []
    prefill_segments: list[dict[str, Any]] = []
    for ctx in contexts:
        pos = cache.seq_len
        if ctx > pos:
            _sync()
            t0 = _now()
            _, cache, _, _ = _prefill(inner, corpus_ids[pos:ctx], cache, ordered=False, prefill_chunk=args.prefill_chunk, pos0=pos, output_head=False)
            mx.eval(cache.state)
            _sync()
            dt = _now() - t0
            prefill_segments.append({"from": pos, "to": ctx, "s": round(dt, 2), "tok_s": round((ctx - pos) / dt, 1), "peak_gb": round(_gb(mx.get_peak_memory()), 3)})
            print(f"[micro] prefilled {pos:>7} -> {ctx:>7} in {dt:7.2f}s ({(ctx - pos) / dt:7.1f} tok/s)", flush=True)
            mx.clear_cache()
        for T, mma_mode in [(T, mm) for T in widths for mm in mma_modes]:
            _set_mma(mma_mode)
            try:
                row = bench_context(inner, cache, corpus_ids, T, taps, args, model_mod, stage_prof)
            finally:
                _set_mma(None)
            row["target_context"] = ctx
            row["mma"] = mma_mode
            rows.append(row)
            tag = "" if mma_mode is None else f" mma={mma_mode}"
            ab = ""
            if mma_mode == 1 and len(mma_modes) == 2 and rows[-2]["T"] == T and rows[-2].get("mma") == 0:
                ab = f" | {rows[-2]['wall_ms']['median'] / max(row['wall_ms']['median'], 1e-9):.3f}x vs mma=0"
            print(
                f"[micro] ctx {ctx:>7} T={T}{tag}: wall {row['wall_ms']['median']:7.2f} ms{ab} | build {row['build_ms']['median']:6.2f} ms "
                f"({row['build_share_of_wall'] * 100:4.1f}% of wall) | kernels {row['custom_kernel_launches']:4d} | "
                f"experts/visit {row.get('distinct_experts_mean', 0):5.1f} | peak {row['peak_gb']:.2f} GB",
                flush=True,
            )
            if "stages" in row:
                _print_stages(row["stages"])
    return {"corpus_tokens": len(corpus_ids), "corpus_repeated": repeated, "prefill": prefill_segments, "rows": rows}


# ----------------------------------------------------------------------------- layer 2: stages


class StageProfiler:
    """Wraps every kernel-level call the decoder makes with a sync before and after, and times it.

    Inputs are evaluated first (that time is "glue": built-in MLX ops between wrapped calls, e.g. the router
    matmul, slice updates, concatenates), then the call runs and its outputs are evaluated. Only the
    outermost wrapped call is timed, so nested wrapped calls are not double counted.
    """

    SKIP = {"_is_m4", "make_tree_spec", "build_fast_luts", "_f32"}
    EXTRA = ("rms_norm", "softcap", "block_attn_res", "message_gate", "unweighted_rms_norm")

    def __init__(self, model_mod, bw_gbs: float):
        from . import fast_kernels, kernels

        self.model_mod = model_mod
        self.fk = fast_kernels
        self.bw = bw_gbs
        self.active = False
        self.depth = 0
        self.ms: dict[str, float] = defaultdict(float)
        self.bytes: dict[str, float] = defaultdict(float)
        self.calls: Counter[str] = Counter()
        self.glue_ms = 0.0
        self.sync_floor_ms = self._measure_sync_floor()
        mods = {fast_kernels.__name__, kernels.__name__}
        self.fn_names = [
            n for n, o in vars(model_mod).items()
            if n not in self.SKIP and (
                (isinstance(o, types.FunctionType) and o.__module__ in mods)
                or n.endswith("_compiled")
                or n in self.EXTRA
            ) and callable(o)
        ]

    @staticmethod
    def _measure_sync_floor(n: int = 200) -> float:
        """Fixed cost (ms) of one synced call on a trivial input: subtracted from every timed call."""
        x = mx.zeros((2304,), dtype=mx.float16)
        mx.eval(x)
        ts = []
        for _ in range(n):
            mx.eval(x)
            _sync()
            t0 = _now()
            y = x * 1.0001
            mx.eval(y)
            _sync()
            ts.append((_now() - t0) * 1e3)
        return statistics.median(ts)

    # -- byte estimates (weights / KV actually streamed by the call)
    @staticmethod
    def _attr_bytes(obj, names) -> int:
        return sum(int(getattr(obj, n).nbytes) for n in names if isinstance(getattr(obj, n, None), mx.array))

    def _label_and_bytes(self, name: str, args: tuple, kw: dict, out: Any) -> tuple[str, float]:
        if name.startswith("DenseStage."):
            st = args[0]
            n_out = int(getattr(st, "total_out", 0))
            label = {8576: "qkv_stage", 2304: "o_stage"}.get(n_out, "lm_head" if n_out >= 100_000 else f"dense[{n_out}]")
            w_cached = kw.get("W_cached")
            b = int(w_cached.nbytes) if isinstance(w_cached, mx.array) else self._attr_bytes(st, ("codes", "scales", "levels", "signs_in"))
            return f"{label}.{name.split('.', 1)[1]}", b
        if name == "UnifiedMoESide.__call__":
            side = args[0]
            label = "moe_gate_up" if int(side.n_cols) == 2304 else "moe_down"
            eids = args[2] if len(args) > 2 else kw.get("eids_flat")
            v = np.array(eids).reshape(-1)
            uniq = len(np.unique(v[v < N_EXPERTS]))
            total = self._attr_bytes(side, ("codes", "scales", "nv_scales"))
            return label, total * uniq / N_EXPERTS
        if name == "gqa_relpos_sinks_sdpa_fast":
            kv_buf, T, kv_len, kv_cap, is_sliding = args[1], int(args[6]), int(args[7]), int(args[10]), bool(args[11])
            span = min(kv_len, 1024 + T) if is_sliding else kv_len
            frac = span / max(kv_cap, 1)
            b = int(kv_buf.nbytes) * frac
            sc = kw.get("kv_q4_scales")
            if isinstance(sc, mx.array):
                b += int(sc.nbytes) * frac
            return ("sdpa_sliding" if is_sliding else "sdpa_global"), b
        b = sum(int(a.nbytes) for a in _arrays(args)) + sum(int(a.nbytes) for a in _arrays(kw)) + sum(int(a.nbytes) for a in _arrays(out))
        return name, b

    def _wrap(self, name: str, fn):
        prof = self

        def timed(*args, **kw):
            if not prof.active or prof.depth > 0:
                return fn(*args, **kw)
            prof.depth += 1
            try:
                t0 = _now()
                mx.eval(_arrays(args), _arrays(kw))
                _sync()
                t1 = _now()
                out = fn(*args, **kw)
                mx.eval(_arrays(out))
                _sync()
                t2 = _now()
                label, b = prof._label_and_bytes(name, args, kw, out)
                prof.glue_ms += (t1 - t0) * 1e3
                prof.ms[label] += (t2 - t1) * 1e3
                prof.bytes[label] += b
                prof.calls[label] += 1
                return out
            finally:
                prof.depth -= 1

        timed.__wrapped__ = fn
        return timed

    @contextmanager
    def _installed(self):
        saved_fns = {n: getattr(self.model_mod, n) for n in self.fn_names}
        methods = [
            (self.fk.DenseStage, "matmul_rotated_f16"),
            (self.fk.DenseStage, "matmul_rotated_sg8_f16"),
            (self.fk.DenseStage, "matmul_rotated_f16_parts"),
            (self.fk.UnifiedMoESide, "__call__"),
        ]
        saved_m = [(cls, n, cls.__dict__[n]) for cls, n in methods if n in cls.__dict__]
        try:
            for n, fn in saved_fns.items():
                setattr(self.model_mod, n, self._wrap(n, fn))
            for cls, n, fn in saved_m:
                setattr(cls, n, self._wrap(f"{cls.__name__}.{n}", fn))
            yield
        finally:
            for n, fn in saved_fns.items():
                setattr(self.model_mod, n, fn)
            for cls, n, fn in saved_m:
                setattr(cls, n, fn)

    def profile(self, run_once: Callable[[], Any], reps: int = 3) -> dict[str, Any]:
        per_rep: list[dict[str, Any]] = []
        with self._installed():
            for _ in range(reps):
                self.ms.clear(); self.bytes.clear(); self.calls.clear(); self.glue_ms = 0.0
                self.active = True
                try:
                    wall = run_once()[2] * 1e3
                finally:
                    self.active = False
                per_rep.append({"wall": wall, "glue": self.glue_ms, "ms": dict(self.ms), "bytes": dict(self.bytes), "calls": dict(self.calls)})
        best = min(per_rep, key=lambda r: r["wall"])  # least-disturbed rep
        stages = []
        floor = self.sync_floor_ms
        est = {lab: max(ms - floor * best["calls"].get(lab, 0), 0.0) for lab, ms in best["ms"].items()}
        for label, gpu_ms in sorted(est.items(), key=lambda kv: -kv[1]):
            ms = best["ms"][label]
            b = best["bytes"].get(label, 0.0)
            gbs = _gb(b) / (gpu_ms / 1e3) if gpu_ms > 0 else 0.0
            stages.append({
                "stage": label,
                "calls": best["calls"].get(label, 0),
                "synced_ms": round(ms, 3),
                "ms": round(gpu_ms, 3),  # synced time minus the per-call sync floor: approximate GPU time
                "est_gb": round(_gb(b), 4),
                "est_gbs": round(gbs, 1),
                "pct_of_bw": round(100 * gbs / self.bw, 1) if self.bw else None,
            })
        return {
            "synced_wall_ms": round(best["wall"], 2),
            "glue_ms": round(best["glue"], 2),
            "sync_floor_ms_per_call": round(floor, 4),
            "est_gpu_ms_total": round(sum(est.values()), 2),
            "stages": stages,
        }


def _print_stages(st: dict[str, Any]) -> None:
    print(
        f"        stage timing (synced wall {st['synced_wall_ms']:.1f} ms, glue {st['glue_ms']:.1f} ms, "
        f"sync floor {st['sync_floor_ms_per_call'] * 1e3:.0f} us/call subtracted, est GPU total {st['est_gpu_ms_total']:.1f} ms):"
    )
    for s in st["stages"][:14]:
        pct = f"{s['pct_of_bw']:5.1f}%" if s["pct_of_bw"] is not None else "   - "
        print(f"          {s['stage']:<44} {s['calls']:4d}x {s['ms']:8.2f} ms  ~{s['est_gbs']:7.1f} GB/s ({pct} of ceiling)")


# ----------------------------------------------------------------------------- layer 3: e2e


class PhaseTimer:
    """Attributed mode: each phase call's outputs are evaluated before returning, so its time is its own."""

    def __init__(self) -> None:
        self.active = False
        self.ms: dict[str, float] = defaultdict(float)
        self.calls: Counter[str] = Counter()
        self._restore: list[Callable[[], None]] = []

    def _wrap(self, phase: str, fn, post: Callable[[tuple, Any], list] | None = None):
        timer = self

        def timed(*args, **kw):
            if not timer.active:
                return fn(*args, **kw)
            mx.eval(_arrays(args), _arrays(kw))
            _sync()
            t0 = _now()
            out = fn(*args, **kw)
            mx.eval(post(args, out) if post is not None else _arrays(out))
            _sync()
            timer.ms[phase] += (_now() - t0) * 1e3
            timer.calls[phase] += 1
            return out

        return timed

    def patch_attr(self, obj, name: str, phase: str, post=None) -> None:
        """Wrap `obj.name` (a class's function, a module's function, or an instance's bound method)."""
        if not hasattr(obj, name):
            return
        own = name in vars(obj)
        orig = vars(obj)[name] if own else getattr(obj, name)
        setattr(obj, name, self._wrap(phase, orig, post))

        def restore(obj=obj, name=name, orig=orig, own=own):
            if own:
                setattr(obj, name, orig)
            else:
                delattr(obj, name)  # drop the instance override so the class method shows through again

        self._restore.append(restore)

    def install(self, inner, drafter, gen_mod, model_mod) -> None:
        for n in ("propose_gpu", "propose_sample_gpu", "propose_tree8_gpu", "propose_best_first_tree_gpu"):
            self.patch_attr(drafter, n, "draft")
        self.patch_attr(drafter, "push_context", "drafter_ctx", post=lambda a, o: [x for x in (*drafter.ctx_k, *drafter.ctx_v, drafter.f_rnn) if x is not None])
        for n in ("forward_all_argmax", "forward_all_ordered_logits", "forward_argmax", "forward_ordered_logits"):
            self.patch_attr(inner, n, "verify")
        for n in ("verify_spec_sample_gpu", "verify_margin_greedy_gpu", "_sample_ordered_gpu"):
            self.patch_attr(gen_mod, n, "accept")
        cache_cls = model_mod.Inkling2Cache
        for n in ("commit_spec_verify", "commit_tree_verify"):
            self.patch_attr(cache_cls, n, "commit", post=lambda a, o: a[0].state)

    def uninstall(self) -> None:
        while self._restore:
            self._restore.pop()()


def run_e2e(args, outer, inner, tok, drafter, model_mod) -> dict[str, Any]:
    drafters = drafter if isinstance(drafter, list) else [drafter]
    drafter = drafters[0]
    from ..runtime import _eos_ids, encode_messages
    from . import generate as gen_mod
    from .generate import PromptCache, stream_dspark

    names = _parse_list(args.prompts, str)
    need_ctx = 200_000 if "recall_200k" in names else (60_000 if "agent_60k" in names else 30_000)  # covers agent_8k..30k
    corpus_ids, _ = build_corpus_ids(tok, need_ctx + 1024)
    prompts = builtin_prompts(tok, corpus_ids)
    if args.prompts_file:
        extra = load_prompt_file(Path(args.prompts_file))
        prompts.update(extra)
        names = names + [n for n in extra if n not in names]
    eos = _eos_ids(tok)
    results: list[dict[str, Any]] = []

    variants = _parse_variants(args.variants) if args.variants else None

    def run_once(ids, max_tokens, pc, timer: PhaseTimer | None, draft_len: int | None = None, short_draft_len: int | None = None,
                 spec_threshold: float | None = None, short_until: int | None = None, drf: int = 0,
                 tree: str | None = None) -> tuple[dict[str, Any], list[int]]:
        stats: dict[str, Any] = {}
        out_ids: list[int] = []
        gen = stream_dspark(
            outer, drafters[drf], ids, max_tokens=max_tokens, eos_ids=eos, adaptive=True, tree=tree,
            draft_len=draft_len or args.draft_len, short_draft_len=short_draft_len if short_draft_len is not None else args.short_draft_len,
            short_draft_until=short_until if short_until is not None else args.short_draft_until,
            spec_threshold=spec_threshold if spec_threshold is not None else args.spec_threshold, temp=args.temp, top_p=args.top_p,
            ngram=not args.no_ngram, max_thinking_tokens=args.max_thinking_tokens, stats_out=stats,
            prefill_chunk=args.prefill_chunk, prompt_cache=pc,
        )
        for chunk in gen:
            if timer is not None:
                timer.active = True  # start attributing after prefill + first token
            out_ids.extend(chunk)
        if timer is not None:
            timer.active = False
        return stats, out_ids

    for name in names:
        if name in prompts and "expect" in prompts[name]:
            assert prompts[name]["expect"] not in _decode(tok, corpus_ids), "recall secret leaked into the corpus"
        if name not in prompts:
            print(f"[e2e] unknown prompt {name!r}; known: {sorted(prompts)}", file=sys.stderr)
            continue
        spec = prompts[name]
        msgs = spec["messages"] if "messages" in spec else spec["lazy_messages"]()
        ids = encode_messages(tok, msgs, thinking=not args.no_thinking)
        max_tokens = args.max_tokens or spec["max_tokens"]
        pc = PromptCache(max_entries=1, min_tokens=256) if not args.no_prompt_reuse else None
        if variants is not None:
            pcs = {i: (PromptCache(max_entries=1, min_tokens=256) if not args.no_prompt_reuse else None) for i in range(len(drafters))}
            results.append(_run_variants(name, ids, max_tokens, pcs, variants, run_once, tok, args, expect=spec.get("expect")))
            del pcs
            del pc
            mx.clear_cache()
            continue
        natural = []
        for rep in range(args.e2e_reps):
            mx.random.seed(args.seed + rep)
            mx.reset_peak_memory()
            stats, _ = run_once(ids, max_tokens, pc, None)
            natural.append(stats)
            print(
                f"[e2e] {name:<12} rep {rep}: {stats.get('decode_tok_s', 0):6.2f} tok/s | {stats.get('tokens_per_check', 0):4.2f} tok/round | "
                f"median round {stats.get('median_round_ms', 0):6.2f} ms | prompt {len(ids)} tok ({stats.get('prompt_cached_tokens', 0)} cached) "
                f"| prefill {stats.get('prompt_s', 0):.2f}s | ngram rounds {stats.get('ngram_rounds', 0)}",
                flush=True,
            )
        timer = PhaseTimer()
        timer.install(inner, drafter, gen_mod, model_mod)
        try:
            mx.random.seed(args.seed)
            att_stats, _ = run_once(ids, max_tokens, pc, timer)
        finally:
            timer.uninstall()
        rounds = max(int(att_stats.get("rounds", 0)) + int(att_stats.get("serial_steps", 0)), 1)
        decode_ms = float(att_stats.get("rounds_s", 0.0)) * 1e3
        phase_total = sum(timer.ms.values())
        phases = {p: {"ms_per_round": round(ms / rounds, 3), "share": round(ms / max(decode_ms, 1e-9), 3), "calls": timer.calls[p]} for p, ms in sorted(timer.ms.items(), key=lambda kv: -kv[1])}
        phases["other_python"] = {"ms_per_round": round((decode_ms - phase_total) / rounds, 3), "share": round((decode_ms - phase_total) / max(decode_ms, 1e-9), 3)}
        nat_tps = [s.get("decode_tok_s", 0.0) for s in natural]
        nat_med = statistics.median(nat_tps) if nat_tps else 0.0
        att_tps = float(att_stats.get("decode_tok_s") or 0.0)
        row = {
            "prompt": name,
            "prompt_tokens": len(ids),
            "max_tokens": max_tokens,
            "natural": natural,
            "natural_tok_s": _summ(nat_tps),
            "attributed_tok_s": att_stats.get("decode_tok_s"),
            "attributed_rounds": rounds,
            "phases": phases,
            # natural / serialized speed: how much the async draft/verify overlap is worth today
            "pipelining_gain": round(nat_med / att_tps, 3) if att_tps > 0 else None,
        }
        results.append(row)
        print(f"[e2e] {name:<12} attributed ({rounds} rounds, {att_stats.get('decode_tok_s', 0):.2f} tok/s serialized):")
        for p, v in phases.items():
            print(f"        {p:<14} {v['ms_per_round']:8.2f} ms/round  ({v['share'] * 100:5.1f}%)")
        del pc
        mx.clear_cache()
    return {"rows": results}


def _parse_variants(spec: str) -> list[dict[str, Any]]:
    """`"mma=0:dl=4,mma=1:dl=4,mma=1:dl=5"` -> `[{"mma": 0, "dl": 4}, ...]`."""
    out = []
    for item in spec.split(","):
        v: dict[str, Any] = {}
        for kv in item.split(":"):
            k, val = kv.split("=")
            val = val.strip()
            v[k.strip()] = int(val) if val.lstrip("-").isdigit() else val  # e.g. tree=4-2-1
        out.append(v)
    return out


def _variant_name(v: dict[str, Any]) -> str:
    return ":".join(f"{k}={val}" for k, val in v.items())


def _final_answer(text: str) -> str:
    """Text after the last end-of-thinking marker (the visible answer), or the whole text if there is none."""
    for marker in ("<|content_text|>", "</think>"):  # Inkling: thinking ends with <|end_message|><|message_model|><|content_text|>
        if marker in text:
            text = text.rsplit(marker, 1)[1]
    return text.strip()


def _run_variants(name, ids, max_tokens, pc, variants, run_once, tok, args, expect: str | None = None) -> dict[str, Any]:
    """Interleave variants inside every rep (same seed per rep) so drift and thermals hit all of them equally."""
    per: dict[str, list[dict[str, Any]]] = {_variant_name(v): [] for v in variants}
    texts: dict[str, list[str]] = {_variant_name(v): [] for v in variants}
    correct: dict[str, list[bool]] = {_variant_name(v): [] for v in variants}
    for rep in range(args.e2e_reps):
        for v in variants:
            vn = _variant_name(v)
            _set_kernels(v)
            try:
                mx.random.seed(args.seed + rep)
                mx.reset_peak_memory()
                drf = int(v.get("drf", 0))
                stats, out_ids = run_once(
                    ids, max_tokens, pc[drf] if isinstance(pc, dict) else pc, None, draft_len=v.get("dl"), short_draft_len=v.get("sdl"),
                    spec_threshold=(v["thr"] / 100.0) if "thr" in v else None, short_until=v.get("sdu"), drf=drf,
                    tree=v.get("tree"),
                )
            finally:
                _reset_kernels()
            per[vn].append(stats)
            full = tok.decode(out_ids)
            texts[vn].append(full[-400:])
            ok = None
            if expect is not None:
                ok = expect in _final_answer(full)
                correct[vn].append(ok)
            print(
                f"[e2e] {name:<12} rep {rep} {vn:<14}: {stats.get('decode_tok_s', 0):6.2f} tok/s | {stats.get('tokens_per_check', 0):4.2f} tok/round | "
                f"median round {stats.get('median_round_ms', 0):6.2f} ms | {stats.get('tokens', 0)} tok | ngram rounds {stats.get('ngram_rounds', 0)} "
                f"| short rounds {stats.get('short_draft_rounds', 0)} "
                f"| peak {stats.get('peak_gb', 0):.2f} GB" + ("" if ok is None else f" | answer {'CORRECT' if ok else 'WRONG'}"),
                flush=True,
            )
    summary = {}
    base = None
    for vn, runs in per.items():
        tps = [r.get("decode_tok_s", 0.0) for r in runs]
        tpr = [r.get("tokens_per_check", 0.0) for r in runs]
        rnd = [r.get("median_round_ms", 0.0) for r in runs]
        med = statistics.median(tps) if tps else 0.0
        base = med if base is None else base
        summary[vn] = {
            "tok_s": _summ(tps),
            "tokens_per_round": _summ(tpr),
            "median_round_ms": _summ(rnd),
            "speedup_vs_first": round(med / base, 3) if base else None,
            **({"recall_correct": f"{sum(correct[vn])}/{len(correct[vn])}"} if expect is not None else {}),
        }
        print(
            f"[e2e] {name:<12} {vn:<14} median {med:6.2f} tok/s ({summary[vn]['speedup_vs_first']:.3f}x vs first) | "
            f"{statistics.median(tpr):.2f} tok/round | round {statistics.median(rnd):.2f} ms",
            flush=True,
        )
    return {"prompt": name, "prompt_tokens": len(ids), "max_tokens": max_tokens, "variants": summary, "runs": per, "text_tail": texts}


# ----------------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("layer", choices=("micro", "stages", "e2e", "all"))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--drafter", default=DEFAULT_DRAFTER)
    ap.add_argument("--extra-drafters", default=None, help="comma list of extra drafter paths (suffix @bf16 = no quantization); variant key drf=N picks one (0 = --drafter)")
    ap.add_argument("--out", default=None, help="write the full JSON report here")
    # micro / stages
    ap.add_argument("--contexts", type=_parse_list, default=_parse_list("512,8k,32k,64k"), help="context lengths, e.g. 512,8k,32k,64k,128k,200k")
    ap.add_argument("--widths", type=lambda s: _parse_list(s, int), default=[1, 4, 5, 8], help="verify widths T")
    ap.add_argument("--head", choices=("ordered", "argmax"), default="ordered", help="ordered = temp>0 verify path, argmax = greedy")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--stage-reps", type=int, default=3)
    # e2e
    ap.add_argument("--prompts", default="chat,code_write,code_edit,agent_30k", help="built-ins: chat, code_write, code_edit, agent_30k, agent_60k, recall_200k")
    ap.add_argument("--prompts-file", default=None, help="extra JSONL prompts: {name, messages|prompt, max_tokens}")
    ap.add_argument("--e2e-reps", type=int, default=3)
    ap.add_argument("--variants", default=None, help="e2e A/B, interleaved per rep, e.g. mma=0:rht=0:moe=0:dl=4,mma=1:dl=4:sdl=6 (keys mma/rht/moe/fuse/dl/sdl, thr = spec threshold x100, sdu = short-draft-until; first = baseline)")
    ap.add_argument("--mma", choices=("env", "off", "on", "ab"), default="env", help="micro: SDPA kernel; ab = old and MMA at every point")
    ap.add_argument("--max-tokens", type=int, default=None, help="override every prompt's max_tokens")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--draft-len", type=int, default=4)
    ap.add_argument("--spec-threshold", type=float, default=0.65)
    ap.add_argument("--short-draft-len", type=int, default=0, help="0 = off (profiler default, so dl variants stay pure); sdl=N per variant")
    ap.add_argument("--short-draft-until", type=int, default=16384)
    ap.add_argument("--no-ngram", action="store_true")
    ap.add_argument("--max-thinking-tokens", type=int, default=None)
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--no-prompt-reuse", action="store_true", help="re-prefill every rep instead of reusing an in-memory snapshot")
    # serve-equivalent memory settings
    ap.add_argument("--prefill-chunk", type=int, default=1024)
    ap.add_argument("--drafter-window", type=int, default=4096)
    ap.add_argument("--mlx-cache-limit-mb", type=int, default=512)
    ap.add_argument("--bw-gb", type=float, default=1.0, help="size of the bandwidth-ceiling probe")
    args = ap.parse_args(argv)

    from . import model as model_mod

    do_micro = args.layer in ("micro", "stages", "all")
    do_stages = args.layer in ("stages", "all")
    do_e2e = args.layer in ("e2e", "all")

    bw_start = measure_bandwidth(args.bw_gb)
    print(f"[profile] read-bandwidth ceiling {bw_start} GB/s", flush=True)
    outer, inner, tok, drafter, load_s, model_path = load_stack(args, need_drafter=do_e2e)
    print(f"[profile] loaded {model_path} in {load_s}s, global KV = {inner.cfg.global_kv_mode}", flush=True)

    report: dict[str, Any] = {
        "meta": {
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "device": mx.device_info().get("device_name"),
            "architecture": mx.device_info().get("architecture"),
            "memory_gb": round(_gb(mx.device_info().get("memory_size", 0)), 1),
            "macos": platform.mac_ver()[0],
            "mlx": mx.__version__,
            "model": model_path,
            "global_kv": inner.cfg.global_kv_mode,
            "args": {k: v for k, v in vars(args).items()},
            "bandwidth_gbs_start": bw_start,
            "load_s": load_s,
        }
    }
    if do_micro:
        report["micro"] = run_micro(args, inner, tok, model_mod, bw_start, with_stages=do_stages)
    if do_e2e:
        report["e2e"] = run_e2e(args, outer, inner, tok, drafter, model_mod)
    bw_end = measure_bandwidth(args.bw_gb)
    report["meta"]["bandwidth_gbs_end"] = bw_end
    drift = (bw_end - bw_start) / max(bw_start, 1e-9)
    print(f"[profile] bandwidth end {bw_end} GB/s ({drift * 100:+.1f}% vs start{'  <-- likely throttling/contention, rerun' if drift < -0.08 else ''})")
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, default=str))
        print(f"[profile] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
