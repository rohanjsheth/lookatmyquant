# 24 GB Apple Silicon Setup Guide (M4 / M5) — Inkling-2-Mini `11.2GB v5`

Turnkey setup guide for running **Inkling-2-Mini (`11.2GB` Fast-Refresh v5)** locally on a **24 GB Apple Silicon Mac (M4 / M4 Pro / M5 / M5 Pro)** with zero swap growth up to **200k context**, vision support, and optional `omp` / OpenAI-compatible client integration.

> **For AI coding agents pointed at this repo:** follow Steps 1–4 below in order, run Step 5 to verify, and check the M5 tuning note in Step 6 if on an M5 chip.

---

## Why `11.2GB v5` + `m4-pro-opts`
- **Model:** `shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-11.2GB` (`11.16 GB` weights, 3.43 bpp) + `incoai/Inkling-2-Mini-DFlash2` (5-layer DFlash 2 drafter, 990 MB BF16 on disk, quantized to ~260 MB 4-bit on load). The stock `shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-drafter` (179 MB 4-bit DSpark) still works with the same flags; at `temp=1.0` DFlash 2 measured 1.14x on chat, 1.08x at 30k agent context and about even on code / 60k (`results/profile/fp8_drafter_h2h.json`).
- **Measured on M4 Pro 24 GB (`m4-pro-opts`):**
  - **Quality:** **96.7%** GSM8K (`194/200`) + HumanEval strict (`158/164`) with `--max-thinking-tokens 960` — surpassing the 18.89 GB BF16 teacher (`95.7%`).
  - **Speed (`temp=1.0`, awake):** **37–59 tok/s** short/code edits, **29–44 tok/s** at 30k–45k agent context, **19–29 tok/s** at 60k (**0.4–0.6s** NVMe cache reload), **18–19 tok/s** at 90k (`fp8`), **14.6 tok/s** at 200k (`q4`, **5/5 recall**).
  - **Memory:** **13.3 GB** short, **14.1–15.9 GB** at 60k (`fp8`), **16.7 GB** at 90k (`fp8`), **17.4 GB** at 200k (`q4`) — **0 MB swap growth**.
- **Branch optimizations (`m4-pro-opts`):**
  - `--draft-len 4` + `--spec-threshold 0.65` (confidence-gated verify width staying on the fast `t_cap=4` fused SDPA kernel)
  - `--ngram` (lossless hybrid prompt-lookup drafting — up to ~59 tok/s on code edits)
  - `--drafter-window 4096` (caps drafter layer-1 KV to ~16 MB instead of ~820 MB at 200k)
  - `--prompt-cache 0 --prompt-cache-dir ~/.cache/lamq-kv` (disk-only NVMe KV cache: 0 idle RAM snapshots, survives restarts)
  - `--mlx-cache-limit-mb 512` + `--prefill-chunk 1024` (prevents MLX Metal buffer pool from forcing macOS swap)
  - `MAX_REQUEST_BYTES = 8 MiB` (supports 200k–262k JSON payloads without HTTP 413)
  - Native MLX 8-bit vision tower + image-hashed NVMe cache

---

## 1. Clone & Install

Requires macOS on Apple Silicon (arm64) and Python `>= 3.10` (`uv` recommended, or standard `python3 -m venv`).

```zsh
git clone -b m4-pro-opts https://github.com/rohanjsheth/lookatmyquant.git ~/lookatmyquant
cd ~/lookatmyquant

# Option A: uv (fastest)
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e .

# Option B: standard venv + pip
# python3 -m venv .venv
# .venv/bin/pip install -e .
```

Verify the install and Metal GPU access:

```zsh
~/lookatmyquant/.venv/bin/python -c "import mlx.core as mx; print(mx.__version__, mx.default_device())"
~/lookatmyquant/.venv/bin/lamq serve --help
```

*(Note: on first `lamq serve` launch, Hugging Face Hub automatically downloads ~11.4 GB for the `11.2GB` model + `drafter` into `~/.cache/huggingface/hub/`.)*

---

## 2. Shell Functions (`~/.zshrc`)

Add the following to `~/.zshrc` (then run `source ~/.zshrc`):

```zsh
# LookAtMyQuant Inkling-2-Mini 11.2GB v5 (24 GB Apple Silicon)
_lamq_serve() {
  local -a cmd=(~/lookatmyquant/.venv/bin/lamq serve "shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-$1"
    --drafter incoai/Inkling-2-Mini-DFlash2
    --port 8080 --context 262144 --max-tokens 32768
    --prompt-cache 0 --prompt-cache-dir ~/.cache/lamq-kv --prompt-cache-gb 24
    --prefill-chunk 1024 --draft-len 4 --spec-threshold 0.65 --ngram --drafter-window 4096 --mlx-cache-limit-mb 512
    --model-id inkling-2-mini --temp 1.0 --top-p 1.0 "${@:2}")
  if [[ "$LAMQ_EXEC" == "1" ]]; then
    LAMQ_GLOBAL_KV=${LAMQ_GLOBAL_KV:-fp8} exec "${cmd[@]}"
  else
    LAMQ_GLOBAL_KV=${LAMQ_GLOBAL_KV:-fp8} "${cmd[@]}"
  fi
}
ink-serve()      { _lamq_serve 11.2GB "$@"; }                    # fp8 KV (daily default, 0-150k)
ink-serve-long() { LAMQ_GLOBAL_KV=q4 _lamq_serve 11.2GB "$@"; }  # q4 KV (150k-256k+ or heavy multitasking)
ink-serve-200k() { ink-serve-long "$@"; }
```

### Usage (Standalone OpenAI / Anthropic / Responses API on `http://127.0.0.1:8080/v1`)
```zsh
ink-serve                                # daily coding (fp8 KV, uncapped thinking)
ink-serve --max-thinking-tokens 1024     # snappier agent/tool loops
ink-serve --ui                           # also serves a built-in browser chat UI at http://127.0.0.1:8080/
ink-serve-long                           # q4 KV for 150k-256k+ or alongside Docker/Chrome
```

---

## 3. Optional: `omp` CLI Agent Integration

If you use `omp`, add the provider to `~/.omp/agent/models.yml`:

```yaml
providers:
  lamq:
    baseUrl: http://127.0.0.1:8080/v1
    api: openai-completions
    auth: none
    models:
      - id: inkling-2-mini
        name: Inkling-2-Mini (local, LookAtMyQuant)
        api: openai-completions
        reasoning: true
        input: [text, image]
        cost:
          input: 0
          output: 0
          cacheRead: 0
          cacheWrite: 0
        contextWindow: 262144
        maxTokens: 32768
        compat:
          supportsStore: false
          supportsDeveloperRole: false
          supportsReasoningEffort: true
          reasoningDisableMode: none-effort
          supportsUsageInStreaming: true
          maxTokensField: max_tokens
```

And add these auto-start/stop wrappers to `~/.zshrc`:

```zsh
_omp_local_run() {
  local serve_fn="$1" default_cap="$2"; shift 2
  local cap="${LAMQ_THINK_CAP:-$default_cap}"
  local srv_pid="" log="/tmp/lamq-serve.log"
  local -a extra=()
  [[ -n "$cap" ]] && extra=(--max-thinking-tokens "$cap")
  {
    if ! curl -sf http://127.0.0.1:8080/health >/dev/null 2>&1; then
      echo "Starting $serve_fn${cap:+ (max-thinking-tokens=$cap)} (log: $log)..."
      LAMQ_EXEC=1 "$serve_fn" "${extra[@]}" >"$log" 2>&1 &!
      srv_pid=$!
      for _ in {1..120}; do
        if curl -sf http://127.0.0.1:8080/health >/dev/null 2>&1; then break; fi
        if ! kill -0 "$srv_pid" 2>/dev/null; then
          echo "lamq serve failed to start (see $log):" >&2; tail -n 20 "$log" >&2; return 1
        fi
        sleep 0.5
      done
    fi
    command omp --model lamq/inkling-2-mini --approval-mode=always-ask "$@"
  } always {
    if [[ -n "$srv_pid" ]]; then
      kill "$srv_pid" 2>/dev/null
      wait "$srv_pid" 2>/dev/null
    fi
  }
}
omp-local-flash() { _omp_local_run ink-serve      1024 "$@"; }
omp-local-pro()   { _omp_local_run ink-serve      ""   "$@"; }
omp-local-long()  { _omp_local_run ink-serve-long ""   "$@"; }
omp-local()       { omp-local-pro "$@"; }
omp() {
  case "$1" in
    local-flash) shift; omp-local-flash "$@" ;;
    local-pro)   shift; omp-local-pro   "$@" ;;
    local-long)  shift; omp-local-long  "$@" ;;
    local)       shift; omp-local-pro   "$@" ;;
    *)           command omp "$@" ;;
  esac
}
```

---

## 4. Optional: Slightly Higher GPU Wired Limit (24 GB Macs)

macOS defaults to `iogpu.wired_limit_mb=19456` (~19.0 GB) on 24 GB Macs. Everything above — including **200k `q4` at `17.4 GB` peak** — already fits under the default `19456`, so this is optional, but gives extra headroom for `fp8` above 100k (resets on reboot):

```zsh
sudo sysctl iogpu.wired_limit_mb=20992
```

---

## 5. Quick Smoke Test

Run in one terminal:
```zsh
ink-serve
```
Then verify in another terminal:
```zsh
curl -s http://127.0.0.1:8080/health
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"inkling-2-mini","messages":[{"role":"user","content":"Reply with OK and 2+2."}],"max_tokens":64,"reasoning_effort":"none"}'
```
Run the test suite:
```zsh
~/lookatmyquant/.venv/bin/python ~/lookatmyquant/runtime_mlx/test_server.py
```

---

## 6. Apple M5 (24 GB) Notes

Everything above works identically on a **24 GB M5 / M5 Pro**, with two M5-specific notes:
1. **M5 Neural Accelerators auto-enable:** `runtime_mlx/inkling/fast_kernels.py` detects M5 `MetalPerformancePrimitives` (`mpp::tensor_ops::matmul2d`) automatically, giving **~2.5–4× faster prefill** out of the box.
2. **Draft length (`--draft-len`) A/B on M5:**
   - Keep all 24 GB memory flags (`11.2GB` model, `LAMQ_GLOBAL_KV=fp8`, `--mlx-cache-limit-mb 512`, `--prefill-chunk 1024`, `--drafter-window 4096`, `--ngram`, `--prompt-cache 0 --prompt-cache-dir ~/.cache/lamq-kv`).
   - Because M5 Neural Accelerators make wider draft verification cheaper than M4, try comparing `--draft-len 4 --spec-threshold 0.65` vs dropping `--draft-len 4` (default adaptive `6..8`) — especially on **M5 Pro (`307 GB/s`)**, adaptive or `--draft-len 6` may decode even faster! *(On **base M5 (`153 GB/s`)**, decode is memory-bandwidth bound at ~22–30 tok/s while prefill is ~2.5× faster than M4 Pro.)*
3. **Session tip:** Keep `reasoning_effort` fixed within a session (switching `none ↔ medium` mid-chat changes the system header token and invalidates the NVMe prefix cache); tune response latency via `--max-thinking-tokens` instead.
