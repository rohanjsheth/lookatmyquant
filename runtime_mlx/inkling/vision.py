"""Native Inkling-2-Mini Vision Tower & Image Preprocessor in Apple Silicon MLX.

Architecture (`config.json["vision_config"]`):
  - Dynamic-resolution 40x40 tiling (padded with -1 before normalization; RGBA composited on 8x8 checkerboard)
  - 20x20 native patch embedding -> 2x2 spatial tiles (4 patches per merged image token)
  - Bilinear-interpolated 2D learned position embeddings (`posemb_grid_size=32`, `align_corners=False`)
  - Learned CLS token + 2D RoPE (`rope_theta=10000`, interleaved pair rotation on `[x, y]` coords + 1, `[0, 0]` for CLS)
  - 23-layer Pre-LN ViT with LayerScale (`ls_1.gamma`, `ls_2.gamma`) and GELU MLP (`1024 -> 4096 -> 1024`)
  - 2x2 spatial concat (`4096`) -> 2-layer bias-free GELU projector (`4096 -> 4096 -> 2304`)

Weights:
  - Contiguous 636.51 MB BF16 slice (`model.visual.*`, 422 tensors) inside `thinkingmachines/Inkling-2-Mini`.
  - `fetch_vision_weights()` extracts ONLY those 636.51 MB via a single HTTP Range request (no 20 GB download).
  - `quantize_vision_weights()` optionally packs linear layers to 8-bit (~320 MB).
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import struct
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np

DEFAULT_VISION_REPO = "thinkingmachines/Inkling-2-Mini"
DEFAULT_VISION_FILE = "model-00001-of-00001.safetensors"
DEFAULT_VISION_CACHE_DIR = Path.home() / ".cache" / "lookatmyquant" / "vision"
IMAGE_TOKEN = "<|unused_200054|>"
IMAGE_TOKEN_ID = 200054


@dataclass(frozen=True)
class VisionConfig:
    model_type: str = "inkling2_vision"
    native_patch_size: int = 20
    adapter_merge_size: int = 2
    projection_hidden_dim: int = 4096
    projector_bias: bool = False
    hidden_size: int = 1024
    num_hidden_layers: int = 23
    num_attention_heads: int = 16
    num_channels: int = 3
    mlp_ratio: float = 4.0
    posemb_grid_size: int = 32
    layer_norm_eps: float = 1e-5
    text_hidden_size: int = 2304
    rope_theta: float = 10000.0
    image_token_id: int = IMAGE_TOKEN_ID

    @classmethod
    def from_config_json(cls, path: str | Path) -> "VisionConfig":
        raw = json.loads(Path(path).read_text())
        vc = raw.get("vision_config", raw)
        tc = raw.get("text_config", {})
        return cls(
            model_type=str(vc.get("model_type", "inkling2_vision")),
            native_patch_size=int(vc.get("native_patch_size", 20)),
            adapter_merge_size=int(vc.get("adapter_merge_size", 2)),
            projection_hidden_dim=int(vc.get("projection_hidden_dim", 4096)),
            projector_bias=bool(vc.get("projector_bias", False)),
            hidden_size=int(vc.get("hidden_size", 1024)),
            num_hidden_layers=int(vc.get("num_hidden_layers", 23)),
            num_attention_heads=int(vc.get("num_attention_heads", 16)),
            num_channels=int(vc.get("num_channels", 3)),
            mlp_ratio=float(vc.get("mlp_ratio", 4.0)),
            posemb_grid_size=int(vc.get("posemb_grid_size", 32)),
            layer_norm_eps=float(vc.get("layer_norm_eps", 1e-5)),
            text_hidden_size=int(vc.get("text_hidden_size", tc.get("hidden_size", 2304))),
            rope_theta=float(vc.get("rope_theta", 10000.0)),
            image_token_id=int(raw.get("image_token_id", IMAGE_TOKEN_ID)),
        )


# ---------------------------------------------------------------------------
# 1. Contiguous HTTP Range Weight Fetcher & 8-bit Quantizer (plumbing)
# ---------------------------------------------------------------------------

def _hf_resolve_url(repo_id: str, filename: str, revision: str = "main") -> str:
    return f"https://huggingface.co/{repo_id}/resolve/{revision}/{filename}"


def fetch_vision_weights(
    dst_path: str | Path | None = None,
    *,
    repo_id: str = DEFAULT_VISION_REPO,
    filename: str = DEFAULT_VISION_FILE,
    revision: str = "main",
    prefix: str = "model.visual.",
    chunk_bytes: int = 8 << 20,
    progress: bool = True,
) -> Path:
    """Download ONLY the `model.visual.*` tensors (~636.5 MB) via HTTP Range requests.

    Reads the safetensors JSON header at byte 0, verifies the vision tensors occupy a
    contiguous byte span, streams just that slice, and writes a standalone `.safetensors`
    file with rebased zero-based offsets.
    """
    dst = Path(dst_path) if dst_path is not None else (DEFAULT_VISION_CACHE_DIR / "inkling2-mini-vision-bf16.safetensors")
    if dst.exists() and dst.stat().st_size > 100_000_000:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)

    url = _hf_resolve_url(repo_id, filename, revision=revision)
    headers_base = {"User-Agent": "lookatmyquant-vision/1.0"}
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if hf_token:
        headers_base["Authorization"] = f"Bearer {hf_token}"

    def _get_bytes(start: int, end_inclusive: int) -> bytes:
        req = urllib.request.Request(url, headers={**headers_base, "Range": f"bytes={start}-{end_inclusive}"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.read()

    # Step A: read 8-byte header length + JSON header
    header_len = struct.unpack("<Q", _get_bytes(0, 7))[0]
    header = json.loads(_get_bytes(8, 8 + header_len - 1))
    data_base = 8 + header_len

    vis_items = [(k, v) for k, v in header.items() if k != "__metadata__" and k.startswith(prefix)]
    if not vis_items:
        raise RuntimeError(f"No tensors with prefix {prefix!r} found in {repo_id}/{filename}")

    # Sort by file offset and build rebased header
    vis_items.sort(key=lambda kv: kv[1]["data_offsets"][0])
    min_off = vis_items[0][1]["data_offsets"][0]
    max_off = vis_items[-1][1]["data_offsets"][1]
    total_bytes = sum(v["data_offsets"][1] - v["data_offsets"][0] for _, v in vis_items)
    if (max_off - min_off) != total_bytes:
        raise RuntimeError(
            f"Vision tensors are not contiguous (span={max_off - min_off}, sum={total_bytes}); "
            "per-tensor range fetch required."
        )

    rebased_header: dict[str, Any] = {
        "__metadata__": {
            "source_repo": repo_id,
            "source_file": filename,
            "source_revision": revision,
            "format": "inkling2-vision-bf16-v1",
        }
    }
    for k, v in vis_items:
        s0, s1 = v["data_offsets"]
        rebased_header[k] = {
            "dtype": v["dtype"],
            "shape": v["shape"],
            "data_offsets": [s0 - min_off, s1 - min_off],
        }
    hdr_bytes = json.dumps(rebased_header, separators=(",", ":")).encode("utf-8")
    # Pad JSON header with spaces to 8-byte alignment (safetensors best practice)
    pad = (-len(hdr_bytes)) % 8
    if pad:
        hdr_bytes += b" " * pad

    tmp = dst.with_suffix(".safetensors.part")
    file_start = data_base + min_off
    file_end = data_base + max_off - 1
    req = urllib.request.Request(url, headers={**headers_base, "Range": f"bytes={file_start}-{file_end}"})

    written = 0
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as f:
            f.write(struct.pack("<Q", len(hdr_bytes)))
            f.write(hdr_bytes)
            while True:
                buf = resp.read(chunk_bytes)
                if not buf:
                    break
                f.write(buf)
                written += len(buf)
                if progress:
                    pct = 100.0 * written / total_bytes
                    print(f"\rDownloading vision weights: {written / 1e6:6.1f} / {total_bytes / 1e6:.1f} MB ({pct:5.1f}%)", end="", flush=True)
        if progress:
            print("", flush=True)
        if written != total_bytes:
            raise RuntimeError(f"Short read downloading vision weights: got {written}, expected {total_bytes}")
        os.replace(tmp, dst)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    return dst


def quantize_vision_weights(
    src_path: str | Path,
    dst_path: str | Path,
    *,
    bits: int = 8,
    group_size: int = 64,
    min_matrix_bytes: int = 512_000,
) -> dict[str, Any]:
    """Quantize large 2D BF16 vision matrices (`>= 512 KB`) to MLX `bits`-bit affine format."""
    src_w = mx.load(str(src_path))
    out: dict[str, mx.array] = {}
    q_count = 0
    for k, v in src_w.items():
        if v.ndim == 2 and k.endswith(".weight") and v.shape[1] % group_size == 0 and v.nbytes >= min_matrix_bytes and "position_embedding" not in k:
            wq, sc, bi = mx.quantize(v, group_size=group_size, bits=bits)
            stem = k[: -len(".weight")]
            out[k] = wq
            out[stem + ".scales"] = sc
            out[stem + ".biases"] = bi
            q_count += 1
        else:
            out[k] = v
    mx.eval(out)
    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(
        str(dst),
        out,
        metadata={"bits": str(bits), "group_size": str(group_size), "format": f"inkling2-vision-{bits}bit-v1"},
    )
    raw_mb = sum(v.nbytes for v in src_w.values()) / 1e6
    q_mb = sum(v.nbytes for v in out.values()) / 1e6
    return {
        "src_mb": round(raw_mb, 2),
        "dst_mb": round(q_mb, 2),
        "compression": round(raw_mb / q_mb, 2),
        "quantized_matrices": q_count,
        "bits": bits,
        "group_size": group_size,
    }


def sanitize_vision_weights(raw_weights: dict[str, mx.array]) -> dict[str, mx.array]:
    """Map HF `model.visual.*` tensor names onto `Inkling2VisionMLX` module attributes."""
    out: dict[str, mx.array] = {}
    for key, value in raw_weights.items():
        if not key.startswith("model.visual."):
            out[key] = value
            continue
        sub = key[len("model.visual.") :].removeprefix("backbone.")
        sub = (
            sub.replace("ln_pre.", "pre_layernorm.")
            .replace(".ln_1.", ".layernorm_before.")
            .replace(".ln_2.", ".layernorm_after.")
            .replace(".ls_1.gamma", ".lambda_1")
            .replace(".ls_2.gamma", ".lambda_2")
            .replace(".mlp.c_fc.", ".mlp.fc1.")
            .replace(".mlp.c_proj.", ".mlp.fc2.")
        )
        out[sub] = value
    return out


# ---------------------------------------------------------------------------
# 2. Image Decoding, Hashing & Dynamic-Resolution Preprocessing (plumbing)
# ---------------------------------------------------------------------------

def load_image_and_hash(source: Any) -> tuple[Any, str]:
    """Decode a PIL.Image, raw bytes, file path, or `data:image/...;base64,...` URL into `(PIL.Image, sha256_hex)`."""
    from PIL import Image

    if isinstance(source, Image.Image):
        buf = io.BytesIO()
        source.save(buf, format="PNG")
        raw = buf.getvalue()
        return source, hashlib.sha256(raw).hexdigest()[:16]
    if isinstance(source, (bytes, bytearray)):
        raw = bytes(source)
        return Image.open(io.BytesIO(raw)), hashlib.sha256(raw).hexdigest()[:16]
    if isinstance(source, Path):
        raw = source.read_bytes()
        return Image.open(io.BytesIO(raw)), hashlib.sha256(raw).hexdigest()[:16]
    if isinstance(source, str):
        if source.startswith("data:"):
            comma = source.find(",")
            if comma < 0:
                raise ValueError("Malformed data: image URL")
            raw = base64.b64decode(source[comma + 1 :])
            return Image.open(io.BytesIO(raw)), hashlib.sha256(raw).hexdigest()[:16]
        if source.startswith("file://"):
            p = Path(source[len("file://") :])
            raw = p.read_bytes()
            return Image.open(io.BytesIO(raw)), hashlib.sha256(raw).hexdigest()[:16]
        p = Path(source)
        if p.exists():
            raw = p.read_bytes()
            return Image.open(io.BytesIO(raw)), hashlib.sha256(raw).hexdigest()[:16]
        raise ValueError(f"Unsupported image source (only data: URLs and local paths are supported): {source[:64]!r}")
    raise TypeError(f"Unsupported image input type: {type(source).__name__}")


def preprocess_images(
    images: Sequence[Any],
    *,
    tile_h: int = 40,
    tile_w: int = 40,
    image_mean: tuple[float, float, float] = (0.5, 0.5, 0.5),
    image_std: tuple[float, float, float] = (0.5, 0.5, 0.5),
    rescale_factor: float = 1.0 / 255.0,
) -> tuple[mx.array, mx.array]:
    """Preprocess PIL/numpy images into `(pixel_values[N_tiles, 40, 40, 3], image_grid_thw[N_imgs, 3])`.

    Matches Thinking Machines' `Inkling2ImageProcessor` byte-for-byte:
      - RGBA images are alpha-composited over an 8x8 gray checkerboard (204 / 153).
      - Padded to the next multiple of `(40, 40)` with sentinel value `-1.0` BEFORE rescaling/normalization.
      - Rescaled by `1/255`, normalized with `mean=0.5, std=0.5`, and reshaped into `rows * cols` tiles of `40x40x3`.
    """
    from PIL import Image

    if not isinstance(images, (list, tuple)):
        images = [images]
    patches: list[np.ndarray] = []
    grids: list[list[int]] = []
    mean_arr = np.array(image_mean, dtype=np.float32)
    std_arr = np.array(image_std, dtype=np.float32)

    for image in images:
        if isinstance(image, Image.Image):
            has_alpha = getattr(image, "has_transparency_data", False) or image.mode in ("RGBA", "LA", "PA")
            arr = np.asarray(image.convert("RGBA" if has_alpha else "RGB"))
        else:
            arr = np.asarray(image)
            if arr.ndim == 3 and arr.shape[-1] not in (1, 3, 4) and arr.shape[0] in (1, 3, 4):
                arr = arr.transpose(1, 2, 0)
        if arr.ndim == 2:
            arr = np.repeat(arr[..., None], 3, axis=-1)
        if arr.shape[-1] == 1:
            arr = np.repeat(arr, 3, axis=-1)
        height, width, channels = arr.shape
        if channels == 4:
            yy, xx = np.indices((height, width))
            bg = np.where((yy // 8 + xx // 8) % 2 == 0, 204, 153)[..., None]
            rgba = arr.astype(np.int32)
            alpha = rgba[..., 3:4]
            arr = ((rgba[..., :3] * alpha + bg * (255 - alpha) + 127) // 255).astype(np.uint8)
        elif channels != 3:
            raise ValueError(f"Expected grayscale, RGB, or RGBA image, got {channels} channels")

        rows, cols = math.ceil(height / tile_h), math.ceil(width / tile_w)
        padded = np.full((rows * tile_h, cols * tile_w, 3), -1.0, dtype=np.float32)
        padded[:height, :width] = arr
        padded = (padded * rescale_factor - mean_arr) / std_arr
        tiles = (
            padded.reshape(rows, tile_h, cols, tile_w, 3)
            .transpose(0, 2, 1, 3, 4)
            .reshape(rows * cols, tile_h, tile_w, 3)
        )
        patches.append(tiles)
        grids.append([1, rows, cols])

    return mx.array(np.concatenate(patches, axis=0)), mx.array(grids, dtype=mx.int32)


# ---------------------------------------------------------------------------
# 3. YOUR HANDS-ON CORE (~140 LOC): Bilinear PosEmb + 2D RoPE + 23-Layer ViT
# ---------------------------------------------------------------------------
# Run `pytest /Users/rohansheth/lookatmyquant/runtime_mlx/test_vision.py`
# to verify your implementation tensor-for-tensor against the reference!

def resize_bilinear_nhwc(x: mx.array, new_size: tuple[int, int]) -> mx.array:
    h_scale = x.shape[1] / new_size[0]
    src = mx.maximum((mx.arange(new_size[0], dtype=mx.float32) + 0.5) * h_scale - 0.5, 0.0)
    base = mx.floor(src)
    frac = src - base
    idx0 = mx.clip(base.astype(mx.int32), 0, x.shape[1] - 1)
    idx1 = mx.clip((base + 1).astype(mx.int32), 0, x.shape[1] - 1)
    x_h = (1 - frac)[None, :, None, None] * mx.take(x, idx0, axis=1) + frac[None, :, None, None] * mx.take(x, idx1, axis=1)
    w_scale = x.shape[2] / new_size[1]
    src = mx.maximum((mx.arange(new_size[1], dtype=mx.float32) + 0.5) * w_scale - 0.5, 0.0)
    base = mx.floor(src)
    frac = src - base
    idx0 = mx.clip(base.astype(mx.int32), 0, x.shape[2] - 1)
    idx1 = mx.clip((base + 1).astype(mx.int32), 0, x.shape[2] - 1)
    x_hw = (1 - frac)[None, None, :, None] * mx.take(x_h, idx0, axis=2) + frac[None, None, :, None] * mx.take(x_h, idx1, axis=2)
    return x_hw


def rotate_pairs(x: mx.array) -> mx.array:
    """Interleaved-pair 90-degree rotation for 2D RoPE: `[x0, x1, x2, x3, ...] -> [-x1, x0, -x3, x2, ...]`."""
    x = x.reshape(*x.shape[:-1], -1, 2)
    x = mx.stack([-x[..., 1], x[..., 0]], axis=-1)
    return x.reshape(*x.shape[:-2], -1)


class VisionAttention(nn.Module):
    """Bidirectional multi-head self-attention with 2D RoPE on Q and K."""

    def __init__(self, config: VisionConfig):
        super().__init__()
        self.n_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // self.n_heads
        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.k_proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.v_proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.out_proj = nn.Linear(config.hidden_size, config.hidden_size)

    def __call__(self, x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
        """Args: x `[N, H]`, cos/sin `[N, head_dim]` (float32). Returns `[N, H]`."""
        q = self.q_proj(x).reshape(1, x.shape[0], self.n_heads, self.head_dim)
        k = self.k_proj(x).reshape(1, x.shape[0], self.n_heads, self.head_dim)
        v = self.v_proj(x).reshape(1, x.shape[0], self.n_heads, self.head_dim)

        cos_b = cos[None, :, None, :]  # [1, N, 1, head_dim]
        sin_b = sin[None, :, None, :]
        qf, kf = q.astype(mx.float32), k.astype(mx.float32)
        q = (qf * cos_b + rotate_pairs(qf) * sin_b).astype(q.dtype)
        k = (kf * cos_b + rotate_pairs(kf) * sin_b).astype(k.dtype)

        q, k, v = (a.transpose(0, 2, 1, 3) for a in (q, k, v))
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.head_dim ** -0.5)  # no mask (bidirectional)
        return self.out_proj(out.transpose(0, 2, 1, 3).reshape(x.shape))


class VisionMLP(nn.Module):
    """2-layer GELU MLP (`hidden_size -> hidden_size * mlp_ratio -> hidden_size`)."""

    def __init__(self, config: VisionConfig):
        super().__init__()
        inter = int(config.hidden_size * config.mlp_ratio)
        self.fc1 = nn.Linear(config.hidden_size, inter)
        self.fc2 = nn.Linear(inter, config.hidden_size)

    def __call__(self, x: mx.array) -> mx.array:
        return self.fc2(nn.gelu(self.fc1(x)))


class VisionEncoderLayer(nn.Module):
    """Pre-LN ViT block with learned LayerScale (`lambda_1`, `lambda_2`)."""

    def __init__(self, config: VisionConfig):
        super().__init__()
        self.self_attn = VisionAttention(config)
        self.mlp = VisionMLP(config)
        self.layernorm_before = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.layernorm_after = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.lambda_1 = mx.ones((config.hidden_size,))
        self.lambda_2 = mx.ones((config.hidden_size,))

    def __call__(self, x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
        x = x + self.lambda_1 * self.self_attn(self.layernorm_before(x), cos, sin)
        return x + self.lambda_2 * self.mlp(self.layernorm_after(x))

class VisionEmbeddings(nn.Module):
    def __init__(self, config: VisionConfig):
        super().__init__()
        self.patch_embedding = nn.Linear(
            config.num_channels * config.native_patch_size**2,
            config.hidden_size,
            bias=False,
        )
        self.position_embedding = mx.zeros((config.posemb_grid_size**2, config.hidden_size))
        self.class_embedding = mx.zeros((config.hidden_size,))
        self.cls_position_embedding = mx.zeros((config.hidden_size,))


class Inkling2VisionMLX(nn.Module):
    """23-layer Inkling-2 ViT + 2x2 spatial merger + GELU projector (`-> 2304`)."""

    def __init__(self, config: VisionConfig):
        super().__init__()
        self.config = config
        self.embeddings = VisionEmbeddings(config)
        self.pre_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.layers = [VisionEncoderLayer(config) for _ in range(config.num_hidden_layers)]
        self.proj_in = nn.Linear(
            config.adapter_merge_size**2 * config.hidden_size,
            config.projection_hidden_dim,
            bias=config.projector_bias,
        )
        self.proj_out = nn.Linear(
            config.projection_hidden_dim,
            config.text_hidden_size,
            bias=config.projector_bias,
        )

    @classmethod
    def from_safetensors(
        cls,
        weights_path: str | Path,
        config: VisionConfig | str | Path,
    ) -> "Inkling2VisionMLX":
        cfg = config if isinstance(config, VisionConfig) else VisionConfig.from_config_json(config)
        model = cls(cfg)
        raw, meta = mx.load(str(weights_path), return_metadata=True)
        weights = sanitize_vision_weights(raw)
        if meta and "bits" in meta:
            bits = int(meta["bits"])
            gs = int(meta.get("group_size", 64))
            nn.quantize(
                model,
                group_size=gs,
                bits=bits,
                class_predicate=lambda p, m: isinstance(m, nn.Linear) and (p + ".scales") in weights,
            )
        model.load_weights(list(weights.items()), strict=True)
        mx.eval(model.parameters())
        return model

    def __call__(self, pixel_values: mx.array, image_grid_thw: mx.array) -> mx.array:
        """Encode tiled images into projected LM embeddings `[total_image_tokens, 2304]`.
        
        For each image `[1, rows, cols]` (`count = rows * cols` merged tokens):
            1. Slice `pixels = pixel_values[start : start + count]` of shape `[count, 40, 40, 3]`.
            2. Split each 40x40 tile into `2x2` native `20x20` patches:
                `reshape(count, merge, patch, merge, patch, 3).transpose(0, 1, 3, 2, 4, 5).reshape(count * 4, 1200)`
                and run `self.embeddings.patch_embedding(...)` -> `[count * 4, 1024]`.
            3. Resize `position_embedding` `[1, 32, 32, 1024]` -> `[1, rows*2, cols*2, 1024]` via
                `resize_bilinear_nhwc`, reorder `(rows, merge, cols, merge, H) -> (rows, cols, merge, merge, H)`
                to match tile-first patch order, and add to `x`.
            4. Prepend `cls = class_embedding + cls_position_embedding` (`[1, 1024]`) and apply `self.pre_layernorm`.
            5. Build 2D RoPE `(cos, sin)` of shape `[1 + count * 4, head_dim]`:
                - Grid coords `xx, yy` in `[0..cols*2-1], [0..rows*2-1]`, stacked `[xx, yy]`, reordered tile-first, `+ 1`,
                prepended with `[0, 0]` for CLS.
                - `spatial_dim = head_dim // 2` (`32`), `inv = rope_theta ** (-arange(0, spatial_dim, 2) / spatial_dim)`.
                - `angles = repeat((positions[..., None] * inv).reshape(N, -1), 2, axis=-1)`.
            6. Run all 23 `self.layers(x, cos, sin)`.
            7. Drop CLS (`x[1:]`), merge `2x2` patches (`reshape(count, 4 * 1024)`), and project:
                `self.proj_out(nn.gelu(self.proj_in(x)))` -> `[count, 2304]`.
        """
        pixel_values = pixel_values.astype(self.pre_layernorm.weight.dtype)
        merge = self.config.adapter_merge_size
        patch = self.config.native_patch_size
        outputs, start = [], 0

        for _, rows, cols in np.asarray(image_grid_thw).tolist():
            count = rows * cols
            pixels = pixel_values[start : start + count]
            start += count
            patches = pixels.reshape(count, 2, patch, 2, patch, 3).transpose(0, 1, 3, 2, 4, 5).reshape(count * merge**2, -1)
            x = self.embeddings.patch_embedding(patches)

            g = self.config.posemb_grid_size
            H = self.config.hidden_size
            pos_emb = self.embeddings.position_embedding.reshape(1, g, g, H).astype(mx.float32)
            pos_emb = resize_bilinear_nhwc(pos_emb, (rows * merge, cols * merge))
            x = x + pos_emb.reshape(rows, merge, cols, merge, H).transpose(0, 2, 1, 3, 4).reshape(x.shape).astype(x.dtype)

            cls = (self.embeddings.class_embedding + self.embeddings.cls_position_embedding).astype(x.dtype)
            x = self.pre_layernorm(mx.concatenate([cls[None], x], axis=0))

            yy, xx = np.meshgrid(np.arange(rows * merge), np.arange(cols * merge), indexing="ij")
            pos_2d = (
                np.stack([xx, yy], axis=-1)
                .reshape(rows, merge, cols, merge, 2)
                .transpose(0, 2, 1, 3, 4)
                .reshape(-1, 2)
                + 1
            )
            positions = mx.array(np.concatenate([np.zeros((1, 2)), pos_2d]), mx.float32)
            spatial_dim = H // self.config.num_attention_heads // 2
            inv = self.config.rope_theta ** (-mx.arange(0, spatial_dim, 2) / spatial_dim)
            angles = mx.repeat((positions[..., None] * inv).reshape(x.shape[0], -1), 2, axis=-1)
            cos, sin = mx.cos(angles), mx.sin(angles)

            for layer in self.layers:
                x = layer(x, cos, sin)
            x = x[1:].reshape(count, merge**2 * H)
            outputs.append(self.proj_out(nn.gelu(self.proj_in(x))))

        return mx.concatenate(outputs, axis=0)
