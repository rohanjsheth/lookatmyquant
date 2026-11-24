"""Parity & unit tests for Inkling-2-Mini native MLX vision tower (stdlib unittest)."""
from __future__ import annotations

import base64
import io
import unittest
from pathlib import Path

import mlx.core as mx
import numpy as np
from PIL import Image

from runtime_mlx.inkling.vision import (
    DEFAULT_VISION_CACHE_DIR,
    Inkling2VisionMLX,
    VisionConfig,
    load_image_and_hash,
    preprocess_images,
    quantize_vision_weights,
    resize_bilinear_nhwc,
    rotate_pairs,
    sanitize_vision_weights,
)

MODEL_11GB_CFG = Path(
    "/Users/rohansheth/.cache/huggingface/hub/"
    "models--shinmegamiboson--Inkling-2-Mini-LookAtMyQuant-11.2GB/snapshots/"
    "b90ab9b428895e00b41543716f395b61aed8c0b7/config.json"
)
BF16_WEIGHTS = DEFAULT_VISION_CACHE_DIR / "inkling2-mini-vision-bf16.safetensors"
Q8_WEIGHTS = DEFAULT_VISION_CACHE_DIR / "inkling2-mini-vision-8bit.safetensors"
REF_DIR = Path(
    "/Users/rohansheth/.gemini/antigravity-cli/brain/"
    "8f7c076e-43ef-4a6e-8d1d-65c0d58e75fc/scratch/ref_inkling2"
)


def _make_test_images():
    rng = np.random.default_rng(7)
    rgb = Image.fromarray(rng.integers(0, 256, size=(65, 103, 3), dtype=np.uint8), mode="RGB")
    rgba = Image.fromarray(rng.integers(0, 256, size=(40, 40, 4), dtype=np.uint8), mode="RGBA")
    return rgb, rgba


class TestVisionPlumbing(unittest.TestCase):
    def test_preprocess_images_shapes_and_rgba(self):
        rgb, rgba = _make_test_images()
        pv, grid = preprocess_images([rgb, rgba])
        mx.eval(pv, grid)
        # 65x103 -> ceil(65/40)=2 rows, ceil(103/40)=3 cols -> 6 tiles; 40x40 -> 1x1 -> 1 tile
        self.assertEqual(grid.tolist(), [[1, 2, 3], [1, 1, 1]])
        self.assertEqual(pv.shape, (7, 40, 40, 3))
        expected_pad = (-1.0 / 255.0 - 0.5) / 0.5
        self.assertAlmostEqual(float(pv[3, 25, 0, 0]), expected_pad, places=5)

    def test_load_image_and_hash_data_url(self):
        rgb, _ = _make_test_images()
        buf = io.BytesIO()
        rgb.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        img, h1 = load_image_and_hash(f"data:image/png;base64,{b64}")
        _, h2 = load_image_and_hash(buf.getvalue())
        self.assertEqual(img.size, rgb.size)
        self.assertEqual(h1, h2)
        self.assertEqual(len(h1), 16)

    @unittest.skipUnless(BF16_WEIGHTS.exists() and MODEL_11GB_CFG.exists(), "Vision BF16 weights not downloaded")
    def test_strict_weight_load_bf16_and_8bit(self):
        cfg = VisionConfig.from_config_json(MODEL_11GB_CFG)
        m_bf16 = Inkling2VisionMLX.from_safetensors(BF16_WEIGHTS, cfg)
        self.assertEqual(len(m_bf16.layers), 23)
        if Q8_WEIGHTS.exists():
            m_q8 = Inkling2VisionMLX.from_safetensors(Q8_WEIGHTS, cfg)
            self.assertEqual(len(m_q8.layers), 23)


class TestVisionCore(unittest.TestCase):
    def test_rotate_pairs(self):
        x = mx.array([[1.0, 2.0, 3.0, 4.0]])
        y = rotate_pairs(x)
        mx.eval(y)
        self.assertTrue(np.allclose(np.array(y), [[-2.0, 1.0, -4.0, 3.0]]))

    def test_resize_bilinear_nhwc_matches_reference(self):
        rng = np.random.default_rng(0)
        x = mx.array(rng.standard_normal((1, 32, 32, 16)).astype(np.float32))
        for out_size in [(4, 6), (32, 32), (40, 28)]:
            got = resize_bilinear_nhwc(x, out_size)
            mx.eval(got)
            self.assertEqual(got.shape, (1, out_size[0], out_size[1], 16))
            H, W = 32, 32
            oh, ow = out_size
            sy = np.maximum((np.arange(oh, dtype=np.float32) + 0.5) * (H / oh) - 0.5, 0.0)
            sx = np.maximum((np.arange(ow, dtype=np.float32) + 0.5) * (W / ow) - 0.5, 0.0)
            by, fy = np.floor(sy).astype(np.int32), sy - np.floor(sy)
            bx, fx = np.floor(sx).astype(np.int32), sx - np.floor(sx)
            y0, y1 = np.clip(by, 0, H - 1), np.clip(by + 1, 0, H - 1)
            x0, x1 = np.clip(bx, 0, W - 1), np.clip(bx + 1, 0, W - 1)
            xn = np.array(x)[0]
            ref = (
                (1 - fy)[:, None, None] * (1 - fx)[None, :, None] * xn[y0[:, None], x0[None, :]]
                + (1 - fy)[:, None, None] * fx[None, :, None] * xn[y0[:, None], x1[None, :]]
                + fy[:, None, None] * (1 - fx)[None, :, None] * xn[y1[:, None], x0[None, :]]
                + fy[:, None, None] * fx[None, :, None] * xn[y1[:, None], x1[None, :]]
            )[None]
            self.assertLess(float(np.max(np.abs(np.array(got) - ref))), 1e-5)

    @unittest.skipUnless(BF16_WEIGHTS.exists() and MODEL_11GB_CFG.exists(), "Vision BF16 weights not downloaded")
    def test_vision_forward_parity_real_weights(self):
        cfg = VisionConfig.from_config_json(MODEL_11GB_CFG)
        model = Inkling2VisionMLX.from_safetensors(BF16_WEIGHTS, cfg)
        rgb, rgba = _make_test_images()
        pv, grid = preprocess_images([rgb, rgba])
        out = model(pv, grid)
        mx.eval(out)
        self.assertEqual(out.shape, (7, 2304))
        self.assertTrue(bool(mx.all(mx.isfinite(out)).item()))

        if (REF_DIR / "vision.py").exists():
            raw_w = sanitize_vision_weights(mx.load(str(BF16_WEIGHTS)))
            self.assertEqual(len(raw_w), 422)
            ref_code = (REF_DIR / "vision.py").read_text().replace(
                "from ..interpolate import resize_bilinear_nhwc",
                "from runtime_mlx.inkling.vision import resize_bilinear_nhwc as _rb\n"
                "def resize_bilinear_nhwc(x, sz, align_corners=False): return _rb(x, sz)",
            )
            ns: dict = {}
            exec(compile(ref_code, str(REF_DIR / "vision.py"), "exec"), ns)
            ref_model = ns["VisionModel"](cfg)
            ref_model.load_weights(list(raw_w.items()), strict=True)
            mx.eval(ref_model.parameters())
            ref_out = ref_model(pv, image_grid_thw=grid)
            mx.eval(ref_out)
            max_err = float(mx.max(mx.abs(out.astype(mx.float32) - ref_out.astype(mx.float32))).item())
            self.assertLess(max_err, 1e-3, f"Vision parity mismatch: max_err={max_err}")


if __name__ == "__main__":
    unittest.main()
