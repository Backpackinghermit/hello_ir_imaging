"""Tests for affine IR-to-RGB transform, FFT auto-alignment, and preset storage."""

from __future__ import annotations

import os
import tempfile
import time
import unittest

import numpy as np
from PIL import Image, ImageDraw

from hello_ir.imaging.alignment import (
    AlignmentParams,
    AlignmentPresetStore,
    estimate_alignment,
    transform_ir_to_rgb,
)


def _make_textured_scene(width: int = 640, height: int = 360) -> Image.Image:
    """Create a synthetic high-contrast geometric scene resembling a painting/test chart."""
    img = Image.new("L", (width, height), 30)
    draw = ImageDraw.Draw(img)
    draw.rectangle([70, 50, 260, 210], fill=200, outline=255, width=4)
    draw.ellipse([320, 80, 540, 280], fill=140, outline=245, width=5)
    draw.polygon([(140, 290), (260, 230), (330, 320)], fill=220, outline=255)
    for x in range(100, 560, 45):
        draw.line([(x, 40), (x + 25, 320)], fill=180, width=3)
    return img


class TestAlignment(unittest.TestCase):
    def test_identity_transform_preserves_image(self) -> None:
        ir = _make_textured_scene(320, 180)
        out = transform_ir_to_rgb(ir, (320, 180), AlignmentParams())
        diff = np.abs(np.asarray(ir, dtype=np.int16) - np.asarray(out, dtype=np.int16)).mean()
        self.assertLess(diff, 1.0)

    def test_auto_align_recovers_shift_scale_and_rotation(self) -> None:
        true_params = AlignmentParams(dx=24.0, dy=-18.0, scale=1.08, angle_deg=2.0)
        ir_src = _make_textured_scene(640, 360)
        rgb_warped_l = transform_ir_to_rgb(ir_src, (640, 360), true_params)
        rgb_warped = Image.merge("RGB", (rgb_warped_l, rgb_warped_l, rgb_warped_l))

        t0 = time.perf_counter()
        result = estimate_alignment(
            rgb_warped, ir_src, AlignmentParams(), estimate_rotation=True
        )
        elapsed = time.perf_counter() - t0

        self.assertLess(abs(result.dx - true_params.dx), 2.5, f"dx={result.dx}")
        self.assertLess(abs(result.dy - true_params.dy), 2.5, f"dy={result.dy}")
        self.assertLess(abs(result.scale - true_params.scale), 0.04, f"scale={result.scale}")
        self.assertLess(abs(result.angle_deg - true_params.angle_deg), 1.0, f"angle={result.angle_deg}")
        self.assertGreater(result.score, 0.35)
        self.assertLess(elapsed, 2.5, f"AutoAlign too slow: {elapsed:.3f}s")

    def test_preset_store_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = AlignmentPresetStore(os.path.join(tmp, "presets.json"))
            params = AlignmentParams(dx=12.5, dy=-8.0, scale=1.06, angle_deg=-1.5)
            self.assertTrue(store.save("bus1::bus1", params))
            loaded = store.get("bus1::bus1")
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertAlmostEqual(loaded.dx, 12.5)
            self.assertAlmostEqual(loaded.dy, -8.0)
            self.assertAlmostEqual(loaded.scale, 1.06)
            self.assertAlmostEqual(loaded.angle_deg, -1.5)
            self.assertIsNone(store.get("nonexistent"))


if __name__ == "__main__":
    unittest.main()
