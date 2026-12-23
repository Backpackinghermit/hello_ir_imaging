"""Tests for overlay compositing modes and IR tone enhancement."""

from __future__ import annotations

import time
import unittest

import numpy as np
from PIL import Image

from hello_ir.imaging.overlay import (
    OVERLAY_MODES,
    IrToneParams,
    enhance_ir_array,
    render_overlay,
    render_overlay_array,
)


class TestOverlay(unittest.TestCase):
    def setUp(self) -> None:
        self.rgb_u8 = np.zeros((180, 320, 3), dtype=np.uint8)
        self.rgb_u8[:, :, 0] = 40
        self.rgb_u8[:, :, 1] = 120
        self.rgb_u8[:, :, 2] = 200
        self.ir_u8 = np.linspace(20, 220, 320, dtype=np.uint8)[None, :].repeat(180, axis=0)

    def test_all_overlay_modes_return_valid_rgb_array(self) -> None:
        for mode in OVERLAY_MODES:
            out = render_overlay_array(self.rgb_u8, self.ir_u8, mode=mode, opacity=0.5, split_ratio=0.5)
            self.assertEqual(out.shape, self.rgb_u8.shape, msg=mode)
            self.assertEqual(out.dtype, np.uint8, msg=mode)
            self.assertTrue(out.flags["C_CONTIGUOUS"], msg=mode)

    def test_split_comparison_left_is_rgb_right_is_ir(self) -> None:
        out = render_overlay_array(
            self.rgb_u8, self.ir_u8, mode="Split Comparison", split_ratio=0.5, draw_split_line=False
        )
        np.testing.assert_array_equal(out[:, :160, :], self.rgb_u8[:, :160, :])
        np.testing.assert_array_equal(out[:, 160:, 0], self.ir_u8[:, 160:])
        np.testing.assert_array_equal(out[:, 160:, 1], self.ir_u8[:, 160:])

    def test_reflectance_delta_distinguishes_ir_absorption_vs_reflection(self) -> None:
        rgb = np.full((20, 20, 3), 128, dtype=np.uint8)
        ir_low = np.full((20, 20), 0, dtype=np.uint8)
        ir_high = np.full((20, 20), 255, dtype=np.uint8)
        out_low = render_overlay_array(rgb, ir_low, mode="Reflectance Delta", opacity=1.0)
        out_high = render_overlay_array(rgb, ir_high, mode="Reflectance Delta", opacity=1.0)
        # IR < Vis shifts toward blue; IR > Vis shifts toward warm amber/red
        self.assertGreater(int(out_low[0, 0, 2]), int(out_low[0, 0, 0]))
        self.assertGreater(int(out_high[0, 0, 0]), int(out_high[0, 0, 2]))

    def test_enhance_ir_auto_levels_and_invert(self) -> None:
        low_contrast = np.linspace(80, 120, 400, dtype=np.uint8).reshape(20, 20)
        stretched = enhance_ir_array(low_contrast, IrToneParams(auto_levels=True))
        self.assertLess(int(stretched.min()), 10)
        self.assertGreater(int(stretched.max()), 245)

        inverted = enhance_ir_array(low_contrast, IrToneParams(invert=True))
        np.testing.assert_array_equal(inverted, 255 - low_contrast)

    def test_pil_wrapper_and_720p_render_speed(self) -> None:
        rgb_big = np.random.randint(0, 256, (720, 1280, 3), dtype=np.uint8)
        ir_big = np.random.randint(0, 256, (720, 1280), dtype=np.uint8)
        t0 = time.perf_counter()
        out = render_overlay_array(rgb_big, ir_big, mode="IR Red Tint", opacity=0.5)
        dt = time.perf_counter() - t0
        self.assertEqual(out.shape, (720, 1280, 3))
        self.assertLess(dt, 0.25, f"720p overlay took {dt*1000:.1f}ms")

        pil_out = render_overlay(
            Image.fromarray(self.rgb_u8, "RGB"),
            Image.fromarray(self.ir_u8, "L"),
            mode="Split Comparison",
            tone=IrToneParams(auto_levels=True),
        )
        self.assertEqual(pil_out.size, (320, 180))


if __name__ == "__main__":
    unittest.main()
