"""Tests for channel swap mapping and false-color presets."""

from __future__ import annotations

import unittest

from PIL import Image

from hello_ir.imaging.spectral import (
    CHANNEL_PRESETS,
    VIIL_CHANNEL_PRESETS,
    apply_channel_swap,
)


class TestChannelSwap(unittest.TestCase):
    def test_channel_swap_irfc_preset(self) -> None:
        rgb = Image.new("RGB", (16, 16), (10, 20, 30))
        ir = Image.new("L", (16, 16), 200)
        swapped = apply_channel_swap(rgb, ir, CHANNEL_PRESETS["IRFC (IR-R-G)"])
        self.assertEqual(swapped.getpixel((5, 5)), (200, 10, 20))

    def test_channel_swap_with_viil_band(self) -> None:
        rgb = Image.new("RGB", (16, 16), (10, 20, 30))
        ir = Image.new("L", (16, 16), 200)
        viil = Image.new("L", (16, 16), 88)
        swapped = apply_channel_swap(
            rgb, ir, VIIL_CHANNEL_PRESETS["VIIL-R-G"], aligned_viil=viil
        )
        self.assertEqual(swapped.getpixel((5, 5)), (88, 10, 20))

        swapped2 = apply_channel_swap(
            rgb, ir, VIIL_CHANNEL_PRESETS["IR-VIIL-G"], aligned_viil=viil
        )
        self.assertEqual(swapped2.getpixel((5, 5)), (200, 88, 20))

    def test_presets_exclude_plain_rgb_and_mono_ir(self) -> None:
        self.assertNotIn("Natural RGB", CHANNEL_PRESETS)
        self.assertNotIn("Mono IR", CHANNEL_PRESETS)
        self.assertEqual(
            set(CHANNEL_PRESETS.keys()),
            {"IRFC (IR-R-G)", "NIR-G-B", "R-IR-B", "R-G-IR"},
        )


if __name__ == "__main__":
    unittest.main()
