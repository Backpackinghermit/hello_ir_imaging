"""RGB + IR + VIIL channel swapping and false-color conservation presets."""

from __future__ import annotations

from typing import Optional

import numpy as np
from PIL import Image

CHANNEL_NAMES = ("R", "G", "B", "IR", "VIIL")

# Standard false-color channel swap presets: (Output R, Output G, Output B)
CHANNEL_PRESETS: dict[str, tuple[str, str, str]] = {
    "IRFC (IR-R-G)": ("IR", "R", "G"),
    "NIR-G-B": ("IR", "G", "B"),
    "R-IR-B": ("R", "IR", "B"),
    "R-G-IR": ("R", "G", "IR"),
}

# Additional presets shown when VIIL (Visible-Induced IR Luminescence) is enabled
VIIL_CHANNEL_PRESETS: dict[str, tuple[str, str, str]] = {
    "VIIL-R-G": ("VIIL", "R", "G"),
    "IR-VIIL-G": ("IR", "VIIL", "G"),
}


def apply_channel_swap_array(
    rgb_u8: np.ndarray,
    ir_u8: np.ndarray,
    mapping: tuple[str, str, str],
    viil_u8: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Build an RGB uint8 array by mapping each output channel to R, G, B, IR, or VIIL."""
    viil_band = viil_u8 if viil_u8 is not None else np.zeros_like(ir_u8)
    sources = {
        "R": rgb_u8[..., 0],
        "G": rgb_u8[..., 1],
        "B": rgb_u8[..., 2],
        "IR": ir_u8,
        "VIIL": viil_band,
    }
    ch0 = sources.get(mapping[0], rgb_u8[..., 0])
    ch1 = sources.get(mapping[1], rgb_u8[..., 1])
    ch2 = sources.get(mapping[2], rgb_u8[..., 2])
    return np.ascontiguousarray(np.stack((ch0, ch1, ch2), axis=-1))


def apply_channel_swap(
    rgb_img: Image.Image,
    aligned_ir: Image.Image,
    mapping: tuple[str, str, str],
    aligned_viil: Optional[Image.Image] = None,
) -> Image.Image:
    """PIL wrapper building an RGB image by mapping each output channel to R, G, B, IR, or VIIL."""
    rgb = rgb_img if rgb_img.mode == "RGB" else rgb_img.convert("RGB")
    ir = aligned_ir if aligned_ir.mode == "L" else aligned_ir.convert("L")
    if ir.size != rgb.size:
        ir = ir.resize(rgb.size, Image.Resampling.BILINEAR)

    viil_u8: Optional[np.ndarray] = None
    if aligned_viil is not None:
        viil = aligned_viil if aligned_viil.mode == "L" else aligned_viil.convert("L")
        if viil.size != rgb.size:
            viil = viil.resize(rgb.size, Image.Resampling.BILINEAR)
        viil_u8 = np.asarray(viil, dtype=np.uint8)

    out = apply_channel_swap_array(
        np.asarray(rgb, dtype=np.uint8),
        np.asarray(ir, dtype=np.uint8),
        mapping,
        viil_u8=viil_u8,
    )
    return Image.fromarray(out, mode="RGB")
