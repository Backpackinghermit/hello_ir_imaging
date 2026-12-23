"""Fast NumPy overlay compositing, IR tone enhancement, and reflectance delta rendering."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from PIL import Image, ImageDraw

OVERLAY_MODES = [
    "IR Red Tint",
    "Alpha Blend",
    "IR Heatmap",
    "Reflectance Delta",
    "Split Comparison",
]


@dataclass
class IrToneParams:
    """Non-destructive display/enhancement controls for the NIR channel."""

    auto_levels: bool = False
    contrast: float = 1.0
    brightness: float = 0.0
    invert: bool = False

    def is_identity(self) -> bool:
        return (
            not self.auto_levels
            and abs(self.contrast - 1.0) < 1e-4
            and abs(self.brightness) < 1e-4
            and not self.invert
        )

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _build_heatmap_lut() -> np.ndarray:
    """Build a 256x3 uint8 inferno-style thermal LUT."""
    stops = np.array([0, 64, 128, 192, 255], dtype=np.float32)
    colors = np.array(
        [
            [0, 0, 0],
            [40, 12, 110],
            [180, 35, 90],
            [245, 145, 20],
            [255, 255, 190],
        ],
        dtype=np.float32,
    )
    x = np.arange(256, dtype=np.float32)
    lut = np.zeros((256, 3), dtype=np.uint8)
    for c in range(3):
        lut[:, c] = np.clip(np.interp(x, stops, colors[:, c]), 0, 255).astype(np.uint8)
    return lut


def _build_diverging_lut() -> np.ndarray:
    """Build a 256x3 diverging blue (IR < Vis) -> charcoal -> amber/red (IR > Vis) LUT."""
    stops = np.array([0, 64, 128, 192, 255], dtype=np.float32)
    colors = np.array(
        [
            [20, 130, 255],   # Strong IR absorption (e.g., carbon ink / underdrawing)
            [35, 70, 150],
            [24, 26, 32],     # Matched Vis & IR reflectance
            [210, 95, 30],
            [255, 220, 90],   # Strong IR reflectance / transparency
        ],
        dtype=np.float32,
    )
    x = np.arange(256, dtype=np.float32)
    lut = np.zeros((256, 3), dtype=np.uint8)
    for c in range(3):
        lut[:, c] = np.clip(np.interp(x, stops, colors[:, c]), 0, 255).astype(np.uint8)
    return lut


_HEATMAP_LUT = _build_heatmap_lut()
_DIVERGING_LUT = _build_diverging_lut()


def enhance_ir_array(ir_u8: np.ndarray, tone: IrToneParams) -> np.ndarray:
    """Apply non-destructive auto-levels, contrast, brightness, and optional inversion."""
    if tone.is_identity():
        return ir_u8

    arr = ir_u8.astype(np.float32)
    if tone.auto_levels:
        nonzero = arr[arr > 0]
        sample = nonzero if nonzero.size > 64 else arr
        lo, hi = np.percentile(sample, (1.0, 99.0))
        if hi > lo + 1.0:
            arr = (arr - lo) * (255.0 / (hi - lo))

    if abs(tone.contrast - 1.0) > 1e-4 or abs(tone.brightness) > 1e-4:
        arr = (arr - 127.5) * tone.contrast + 127.5 + tone.brightness

    arr = np.clip(arr, 0.0, 255.0)
    if tone.invert:
        arr = 255.0 - arr
    return arr.astype(np.uint8)


def render_overlay_array(
    rgb_u8: np.ndarray,
    ir_u8: np.ndarray,
    mode: str = "IR Red Tint",
    opacity: float = 0.5,
    split_ratio: float = 0.5,
    draw_split_line: bool = False,
) -> np.ndarray:
    """Composite RGB (H, W, 3) and aligned IR (H, W) uint8 arrays into a contiguous uint8 RGB array."""
    alpha = float(np.clip(opacity, 0.0, 1.0))

    if mode == "Pure RGB":
        return np.ascontiguousarray(rgb_u8)

    if mode == "Pure IR":
        return np.ascontiguousarray(np.repeat(ir_u8[..., None], 3, axis=2))

    if mode == "Alpha Blend":
        w1 = int(round(alpha * 256))
        w0 = 256 - w1
        out = (rgb_u8.astype(np.uint16) * w0 + ir_u8[..., None].astype(np.uint16) * w1) >> 8
        return np.ascontiguousarray(out.astype(np.uint8))

    if mode == "IR Red Tint":
        w1 = int(round(alpha * 256))
        w0 = 256 - w1
        out = rgb_u8.astype(np.uint16) * w0
        out[..., 0] += ir_u8.astype(np.uint16) * w1
        return np.ascontiguousarray((out >> 8).astype(np.uint8))

    if mode == "IR Heatmap":
        w1 = int(round(alpha * 256))
        w0 = 256 - w1
        heat = _HEATMAP_LUT[ir_u8]
        out = (rgb_u8.astype(np.uint16) * w0 + heat.astype(np.uint16) * w1) >> 8
        return np.ascontiguousarray(out.astype(np.uint8))

    if mode == "Reflectance Delta":
        # Fast integer luma approximation: (77*R + 150*G + 29*B) >> 8
        vis_lum = (
            rgb_u8[..., 0].astype(np.uint16) * 77
            + rgb_u8[..., 1].astype(np.uint16) * 150
            + rgb_u8[..., 2].astype(np.uint16) * 29
        ) >> 8
        delta_idx = np.clip(
            128 + ((ir_u8.astype(np.int16) - vis_lum.astype(np.int16)) >> 1), 0, 255
        ).astype(np.uint8)
        delta_rgb = _DIVERGING_LUT[delta_idx]
        w1 = int(round(alpha * 256))
        w0 = 256 - w1
        out = (rgb_u8.astype(np.uint16) * w0 + delta_rgb.astype(np.uint16) * w1) >> 8
        return np.ascontiguousarray(out.astype(np.uint8))

    if mode == "Split Comparison":
        h, w = rgb_u8.shape[:2]
        split_x = int(np.clip(split_ratio, 0.0, 1.0) * w)
        out = rgb_u8.copy()
        if split_x < w:
            out[:, split_x:, :] = ir_u8[:, split_x:, None]
        if draw_split_line and 0 <= split_x < w:
            x0 = max(0, split_x - 1)
            x1 = min(w, split_x + 1)
            out[:, x0:x1, 0] = 0
            out[:, x0:x1, 1] = 220
            out[:, x0:x1, 2] = 255
        return np.ascontiguousarray(out)

    # Fallback: alpha blend
    inv = 1.0 - alpha
    out = rgb_u8.astype(np.float32) * inv + ir_u8[..., None].astype(np.float32) * alpha
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def render_overlay(
    rgb_img: Image.Image,
    aligned_ir: Image.Image,
    mode: str = "IR Red Tint",
    opacity: float = 0.5,
    split_ratio: float = 0.5,
    tone: IrToneParams | None = None,
    draw_split_line: bool = True,
) -> Image.Image:
    """PIL-friendly wrapper around render_overlay_array (used for export & tests)."""
    rgb = rgb_img if rgb_img.mode == "RGB" else rgb_img.convert("RGB")
    ir = aligned_ir if aligned_ir.mode == "L" else aligned_ir.convert("L")
    if ir.size != rgb.size:
        ir = ir.resize(rgb.size, Image.Resampling.BILINEAR)

    rgb_u8 = np.asarray(rgb, dtype=np.uint8)
    ir_u8 = np.asarray(ir, dtype=np.uint8)
    if tone is not None:
        ir_u8 = enhance_ir_array(ir_u8, tone)

    out_u8 = render_overlay_array(
        rgb_u8,
        ir_u8,
        mode=mode,
        opacity=opacity,
        split_ratio=split_ratio,
        draw_split_line=False,
    )
    out_img = Image.fromarray(out_u8, mode="RGB")
    if mode == "Split Comparison" and draw_split_line:
        w, h = out_img.size
        split_x = int(np.clip(split_ratio, 0.0, 1.0) * w)
        draw = ImageDraw.Draw(out_img)
        draw.line([(split_x, 0), (split_x, h)], fill=(0, 220, 255), width=2)
    return out_img
