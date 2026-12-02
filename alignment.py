"""Image alignment, phase-correlation auto-align, and overlay rendering."""

from dataclasses import dataclass
import math
import numpy as np
from PIL import Image, ImageDraw


OVERLAY_MODES = [
    "Alpha Blend",
    "IR Red Tint",
    "IR Heatmap",
    "Split Comparison",
]


@dataclass
class AlignmentParams:
    """Affine alignment parameters for mapping IR onto RGB."""

    dx: float = 0.0
    dy: float = 0.0
    scale: float = 1.0
    angle_deg: float = 0.0


def _build_heatmap_lut() -> np.ndarray:
    """Build a 256x3 uint8 thermal/inferno-style LUT."""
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


_HEATMAP_LUT = _build_heatmap_lut()


def transform_ir_to_rgb(
    ir_img: Image.Image,
    target_size: tuple[int, int],
    params: AlignmentParams,
) -> Image.Image:
    """Warp an IR greyscale image into the RGB image's coordinate frame."""
    tw, th = target_size
    iw, ih = ir_img.size
    if iw == 0 or ih == 0 or tw == 0 or th == 0:
        return Image.new("L", target_size, 0)

    base_scale = min(tw / iw, th / ih)
    total_scale = max(0.05, base_scale * params.scale)
    inv_s = 1.0 / total_scale

    theta = math.radians(params.angle_deg)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)

    cx_out = tw / 2.0 + params.dx
    cy_out = th / 2.0 + params.dy
    cx_in = iw / 2.0
    cy_in = ih / 2.0

    a = inv_s * cos_t
    b = -inv_s * sin_t
    c = cx_in - (a * cx_out + b * cy_out)

    d = inv_s * sin_t
    e = inv_s * cos_t
    f = cy_in - (d * cx_out + e * cy_out)

    grey = ir_img.convert("L")
    return grey.transform(
        target_size,
        Image.Transform.AFFINE,
        (a, b, c, d, e, f),
        resample=Image.Resampling.BILINEAR,
        fillcolor=0,
    )


def render_overlay(
    rgb_img: Image.Image,
    aligned_ir: Image.Image,
    mode: str = "Alpha Blend",
    opacity: float = 0.5,
    split_ratio: float = 0.5,
) -> Image.Image:
    """Composite the RGB image and aligned IR image according to the chosen mode."""
    rgb = rgb_img.convert("RGB")
    ir_l = aligned_ir.convert("L")
    alpha = float(np.clip(opacity, 0.0, 1.0))

    if mode == "Alpha Blend":
        return Image.blend(rgb, ir_l.convert("RGB"), alpha)

    rgb_arr = np.asarray(rgb, dtype=np.float32)
    ir_arr = np.asarray(ir_l, dtype=np.float32)

    if mode == "IR Red Tint":
        tint = np.zeros_like(rgb_arr)
        tint[..., 0] = ir_arr
        blended = (1.0 - alpha) * rgb_arr + alpha * tint
        return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), "RGB")

    if mode == "IR Heatmap":
        ir_idx = np.asarray(ir_l, dtype=np.uint8)
        heat = _HEATMAP_LUT[ir_idx].astype(np.float32)
        blended = (1.0 - alpha) * rgb_arr + alpha * heat
        return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), "RGB")

    if mode == "Split Comparison":
        w, h = rgb.size
        split_x = int(np.clip(split_ratio, 0.0, 1.0) * w)
        out = rgb.copy()
        if split_x < w:
            ir_rgb = ir_l.convert("RGB")
            right_crop = ir_rgb.crop((split_x, 0, w, h))
            out.paste(right_crop, (split_x, 0))
        draw = ImageDraw.Draw(out)
        draw.line([(split_x, 0), (split_x, h)], fill=(0, 220, 255), width=2)
        return out

    return Image.blend(rgb, ir_l.convert("RGB"), alpha)


def _edge_magnitude(arr: np.ndarray) -> np.ndarray:
    """Compute normalized finite-difference edge magnitude for phase correlation."""
    arr_f = arr.astype(np.float32)
    gx = np.zeros_like(arr_f)
    gy = np.zeros_like(arr_f)
    gx[:, :-1] = arr_f[:, 1:] - arr_f[:, :-1]
    gy[:-1, :] = arr_f[1:, :] - arr_f[:-1, :]
    mag = np.hypot(gx, gy)
    mag -= mag.mean()
    std = mag.std()
    if std > 1e-6:
        mag /= std
    return mag


def estimate_translation(
    rgb_img: Image.Image,
    ir_img: Image.Image,
    params: AlignmentParams,
) -> tuple[float, float]:
    """Estimate (dx, dy) translation to align IR edges onto RGB edges."""
    tw, th = rgb_img.size
    # Render IR at current scale/angle with zero translation
    neutral = AlignmentParams(dx=0.0, dy=0.0, scale=params.scale, angle_deg=params.angle_deg)
    ir_scaled = transform_ir_to_rgb(ir_img, (tw, th), neutral)

    rgb_edges = _edge_magnitude(np.asarray(rgb_img.convert("L")))
    ir_edges = _edge_magnitude(np.asarray(ir_scaled))

    f_rgb = np.fft.rfft2(rgb_edges)
    f_ir = np.fft.rfft2(ir_edges)
    cross = f_rgb * np.conj(f_ir)
    denom = np.abs(cross) + 1e-8
    corr = np.fft.irfft2(cross / denom, s=rgb_edges.shape)

    max_y, max_x = np.unravel_index(np.argmax(corr), corr.shape)
    if max_y > th // 2:
        max_y -= th
    if max_x > tw // 2:
        max_x -= tw

    return float(max_x), float(max_y)
