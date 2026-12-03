"""Image alignment, phase-correlation auto-align, and overlay rendering."""

from dataclasses import dataclass
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter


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


def _smoothed_grad_mag(img: Image.Image, blur_radius: float = 1.5) -> np.ndarray:
    """Compute Gaussian-smoothed gradient magnitude emphasizing structural edges."""
    blurred = img.convert("L").filter(ImageFilter.GaussianBlur(radius=blur_radius))
    arr = np.asarray(blurred, dtype=np.float32)
    gx = np.zeros_like(arr)
    gy = np.zeros_like(arr)
    gx[:, 1:-1] = 0.5 * (arr[:, 2:] - arr[:, :-2])
    gy[1:-1, :] = 0.5 * (arr[2:, :] - arr[:-2, :])
    return np.hypot(gx, gy)


def _edge_taper_mask(h: int, w: int, margin: int = 6) -> np.ndarray:
    """Create a 2D mask that zeros out border artifacts and tapers smoothly."""
    wy = np.ones(h, dtype=np.float32)
    wx = np.ones(w, dtype=np.float32)
    m_y = min(margin, h // 4)
    m_x = min(margin, w // 4)
    if m_y > 0:
        ramp_y = 0.5 * (1.0 - np.cos(np.pi * np.arange(m_y, dtype=np.float32) / m_y))
        wy[:m_y] = ramp_y
        wy[-m_y:] = ramp_y[::-1]
    if m_x > 0:
        ramp_x = 0.5 * (1.0 - np.cos(np.pi * np.arange(m_x, dtype=np.float32) / m_x))
        wx[:m_x] = ramp_x
        wx[-m_x:] = ramp_x[::-1]
    return wy[:, None] * wx[None, :]


def _correlate_grad_shift(
    rgb_grad: np.ndarray,
    ir_grad: np.ndarray,
    max_dx: int,
    max_dy: int,
) -> tuple[float, float, float]:
    """Find (dx, dy, score) maximizing linear cross-correlation of gradient maps."""
    th, tw = rgb_grad.shape
    ih, iw = ir_grad.shape

    # Pad to avoid circular wraparound artifacts.
    fh = 1 << int(np.ceil(np.log2(th + ih)))
    fw = 1 << int(np.ceil(np.log2(tw + iw)))

    f_rgb = np.fft.rfft2(rgb_grad, s=(fh, fw))
    f_ir = np.fft.rfft2(ir_grad, s=(fh, fw))
    corr = np.fft.irfft2(f_rgb * np.conj(f_ir), s=(fh, fw))

    # Shift (0, 0) corresponds to centering IR inside RGB:
    # top-left of IR at (ox, oy) = ((tw - iw) / 2, (th - ih) / 2).
    base_x = (tw - iw) / 2.0
    base_y = (th - ih) / 2.0

    best_score = -1.0
    best_dx = 0.0
    best_dy = 0.0

    norm = float(np.sqrt(np.sum(ir_grad**2) * np.sum(rgb_grad**2)) + 1e-8)

    for dy in range(-max_dy, max_dy + 1):
        oy = int(round(base_y + dy))
        cy = oy % fh
        row = corr[cy]
        for dx in range(-max_dx, max_dx + 1):
            ox = int(round(base_x + dx))
            val = float(row[ox % fw])
            if val > best_score:
                best_score = val
                best_dx = float(dx)
                best_dy = float(dy)

    return best_dx, best_dy, best_score / norm


def estimate_alignment(
    rgb_img: Image.Image,
    ir_img: Image.Image,
    params: AlignmentParams,
) -> tuple[float, float, float]:
    """Estimate (dx, dy, scale) to align IR edges onto RGB edges via multi-scale correlation."""
    tw, th = rgb_img.size
    iw, ih = ir_img.size
    if tw == 0 or th == 0 or iw == 0 or ih == 0:
        return params.dx, params.dy, params.scale

    # Work at ~half resolution for coarse multi-scale search, then refine at full res.
    ds = 2 if max(tw, th) >= 480 else 1
    stw, sth = max(64, tw // ds), max(64, th // ds)
    rgb_small = rgb_img.resize((stw, sth), Image.Resampling.BILINEAR)
    rgb_grad_s = _smoothed_grad_mag(rgb_small, blur_radius=1.2)
    rgb_grad_s = np.maximum(0.0, rgb_grad_s - rgb_grad_s.mean())

    ir_base_full = ir_img.convert("L")
    if abs(params.angle_deg) > 1e-3:
        ir_base_full = ir_base_full.rotate(
            -params.angle_deg, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=0
        )

    base_scale_s = min(stw / iw, sth / ih)
    max_dx_s = max(8, int(stw * 0.15))
    max_dy_s = max(8, int(sth * 0.15))

    coarse_scales = [0.80, 0.88, 0.94, 1.00, 1.06, 1.12, 1.20]
    if all(abs(params.scale - s) > 0.04 for s in coarse_scales):
        coarse_scales.append(params.scale)

    best_scale = params.scale
    best_score = -1.0

    rgb_grad_s = rgb_grad_s - rgb_grad_s.mean()

    for sc in coarse_scales:
        total_s = max(0.05, base_scale_s * sc)
        siw = max(16, int(round(iw * total_s)))
        sih = max(16, int(round(ih * total_s)))
        ir_resized = ir_base_full.resize((siw, sih), Image.Resampling.BILINEAR)
        ir_grad = _smoothed_grad_mag(ir_resized, blur_radius=1.2)
        mask = _edge_taper_mask(sih, siw, margin=6)
        ir_grad = (ir_grad - ir_grad.mean()) * mask
        _, _, score = _correlate_grad_shift(rgb_grad_s, ir_grad, max_dx_s, max_dy_s)
        if score > best_score:
            best_score = score
            best_scale = sc

    # Fine scale refinement around best_scale
    fine_scales = [
        max(0.25, min(3.0, best_scale + delta))
        for delta in (-0.04, -0.02, 0.0, 0.02, 0.04)
    ]
    for sc in fine_scales:
        total_s = max(0.05, base_scale_s * sc)
        siw = max(16, int(round(iw * total_s)))
        sih = max(16, int(round(ih * total_s)))
        ir_resized = ir_base_full.resize((siw, sih), Image.Resampling.BILINEAR)
        ir_grad = _smoothed_grad_mag(ir_resized, blur_radius=1.2)
        mask = _edge_taper_mask(sih, siw, margin=6)
        ir_grad = (ir_grad - ir_grad.mean()) * mask
        _, _, score = _correlate_grad_shift(rgb_grad_s, ir_grad, max_dx_s, max_dy_s)
        if score > best_score:
            best_score = score
            best_scale = sc

    # Final full-resolution translation pass at best_scale
    rgb_grad_f = _smoothed_grad_mag(rgb_img, blur_radius=1.5)
    rgb_grad_f = rgb_grad_f - rgb_grad_f.mean()

    base_scale_f = min(tw / iw, th / ih)
    total_f = max(0.05, base_scale_f * best_scale)
    fiw = max(16, int(round(iw * total_f)))
    fih = max(16, int(round(ih * total_f)))
    ir_full = ir_base_full.resize((fiw, fih), Image.Resampling.BILINEAR)
    ir_grad_f = _smoothed_grad_mag(ir_full, blur_radius=1.5)
    mask_f = _edge_taper_mask(fih, fiw, margin=8)
    ir_grad_f = (ir_grad_f - ir_grad_f.mean()) * mask_f

    dx, dy, _ = _correlate_grad_shift(
        rgb_grad_f, ir_grad_f, max(16, int(tw * 0.15)), max(16, int(th * 0.15))
    )
    return dx, dy, best_scale


def estimate_translation(
    rgb_img: Image.Image,
    ir_img: Image.Image,
    params: AlignmentParams,
) -> tuple[float, float]:
    """Estimate (dx, dy) translation to align IR edges onto RGB edges."""
    dx, dy, _ = estimate_alignment(rgb_img, ir_img, params)
    return dx, dy
