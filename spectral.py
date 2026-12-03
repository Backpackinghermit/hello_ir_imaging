"""Channel swapping and uncalibrated RGB+IR spectral approximation."""

import numpy as np
from PIL import Image


CHANNEL_NAMES = ("R", "G", "B", "IR")
BAND_WAVELENGTHS_NM = (460.0, 540.0, 630.0, 850.0)


def apply_channel_swap(
    rgb_img: Image.Image,
    aligned_ir: Image.Image,
    mapping: tuple[str, str, str],
) -> Image.Image:
    """Build an RGB image by mapping each output channel to one of R, G, B, or IR."""
    rgb = rgb_img.convert("RGB")
    ir = aligned_ir.convert("L")
    if ir.size != rgb.size:
        ir = ir.resize(rgb.size, Image.Resampling.BILINEAR)

    r_ch, g_ch, b_ch = rgb.split()
    sources = {
        "R": r_ch,
        "G": g_ch,
        "B": b_ch,
        "IR": ir,
    }
    out_channels = [sources.get(name, r_ch) for name in mapping]
    return Image.merge("RGB", tuple(out_channels))


def sample_region_bands(
    rgb_img: Image.Image,
    aligned_ir: Image.Image,
    cx: int,
    cy: int,
    radius: int = 5,
) -> tuple[float, float, float, float]:
    """Sample mean normalized (R, G, B, IR) intensities in [0, 1] around (cx, cy)."""
    rgb = rgb_img.convert("RGB")
    ir = aligned_ir.convert("L")
    if ir.size != rgb.size:
        ir = ir.resize(rgb.size, Image.Resampling.BILINEAR)

    w, h = rgb.size
    x0 = max(0, cx - radius)
    x1 = min(w, cx + radius + 1)
    y0 = max(0, cy - radius)
    y1 = min(h, cy + radius + 1)
    if x1 <= x0 or y1 <= y0:
        return 0.0, 0.0, 0.0, 0.0

    rgb_crop = np.asarray(rgb.crop((x0, y0, x1, y1)), dtype=np.float32) / 255.0
    ir_crop = np.asarray(ir.crop((x0, y0, x1, y1)), dtype=np.float32) / 255.0
    r_val, g_val, b_val = rgb_crop.mean(axis=(0, 1))
    ir_val = float(ir_crop.mean())
    return float(r_val), float(g_val), float(b_val), ir_val


def approximate_spectrum(
    r_val: float,
    g_val: float,
    b_val: float,
    ir_val: float,
    wl_min: float = 400.0,
    wl_max: float = 950.0,
    step_nm: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Approximate a smooth 400-950 nm spectrum from (R, G, B, IR@850nm) bands.

    Uses smooth cosine interpolation between the 4 anchor wavelengths
    (460, 540, 630, 850 nm) with Gaussian roll-off outside [460, 850] nm.
    """
    anchors = np.array(BAND_WAVELENGTHS_NM, dtype=np.float32)
    vals = np.clip(np.array([b_val, g_val, r_val, ir_val], dtype=np.float32), 0.0, 1.0)

    wavelengths = np.arange(wl_min, wl_max + 0.5 * step_nm, step_nm, dtype=np.float32)
    intensities = np.zeros_like(wavelengths)

    for i, wl in enumerate(wavelengths):
        if wl <= anchors[0]:
            sigma = 40.0
            intensities[i] = vals[0] * float(np.exp(-0.5 * ((anchors[0] - wl) / sigma) ** 2))
        elif wl >= anchors[-1]:
            sigma = 55.0
            intensities[i] = vals[-1] * float(np.exp(-0.5 * ((wl - anchors[-1]) / sigma) ** 2))
        else:
            idx = int(np.searchsorted(anchors, wl) - 1)
            t = (wl - anchors[idx]) / (anchors[idx + 1] - anchors[idx])
            smooth_t = 0.5 * (1.0 - float(np.cos(np.pi * t)))
            intensities[i] = (1.0 - smooth_t) * vals[idx] + smooth_t * vals[idx + 1]

    return wavelengths, intensities
