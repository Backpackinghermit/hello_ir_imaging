"""Fast affine IR-to-RGB registration, sub-pixel multi-scale FFT auto-align, and presets."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import os
import sys
from typing import Any, Optional

import numpy as np
from PIL import Image, ImageFilter


@dataclass
class AlignmentParams:
    """Affine alignment parameters for mapping IR onto RGB."""

    dx: float = 0.0
    dy: float = 0.0
    scale: float = 1.0
    angle_deg: float = 0.0

    def clamped(self) -> AlignmentParams:
        return AlignmentParams(
            dx=float(max(-800.0, min(800.0, self.dx))),
            dy=float(max(-800.0, min(800.0, self.dy))),
            scale=float(max(0.20, min(3.50, self.scale))),
            angle_deg=float(max(-45.0, min(45.0, self.angle_deg))),
        )

    def copy(self) -> AlignmentParams:
        return AlignmentParams(self.dx, self.dy, self.scale, self.angle_deg)

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AlignmentParams:
        return cls(
            dx=float(data.get("dx", 0.0)),
            dy=float(data.get("dy", 0.0)),
            scale=float(data.get("scale", 1.0)),
            angle_deg=float(data.get("angle_deg", 0.0)),
        ).clamped()


@dataclass(frozen=True)
class AlignmentResult:
    """Estimated alignment parameters and normalized cross-correlation confidence."""

    dx: float
    dy: float
    scale: float
    angle_deg: float
    score: float

    def to_params(self) -> AlignmentParams:
        return AlignmentParams(
            dx=self.dx,
            dy=self.dy,
            scale=self.scale,
            angle_deg=self.angle_deg,
        ).clamped()


def transform_ir_to_rgb(
    ir_img: Image.Image,
    target_size: tuple[int, int],
    params: AlignmentParams,
    resample: Image.Resampling = Image.Resampling.BILINEAR,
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

    grey = ir_img if ir_img.mode == "L" else ir_img.convert("L")
    return grey.transform(
        target_size,
        Image.Transform.AFFINE,
        (a, b, c, d, e, f),
        resample=resample,
        fillcolor=0,
    )


def _smoothed_grad_mag(img: Image.Image, blur_radius: float = 1.4) -> np.ndarray:
    """Compute Gaussian-smoothed Sobel-like gradient magnitude emphasizing structural edges."""
    grey = img if img.mode == "L" else img.convert("L")
    if blur_radius > 0:
        grey = grey.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    arr = np.asarray(grey, dtype=np.float32)
    gx = np.zeros_like(arr)
    gy = np.zeros_like(arr)
    gx[:, 1:-1] = 0.5 * (arr[:, 2:] - arr[:, :-2])
    gy[1:-1, :] = 0.5 * (arr[2:, :] - arr[:-2, :])
    return np.hypot(gx, gy)


def _edge_taper_mask(h: int, w: int, margin: int = 6) -> np.ndarray:
    """Create a 2D cosine-tapered mask suppressing image border artifacts."""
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


def _parabolic_peak_offset(v_minus: float, v_center: float, v_plus: float) -> float:
    """Return sub-pixel peak offset in [-0.5, 0.5] via 3-point parabolic fit."""
    denom = v_minus - 2.0 * v_center + v_plus
    if abs(denom) < 1e-12:
        return 0.0
    delta = 0.5 * (v_minus - v_plus) / denom
    return float(max(-0.5, min(0.5, delta)))


def _next_smooth_len(n: int) -> int:
    """Return smallest 5-smooth integer >= n (fast for PocketFFT without huge pow2 padding)."""
    target = max(2, int(n))
    best = 1 << int(math.ceil(math.log2(target)))
    p5 = 1
    while p5 < best:
        p35 = p5
        while p35 < best:
            rem = (target + p35 - 1) // p35
            p2 = 1 << max(0, (rem - 1).bit_length())
            cand = p35 * p2
            if target <= cand < best:
                best = cand
            p35 *= 3
        p5 *= 5
    return best


def _correlate_with_precomputed_rgb(
    f_rgb: np.ndarray,
    rgb_energy: float,
    th: int,
    tw: int,
    fh: int,
    fw: int,
    ir_grad: np.ndarray,
    max_dx: int,
    max_dy: int,
) -> tuple[float, float, float]:
    """Cross-correlate an IR gradient map against a precomputed RGB FFT."""
    ih, iw = ir_grad.shape
    ir_energy = float(np.sum(ir_grad * ir_grad))
    if ir_energy < 1e-10 or rgb_energy < 1e-10:
        return 0.0, 0.0, 0.0

    f_ir = np.fft.rfft2(ir_grad, s=(fh, fw))
    corr = np.fft.irfft2(f_rgb * np.conj(f_ir), s=(fh, fw))

    base_x = int(round((tw - iw) / 2.0))
    base_y = int(round((th - ih) / 2.0))

    ys = (np.arange(-max_dy, max_dy + 1) + base_y) % fh
    xs = (np.arange(-max_dx, max_dx + 1) + base_x) % fw
    window = corr[np.ix_(ys, xs)]
    iy, ix = np.unravel_index(int(np.argmax(window)), window.shape)
    best_val = float(window[iy, ix])

    sub_x = 0.0
    sub_y = 0.0
    if 0 < ix < window.shape[1] - 1:
        sub_x = _parabolic_peak_offset(
            float(window[iy, ix - 1]), best_val, float(window[iy, ix + 1])
        )
    if 0 < iy < window.shape[0] - 1:
        sub_y = _parabolic_peak_offset(
            float(window[iy - 1, ix]), best_val, float(window[iy + 1, ix])
        )

    best_dx = float(ix - max_dx) + sub_x
    best_dy = float(iy - max_dy) + sub_y
    norm = math.sqrt(ir_energy * rgb_energy) + 1e-8
    return best_dx, best_dy, best_val / norm


def _prepare_ir_grad(
    ir_base: Image.Image,
    target_w: int,
    target_h: int,
    blur_radius: float,
    margin: int,
) -> np.ndarray:
    resized = ir_base.resize((target_w, target_h), Image.Resampling.BILINEAR)
    grad = _smoothed_grad_mag(resized, blur_radius=blur_radius)
    mask = _edge_taper_mask(target_h, target_w, margin=margin)
    return (grad - float(grad.mean())) * mask


def estimate_alignment(
    rgb_img: Image.Image,
    ir_img: Image.Image,
    params: AlignmentParams,
    estimate_rotation: bool = True,
    max_shift_frac: float = 0.22,
) -> AlignmentResult:
    """Estimate (dx, dy, scale, angle_deg) via precomputed multi-scale sub-pixel FFT correlation."""
    tw, th = rgb_img.size
    iw, ih = ir_img.size
    if tw == 0 or th == 0 or iw == 0 or ih == 0:
        return AlignmentResult(params.dx, params.dy, params.scale, params.angle_deg, 0.0)

    # Downsample so coarse search stays fast (~400-500px wide) even on 4K/1080p inputs
    ds = max(1.0, max(tw, th) / 420.0)
    stw = max(64, int(round(tw / ds)))
    sth = max(64, int(round(th / ds)))

    rgb_small = rgb_img.convert("L").resize((stw, sth), Image.Resampling.BILINEAR)
    rgb_grad_s = _smoothed_grad_mag(rgb_small, blur_radius=1.2)
    rgb_grad_s = rgb_grad_s - float(rgb_grad_s.mean())
    rgb_energy_s = float(np.sum(rgb_grad_s * rgb_grad_s))

    ir_l = ir_img if ir_img.mode == "L" else ir_img.convert("L")
    base_scale_s = min(stw / iw, sth / ih)
    max_dx_s = max(12, int(round(stw * max_shift_frac)))
    max_dy_s = max(12, int(round(sth * max_shift_frac)))

    coarse_scales = [0.76, 0.84, 0.92, 1.00, 1.08, 1.16, 1.24]
    if all(abs(params.scale - s) > 0.04 for s in coarse_scales):
        coarse_scales.append(max(0.25, min(3.0, params.scale)))

    # Precompute RGB FFT ONCE at a size large enough for all candidate scales
    max_sc = max(max(coarse_scales), params.scale) + 0.08
    max_siw = max(16, int(round(iw * base_scale_s * max_sc)))
    max_sih = max(16, int(round(ih * base_scale_s * max_sc)))
    fh_s = _next_smooth_len(sth + max_sih)
    fw_s = _next_smooth_len(stw + max_siw)
    f_rgb_s = np.fft.rfft2(rgb_grad_s, s=(fh_s, fw_s))

    def eval_candidate(base_img: Image.Image, sc: float) -> tuple[float, float, float]:
        total_s = max(0.05, base_scale_s * sc)
        siw = max(16, int(round(iw * total_s)))
        sih = max(16, int(round(ih * total_s)))
        ir_grad = _prepare_ir_grad(base_img, siw, sih, blur_radius=1.2, margin=6)
        return _correlate_with_precomputed_rgb(
            f_rgb_s, rgb_energy_s, sth, stw, fh_s, fw_s, ir_grad, max_dx_s, max_dy_s
        )

    ir_rot_init = (
        ir_l.rotate(params.angle_deg, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=0)
        if abs(params.angle_deg) > 1e-3
        else ir_l
    )

    best_scale = params.scale
    best_angle = params.angle_deg
    best_score = -1.0

    # Stage 1: Coarse scale search
    for sc in coarse_scales:
        _, _, score = eval_candidate(ir_rot_init, sc)
        if score > best_score:
            best_score = score
            best_scale = sc

    # Stage 2: Fine scale refinement around best_scale
    for delta in (-0.04, -0.02, 0.02, 0.04):
        sc = max(0.25, min(3.0, best_scale + delta))
        _, _, score = eval_candidate(ir_rot_init, sc)
        if score > best_score:
            best_score = score
            best_scale = sc

    # Stage 3: Small-angle rotation search around params.angle_deg
    if estimate_rotation:
        for d_ang in (-3.0, -2.0, -1.0, 1.0, 2.0, 3.0):
            cand_ang = params.angle_deg + d_ang
            ir_rot = ir_l.rotate(
                cand_ang, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=0
            )
            _, _, score = eval_candidate(ir_rot, best_scale)
            if score > best_score:
                best_score = score
                best_angle = cand_ang

        for d_ang in (-0.5, 0.5):
            cand_ang = best_angle + d_ang
            ir_rot = ir_l.rotate(
                cand_ang, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=0
            )
            _, _, score = eval_candidate(ir_rot, best_scale)
            if score > best_score:
                best_score = score
                best_angle = cand_ang

    # Stage 4: Full-resolution sub-pixel translation pass at (best_scale, best_angle)
    ir_best_rot = (
        ir_l.rotate(best_angle, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=0)
        if abs(best_angle) > 1e-3
        else ir_l
    )
    rgb_grad_f = _smoothed_grad_mag(rgb_img, blur_radius=1.4)
    rgb_grad_f = rgb_grad_f - float(rgb_grad_f.mean())
    rgb_energy_f = float(np.sum(rgb_grad_f * rgb_grad_f))

    base_scale_f = min(tw / iw, th / ih)
    total_f = max(0.05, base_scale_f * best_scale)
    fiw = max(16, int(round(iw * total_f)))
    fih = max(16, int(round(ih * total_f)))
    ir_grad_f = _prepare_ir_grad(ir_best_rot, fiw, fih, blur_radius=1.4, margin=8)

    fh_f = _next_smooth_len(th + fih)
    fw_f = _next_smooth_len(tw + fiw)
    f_rgb_f = np.fft.rfft2(rgb_grad_f, s=(fh_f, fw_f))
    dx, dy, final_score = _correlate_with_precomputed_rgb(
        f_rgb_f,
        rgb_energy_f,
        th,
        tw,
        fh_f,
        fw_f,
        ir_grad_f,
        max(16, int(round(tw * max_shift_frac))),
        max(16, int(round(th * max_shift_frac))),
    )
    return AlignmentResult(
        dx=dx,
        dy=dy,
        scale=best_scale,
        angle_deg=best_angle,
        score=final_score,
    )


def _default_presets_path() -> str:
    if sys.platform == "win32":
        base = os.environ.get("APPDATA") or os.path.expanduser("~")
    else:
        base = os.environ.get("XDG_CONFIG_HOME") or os.path.join(
            os.path.expanduser("~"), ".config"
        )
    return os.path.join(base, "hello_ir_imaging", "alignment_presets.json")


class AlignmentPresetStore:
    """Lightweight JSON store remembering alignment presets per RGB+IR camera pair."""

    def __init__(self, path: Optional[str] = None) -> None:
        self.path = path or _default_presets_path()

    def _load_all(self) -> dict[str, dict[str, float]]:
        try:
            with open(self.path, encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def get(self, key: str) -> Optional[AlignmentParams]:
        entry = self._load_all().get(key)
        if not isinstance(entry, dict):
            return None
        return AlignmentParams.from_dict(entry)

    def save(self, key: str, params: AlignmentParams) -> bool:
        data = self._load_all()
        data[key] = params.clamped().to_dict()
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(self.path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            return True
        except OSError:
            return False
