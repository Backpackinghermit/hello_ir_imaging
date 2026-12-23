"""Analysis of alternating Windows Hello IR emitter strobe frames for IRR and VIIL."""

from __future__ import annotations

import numpy as np
from PIL import Image

from hello_ir.camera.models import IrFrameSet


def analyze_ir_candidates(
    candidates: list[Image.Image],
    strobe_delta_threshold: float = 3.0,
) -> IrFrameSet:
    """Classify candidate IR frames into IR Reflection (brighter) and VIIL (darker).

    Windows Hello NIR cameras pulse their 850 nm emitter on alternating frames:
    - Brighter frame (emitter ON): IR reflection (IRR).
    - Darker frame (emitter OFF): Visible-Induced IR Luminescence (VIIL) under visible light.
    """
    if not candidates:
        raise ValueError("At least one IR candidate frame is required")

    grey_frames = [img if img.mode == "L" else img.convert("L") for img in candidates]
    arrays = [np.asarray(img, dtype=np.float32) for img in grey_frames]
    means = [float(arr.mean()) for arr in arrays]

    brightest_idx = max(range(len(means)), key=lambda i: means[i])
    darkest_idx = min(range(len(means)), key=lambda i: means[i])
    strobe_delta = float(means[brightest_idx] - means[darkest_idx])

    has_strobe_pair = (
        len(grey_frames) >= 2
        and brightest_idx != darkest_idx
        and strobe_delta >= strobe_delta_threshold
    )

    flash_on = grey_frames[brightest_idx]
    if len(grey_frames) >= 2:
        if darkest_idx == brightest_idx:
            darkest_idx = 0 if brightest_idx != 0 else 1
        flash_off = grey_frames[darkest_idx]
    else:
        flash_off = None

    ambient_subtracted = None
    if has_strobe_pair and flash_off is not None:
        diff = np.clip(arrays[brightest_idx] - arrays[darkest_idx], 0.0, 255.0).astype(np.uint8)
        ambient_subtracted = Image.fromarray(diff, mode="L")

    return IrFrameSet(
        candidates=grey_frames,
        means=means,
        flash_on=flash_on,
        flash_off=flash_off,
        ambient_subtracted=ambient_subtracted,
        has_strobe_pair=has_strobe_pair,
        strobe_delta=strobe_delta,
    )
