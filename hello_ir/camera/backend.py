"""Cross-platform camera discovery, streaming, and dual-capture router (Linux + Windows)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import sys
import time
from typing import Any, Optional

import numpy as np
from PIL import Image

from hello_ir.camera.gst_backend import (
    VideoStream as GstVideoStream,
    _is_transient_error,
    gst_native_available,
)
from hello_ir.camera.models import CameraDevice, CameraMode, CapturePairResult, IrFrameSet
from hello_ir.camera.strobe import analyze_ir_candidates
from hello_ir.camera.v4l2 import discover_cameras as discover_v4l2_cameras
from hello_ir.camera.win_backend import (
    OPENCV_PREFIX,
    WINRT_PREFIX,
    create_windows_video_stream,
    discover_windows_cameras,
    windows_backend_name,
)


def backend_name() -> str:
    """Return a human-readable name for the active OS camera backend."""
    if sys.platform == "win32":
        return windows_backend_name()
    return "Native GStreamer" if gst_native_available() else "gst-launch CLI"


def discover_cameras() -> list[CameraDevice]:
    """Discover RGB and IR cameras on the current platform (Linux V4L2 or Windows WinRT/OpenCV)."""
    if sys.platform == "win32":
        return discover_windows_cameras()
    return discover_v4l2_cameras()


def open_video_stream(
    device: str,
    mode: CameraMode,
    as_grey: bool = False,
    drop_old: bool = True,
) -> Any:
    """Create the appropriate platform video stream for a discovered device."""
    if sys.platform == "win32" or device.startswith((WINRT_PREFIX, OPENCV_PREFIX)):
        return create_windows_video_stream(device, mode, as_grey=as_grey, drop_old=drop_old)
    return GstVideoStream(device, mode, as_grey=as_grey, drop_old=drop_old)


def capture_rgb_frame(
    device: str,
    mode: CameraMode,
    warmup_frames: int = 4,
    timeout_sec: float = 8.0,
) -> Image.Image:
    """Capture a settled RGB frame from any supported Linux or Windows camera."""
    target_frames = max(1, warmup_frames + 1)
    last_err = ""

    for attempt in range(3):
        last_arr: Optional[np.ndarray] = None
        deadline = time.monotonic() + timeout_sec
        try:
            with open_video_stream(device, mode, as_grey=False, drop_old=False) as stream:
                count = 0
                while count < target_frames and time.monotonic() < deadline:
                    rem = max(0.2, deadline - time.monotonic())
                    frame = stream.read_frame(timeout_sec=min(2.0, rem))
                    if frame is None:
                        continue
                    last_arr = frame
                    count += 1
        except Exception as exc:
            last_err = str(exc)
            if attempt < 2 and _is_transient_error(last_err):
                time.sleep(0.25)
                continue
            raise RuntimeError(f"RGB capture failed ({mode.label}): {last_err}") from exc

        if last_arr is not None:
            return Image.fromarray(last_arr, mode="RGB")
        last_err = "timed out waiting for RGB frames"
        if attempt < 2:
            time.sleep(0.25)

    raise RuntimeError(f"RGB capture failed ({mode.label}): {last_err}")


def capture_ir_frames(
    device: str,
    mode: CameraMode,
    settle_frames: int = 8,
    max_frames: int = 60,
    warmup_frames: Optional[int] = None,
    timeout_sec: float = 8.0,
    burst_frames: int = 6,
) -> IrFrameSet:
    """Capture settled IR frames and separate brighter (IR reflection) vs darker (VIIL) phases."""
    last_err = ""
    burst = max(2, burst_frames)
    fixed_total = (max(burst, warmup_frames + burst)) if warmup_frames is not None else None

    for attempt in range(3):
        frames: list[np.ndarray] = []
        first_non_blank_idx: Optional[int] = None
        deadline = time.monotonic() + timeout_sec

        try:
            with open_video_stream(device, mode, as_grey=True, drop_old=False) as stream:
                limit = fixed_total if fixed_total is not None else max_frames
                while len(frames) < limit and time.monotonic() < deadline:
                    rem = max(0.2, deadline - time.monotonic())
                    frame = stream.read_frame(timeout_sec=min(2.0, rem))
                    if frame is None:
                        continue
                    frames.append(frame)
                    if fixed_total is None:
                        if int(frame.max()) > int(frame.min()) and first_non_blank_idx is None:
                            first_non_blank_idx = len(frames) - 1
                        if (
                            first_non_blank_idx is not None
                            and len(frames) - first_non_blank_idx >= settle_frames + burst
                        ):
                            break
        except Exception as exc:
            last_err = str(exc)
            if attempt < 2 and _is_transient_error(last_err):
                time.sleep(0.25)
                continue
            raise RuntimeError(f"IR capture failed ({mode.label}): {last_err}") from exc

        has_signal = any(int(f.max()) > int(f.min()) for f in frames)
        picked = frames[-burst:] if frames else []
        if picked and has_signal:
            pil_frames = [Image.fromarray(arr, mode="L") for arr in picked]
            return analyze_ir_candidates(pil_frames)
        if picked:
            last_err = f"only blank frames received ({len(frames)} frames)"
        else:
            last_err = "timed out waiting for IR frames"

        if attempt < 2:
            time.sleep(0.25)

    raise RuntimeError(f"IR capture failed ({mode.label}): {last_err}")


def capture_pair(
    rgb_device: str,
    rgb_mode: CameraMode,
    ir_device: str,
    ir_mode: CameraMode,
    simultaneous: bool = True,
    warmup_frames: Optional[int] = None,
    timeout_sec: float = 8.0,
) -> CapturePairResult:
    """Capture an RGB + IR/VIIL set, gracefully falling back to sequential on contention."""
    rgb_warmup = 4 if warmup_frames is None else warmup_frames

    if simultaneous and rgb_device != ir_device:
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                rgb_fut = pool.submit(
                    capture_rgb_frame, rgb_device, rgb_mode, rgb_warmup, timeout_sec
                )
                ir_fut = pool.submit(
                    capture_ir_frames,
                    ir_device,
                    ir_mode,
                    8,
                    60,
                    warmup_frames,
                    timeout_sec,
                )
                rgb_img = rgb_fut.result()
                ir_set = ir_fut.result()
            return CapturePairResult(
                rgb=rgb_img,
                ir_frames=ir_set,
                rgb_device=rgb_device,
                ir_device=ir_device,
                rgb_mode=rgb_mode,
                ir_mode=ir_mode,
            )
        except Exception as exc:
            if not _is_transient_error(str(exc)):
                raise
            time.sleep(0.2)

    rgb_img = capture_rgb_frame(rgb_device, rgb_mode, rgb_warmup, timeout_sec)
    ir_set = capture_ir_frames(
        ir_device, ir_mode, warmup_frames=warmup_frames, timeout_sec=timeout_sec
    )
    return CapturePairResult(
        rgb=rgb_img,
        ir_frames=ir_set,
        rgb_device=rgb_device,
        ir_device=ir_device,
        rgb_mode=rgb_mode,
        ir_mode=ir_mode,
    )
