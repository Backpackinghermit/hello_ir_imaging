"""GStreamer capture and live-streaming backend (native Gst.appsink with CLI fallback)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
import select
import subprocess
import threading
import time
from typing import Optional

import numpy as np
from PIL import Image

from hello_ir.camera.models import CameraMode, CapturePairResult, IrFrameSet
from hello_ir.camera.strobe import analyze_ir_candidates

_GST_AVAILABLE = False
_GST_INITIALIZED = False
try:
    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import Gst

    _GST_AVAILABLE = True
except Exception:  # pragma: no cover - optional runtime dependency
    Gst = None  # type: ignore[assignment]


def _ensure_gst_init() -> None:
    global _GST_INITIALIZED
    if _GST_AVAILABLE and not _GST_INITIALIZED:
        Gst.init(None)
        _GST_INITIALIZED = True


FOURCC_TO_GST_FORMAT = {
    "GREY": "GRAY8",
    "Y8": "GRAY8",
    "Y16": "GRAY16_LE",
    "YUYV": "YUY2",
    "UYVY": "UYVY",
    "NV12": "NV12",
    "YU12": "I420",
    "RGB3": "RGB",
    "BGR3": "BGR",
}


def gst_native_available() -> bool:
    """Return True if native PyGObject GStreamer bindings are available."""
    return _GST_AVAILABLE


def _source_caps_and_decoder(mode: CameraMode) -> tuple[str, list[str]]:
    w, h = mode.width, mode.height
    pix = mode.pixfmt_clean

    if pix == "MJPG":
        return f"image/jpeg,width={w},height={h}", ["jpegdec", "videoconvert"]
    if pix in FOURCC_TO_GST_FORMAT:
        gst_fmt = FOURCC_TO_GST_FORMAT[pix]
        return f"video/x-raw,format={gst_fmt},width={w},height={h}", ["videoconvert"]
    return f"video/x-raw,width={w},height={h}", ["videoconvert"]


def build_gst_pipeline_str(
    device: str,
    mode: CameraMode,
    as_grey: bool,
    num_buffers: Optional[int] = None,
    sink: str = "appsink name=sink emit-signals=false sync=false drop=true max-buffers=2",
) -> str:
    """Build a GStreamer pipeline description string for a V4L2 device."""
    src_caps, decoder = _source_caps_and_decoder(mode)
    out_format = "GRAY8" if as_grey else "RGB"
    src = f"v4l2src device={device}"
    if num_buffers is not None:
        src += f" num-buffers={num_buffers}"
    parts = [
        src,
        src_caps,
        *decoder,
        f"video/x-raw,format={out_format},width={mode.width},height={mode.height}",
        sink,
    ]
    return " ! ".join(parts)


def build_gst_command(
    device: str,
    mode: CameraMode,
    as_grey: bool,
    num_buffers: Optional[int] = None,
) -> list[str]:
    """Build a gst-launch-1.0 CLI command outputting raw RGB or GRAY8 frames to stdout."""
    src_caps, decoder = _source_caps_and_decoder(mode)
    out_format = "GRAY8" if as_grey else "RGB"

    cmd = ["gst-launch-1.0", "-q", "v4l2src", f"device={device}"]
    if num_buffers is not None:
        cmd.append(f"num-buffers={num_buffers}")
    cmd.extend(["!", src_caps])
    for elem in decoder:
        cmd.extend(["!", elem])
    cmd.extend(
        [
            "!",
            f"video/x-raw,format={out_format},width={mode.width},height={mode.height}",
            "!",
            "fdsink",
            "fd=1",
        ]
    )
    return cmd


class VideoStream:
    """Thread-safe V4L2 frame reader using native Gst.appsink or gst-launch-1.0 fallback."""

    def __init__(
        self,
        device: str,
        mode: CameraMode,
        as_grey: bool = False,
        prefer_native: bool = True,
        drop_old: bool = True,
    ) -> None:
        self.device = device
        self.mode = mode
        self.as_grey = as_grey
        self._use_native = prefer_native and _GST_AVAILABLE
        self._drop_old = drop_old
        self._lock = threading.Lock()
        self._closed = False

        # Native Gst state
        self._pipeline = None
        self._appsink = None
        self._bus = None

        # Subprocess fallback state
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._buf = bytearray()

    @property
    def frame_bytes(self) -> int:
        channels = 1 if self.as_grey else 3
        return self.mode.width * self.mode.height * channels

    def start(self) -> None:
        with self._lock:
            if self._closed:
                return
            if self._use_native:
                self._start_native()
            else:
                self._start_subprocess()

    def _start_native(self) -> None:
        _ensure_gst_init()
        drop_str = "true" if self._drop_old else "false"
        max_buf = 2 if self._drop_old else 8
        sink = (
            f"appsink name=sink emit-signals=false sync=false "
            f"drop={drop_str} max-buffers={max_buf}"
        )
        desc = build_gst_pipeline_str(
            self.device, self.mode, as_grey=self.as_grey, num_buffers=None, sink=sink
        )
        pipeline = Gst.parse_launch(desc)
        appsink = pipeline.get_by_name("sink")
        bus = pipeline.get_bus()
        ret = pipeline.set_state(Gst.State.PLAYING)
        if ret == Gst.StateChangeReturn.FAILURE:
            pipeline.set_state(Gst.State.NULL)
            raise RuntimeError(f"Failed to start GStreamer pipeline on {self.device}")
        self._pipeline = pipeline
        self._appsink = appsink
        self._bus = bus

    def _start_subprocess(self) -> None:
        cmd = build_gst_command(self.device, self.mode, as_grey=self.as_grey, num_buffers=None)
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    def read_frame(self, timeout_sec: float = 2.0) -> Optional[np.ndarray]:
        """Read the next frame as a uint8 NumPy array (H, W) or (H, W, 3).

        Returns None on timeout or clean EOF. Raises RuntimeError on pipeline error.
        """
        if self._closed:
            return None
        if self._use_native:
            return self._read_native(timeout_sec)
        return self._read_subprocess(timeout_sec)

    def _read_native(self, timeout_sec: float) -> Optional[np.ndarray]:
        appsink = self._appsink
        bus = self._bus
        if appsink is None:
            return None

        timeout_ns = max(1, int(timeout_sec * 1_000_000_000))
        sample = appsink.emit("try-pull-sample", timeout_ns)
        if sample is None:
            if bus is not None:
                msg = bus.pop_filtered(Gst.MessageType.ERROR | Gst.MessageType.EOS)
                if msg is not None and msg.type == Gst.MessageType.ERROR:
                    err, debug = msg.parse_error()
                    raise RuntimeError(f"GStreamer error on {self.device}: {err} ({debug})")
            return None

        buf = sample.get_buffer()
        ok, map_info = buf.map(Gst.MapFlags.READ)
        if not ok:
            return None
        try:
            w, h = self.mode.width, self.mode.height
            expected = self.frame_bytes
            raw = bytes(map_info.data)
            if len(raw) < expected:
                return None
            if self.as_grey:
                return np.frombuffer(raw[:expected], dtype=np.uint8).reshape((h, w)).copy()
            return np.frombuffer(raw[:expected], dtype=np.uint8).reshape((h, w, 3)).copy()
        finally:
            buf.unmap(map_info)

    def _read_subprocess(self, timeout_sec: float) -> Optional[np.ndarray]:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return None
        fd = proc.stdout.fileno()
        needed = self.frame_bytes
        deadline = time.monotonic() + timeout_sec

        while len(self._buf) < needed and not self._closed:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            ready, _, _ = select.select([fd], [], [], min(0.1, remaining))
            if not ready:
                if proc.poll() is not None:
                    break
                continue
            chunk = os.read(fd, needed - len(self._buf))
            if not chunk:
                break
            self._buf.extend(chunk)

        if len(self._buf) < needed:
            if proc.poll() is not None and proc.returncode != 0 and not self._closed:
                err = proc.stderr.read().decode(errors="replace").strip() if proc.stderr else ""
                raise RuntimeError(
                    f"Capture failed on {self.device} ({self.mode.label}): {err or f'exit {proc.returncode}'}"
                )
            return None

        raw = bytes(self._buf[:needed])
        del self._buf[:needed]
        w, h = self.mode.width, self.mode.height
        if self.as_grey:
            return np.frombuffer(raw, dtype=np.uint8).reshape((h, w)).copy()
        return np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 3)).copy()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            pipeline = self._pipeline
            self._pipeline = None
            self._appsink = None
            self._bus = None
            proc = self._proc
            self._proc = None

        if pipeline is not None:
            pipeline.set_state(Gst.State.NULL)
            pipeline.get_state(Gst.SECOND)
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=1.5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=1.5)
            for pipe in (proc.stdout, proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except OSError:
                        pass

    def __enter__(self) -> VideoStream:
        self.start()
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


def _is_transient_error(msg: str) -> bool:
    lower = msg.lower()
    return any(
        token in lower
        for token in (
            "not-negotiated",
            "busy",
            "could not open",
            "resource",
            "no space left",
            "enospc",
            "timeout",
            "blank frames",
        )
    )


def capture_rgb_frame(
    device: str,
    mode: CameraMode,
    warmup_frames: int = 4,
    timeout_sec: float = 8.0,
) -> Image.Image:
    """Capture a settled RGB frame from a V4L2 camera."""
    target_frames = max(1, warmup_frames + 1)
    last_err = ""

    for attempt in range(3):
        last_arr: Optional[np.ndarray] = None
        deadline = time.monotonic() + timeout_sec
        try:
            with VideoStream(device, mode, as_grey=False, drop_old=False) as stream:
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
            raise RuntimeError(f"RGB capture failed on {device} ({mode.label}): {last_err}") from exc

        if last_arr is not None:
            return Image.fromarray(last_arr, mode="RGB")
        last_err = "timed out waiting for RGB frames"
        if attempt < 2:
            time.sleep(0.25)

    raise RuntimeError(f"RGB capture failed on {device} ({mode.label}): {last_err}")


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
            with VideoStream(device, mode, as_grey=True, drop_old=False) as stream:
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
            raise RuntimeError(f"IR capture failed on {device} ({mode.label}): {last_err}") from exc

        # Keep the final consecutive burst intact (do NOT drop very dark emitter-OFF VIIL frames)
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

    raise RuntimeError(f"IR capture failed on {device} ({mode.label}): {last_err}")


def capture_pair(
    rgb_device: str,
    rgb_mode: CameraMode,
    ir_device: str,
    ir_mode: CameraMode,
    simultaneous: bool = True,
    warmup_frames: Optional[int] = None,
    timeout_sec: float = 8.0,
) -> CapturePairResult:
    """Capture an RGB + IR pair, gracefully falling back to sequential on USB bandwidth contention."""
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
            # USB bandwidth contention on composite webcam — retry sequentially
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
