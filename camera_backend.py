"""V4L2 camera discovery and GStreamer-based RGB/IR capture backend."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import fcntl
import glob
import os
import struct
import subprocess
import time
from typing import Optional
from PIL import Image, ImageStat


VIDIOC_QUERYCAP = 0x80685600
VIDIOC_ENUM_FMT = 0xC0405602
VIDIOC_ENUM_FRAMESIZES = 0xC02C564A

V4L2_BUF_TYPE_VIDEO_CAPTURE = 1
V4L2_CAP_VIDEO_CAPTURE = 0x00000001
V4L2_CAP_DEVICE_CAPS = 0x80000000
V4L2_FRMSIZE_TYPE_DISCRETE = 1

IR_FORMATS = {"GREY", "Y8  ", "Y10 ", "Y12 ", "Y16 "}


@dataclass
class CameraMode:
    """A supported pixel format and resolution for a V4L2 camera."""

    pixfmt: str
    width: int
    height: int

    @property
    def label(self) -> str:
        return f"{self.width}x{self.height} ({self.pixfmt.strip()})"


@dataclass
class CameraDevice:
    """Metadata and supported modes for a V4L2 capture device."""

    device: str
    name: str
    card: str
    bus_info: str
    is_ir: bool
    modes: list[CameraMode] = field(default_factory=list)

    @property
    def label(self) -> str:
        tag = "IR" if self.is_ir else "RGB"
        return f"[{tag}] {self.name} ({self.device})"


def _query_v4l2_device(device: str) -> Optional[CameraDevice]:
    """Query a /dev/video* node and return CameraDevice if it supports video capture."""
    try:
        fd = os.open(device, os.O_RDWR | os.O_NONBLOCK)
    except OSError:
        return None

    try:
        cap_buf = bytearray(104)
        fcntl.ioctl(fd, VIDIOC_QUERYCAP, cap_buf)
        card = cap_buf[16:48].split(b"\x00", 1)[0].decode(errors="replace").strip()
        bus_info = cap_buf[48:80].split(b"\x00", 1)[0].decode(errors="replace").strip()
        capabilities, device_caps = struct.unpack_from("II", cap_buf, 84)
        effective_caps = (
            device_caps if (capabilities & V4L2_CAP_DEVICE_CAPS) else capabilities
        )
        if not (effective_caps & V4L2_CAP_VIDEO_CAPTURE):
            return None

        sys_name_path = f"/sys/class/video4linux/{os.path.basename(device)}/name"
        try:
            with open(sys_name_path, "r", encoding="utf-8") as f:
                sys_name = f.read().strip()
        except OSError:
            sys_name = card

        modes: list[CameraMode] = []
        seen_modes: set[tuple[str, int, int]] = set()
        formats: list[str] = []

        for idx in range(32):
            fmt_buf = bytearray(64)
            struct.pack_into("II", fmt_buf, 0, idx, V4L2_BUF_TYPE_VIDEO_CAPTURE)
            try:
                fcntl.ioctl(fd, VIDIOC_ENUM_FMT, fmt_buf)
            except OSError:
                break
            pixfmt = fmt_buf[44:48].decode(errors="replace")
            formats.append(pixfmt)
            pixfmt_fourcc = struct.unpack_from("I", fmt_buf, 44)[0]

            for fidx in range(32):
                size_buf = bytearray(44)
                struct.pack_into("II", size_buf, 0, fidx, pixfmt_fourcc)
                try:
                    fcntl.ioctl(fd, VIDIOC_ENUM_FRAMESIZES, size_buf)
                except OSError:
                    break
                ftype = struct.unpack_from("I", size_buf, 8)[0]
                if ftype == V4L2_FRMSIZE_TYPE_DISCRETE:
                    w, h = struct.unpack_from("II", size_buf, 12)
                    key = (pixfmt, w, h)
                    if key not in seen_modes:
                        seen_modes.add(key)
                        modes.append(CameraMode(pixfmt=pixfmt, width=w, height=h))

        if not modes:
            return None

        is_ir = ("IR" in sys_name.upper()) or (
            bool(formats) and all(fmt in IR_FORMATS for fmt in formats)
        )
        # Sort modes: prefer 640x360 / 640x480 / 1280x720 first, then descending area
        modes.sort(key=lambda m: (m.width * m.height), reverse=True)
        return CameraDevice(
            device=device,
            name=sys_name or card,
            card=card,
            bus_info=bus_info,
            is_ir=is_ir,
            modes=modes,
        )
    except OSError:
        return None
    finally:
        os.close(fd)


def discover_cameras() -> list[CameraDevice]:
    """Discover all V4L2 video capture devices on the system."""
    devices: list[CameraDevice] = []
    for path in sorted(glob.glob("/dev/video*")):
        cam = _query_v4l2_device(path)
        if cam is not None:
            devices.append(cam)
    return devices


def pick_default_mode(cam: CameraDevice) -> CameraMode:
    """Pick a sensible default mode (preferring 640px-wide modes for fast capture)."""
    for m in cam.modes:
        if m.width == 640 and m.height in (360, 480):
            return m
    for m in cam.modes:
        if m.width <= 1280:
            return m
    return cam.modes[0]


def _extract_grey_candidates(
    stdout: bytes, w: int, h: int, frame_bytes: int
) -> list[Image.Image]:
    """Return the final two greyscale frames (handles alternating IR strobe)."""
    total = len(stdout) // frame_bytes
    start = max(0, total - 2)
    frames: list[Image.Image] = []
    for idx in range(start, total):
        chunk = stdout[idx * frame_bytes : (idx + 1) * frame_bytes]
        frames.append(Image.frombytes("L", (w, h), chunk))
    non_blank = [img for img in frames if img.getextrema()[1] > img.getextrema()[0]]
    return non_blank if non_blank else frames


def _pick_best_grey_frame(
    stdout: bytes, w: int, h: int, frame_bytes: int
) -> Image.Image:
    """Pick the brighter of the final two frames (handles IR strobe after AE settles)."""
    candidates = _extract_grey_candidates(stdout, w, h, frame_bytes)
    return max(candidates, key=lambda img: ImageStat.Stat(img).mean[0])


def build_gst_command(
    device: str,
    mode: CameraMode,
    as_grey: bool,
    num_buffers: Optional[int] = None,
) -> list[str]:
    """Build a gst-launch-1.0 command that outputs raw RGB or GRAY8 frames to stdout."""
    w, h = mode.width, mode.height
    pix = mode.pixfmt.strip()

    if pix == "MJPG":
        src_caps = f"image/jpeg,width={w},height={h}"
        decoder = ["jpegdec", "!", "videoconvert"]
    elif pix == "GREY":
        src_caps = f"video/x-raw,format=GRAY8,width={w},height={h}"
        decoder = ["videoconvert"]
    else:
        src_caps = f"video/x-raw,width={w},height={h}"
        decoder = ["videoconvert"]

    out_format = "GRAY8" if as_grey else "RGB"
    cmd = ["gst-launch-1.0", "-q", "v4l2src", f"device={device}"]
    if num_buffers is not None:
        cmd.append(f"num-buffers={num_buffers}")
    cmd.extend(
        [
            "!",
            src_caps,
            "!",
            *decoder,
            "!",
            f"video/x-raw,format={out_format},width={w},height={h}",
            "!",
            "fdsink",
            "fd=1",
        ]
    )
    return cmd


def _run_gst_capture(
    device: str,
    mode: CameraMode,
    as_grey: bool,
    warmup_frames: Optional[int] = None,
    timeout_sec: float = 8.0,
) -> bytes:
    """Run gst-launch-1.0 to capture raw frame bytes with retry on transient UVC errors."""
    if warmup_frames is None:
        warmup_frames = 16 if as_grey else 4
    post_frames = 2 if as_grey else 1
    total_frames = max(1, warmup_frames + post_frames)
    w, h = mode.width, mode.height
    channels = 1 if as_grey else 3
    frame_bytes = w * h * channels
    cmd = build_gst_command(device, mode, as_grey, num_buffers=total_frames)

    last_err = ""
    proc = None
    for attempt in range(3):
        proc = subprocess.run(
            cmd,
            capture_output=True,
            check=False,
            timeout=timeout_sec,
        )
        if proc.returncode == 0:
            break
        last_err = proc.stderr.decode(errors="replace").strip()
        transient = any(
            token in last_err
            for token in ("not-negotiated", "busy", "Could not open", "resource")
        )
        if attempt < 2 and transient:
            time.sleep(0.25)
            continue
        raise RuntimeError(f"Capture failed on {device} ({mode.label}): {last_err}")

    assert proc is not None
    expected = total_frames * frame_bytes
    if len(proc.stdout) < frame_bytes:
        raise RuntimeError(
            f"Incomplete frame from {device}: got {len(proc.stdout)} bytes "
            f"(expected at least {frame_bytes}, total {expected})"
        )
    return proc.stdout


def _capture_ir_until_settled(
    device: str,
    mode: CameraMode,
    settle_frames: int = 8,
    max_frames: int = 60,
    timeout_sec: float = 8.0,
) -> list[Image.Image]:
    """Stream IR frames via Popen until non-blank frames appear and AE/strobe settles."""
    w, h = mode.width, mode.height
    frame_bytes = w * h
    cmd = build_gst_command(device, mode, as_grey=True, num_buffers=None)

    last_err = ""
    for attempt in range(3):
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        stdout = proc.stdout
        assert stdout is not None

        frames: list[Image.Image] = []
        first_non_blank_idx: Optional[int] = None
        deadline = time.monotonic() + timeout_sec

        try:
            while len(frames) < max_frames and time.monotonic() < deadline:
                chunk = stdout.read(frame_bytes)
                if len(chunk) < frame_bytes:
                    break
                img = Image.frombytes("L", (w, h), chunk)
                lo, hi = img.getextrema()
                frames.append(img)
                if hi > lo and first_non_blank_idx is None:
                    first_non_blank_idx = len(frames) - 1
                if (
                    first_non_blank_idx is not None
                    and len(frames) - first_non_blank_idx >= settle_frames + 2
                ):
                    break
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2)

        non_blank = [im for im in frames if im.getextrema()[1] > im.getextrema()[0]]
        if len(non_blank) >= 2:
            return non_blank[-2:]
        if len(non_blank) == 1:
            return non_blank

        err_out = proc.stderr.read().decode(errors="replace").strip() if proc.stderr else ""
        last_err = err_out or f"only blank frames received ({len(frames)} frames)"
        if attempt < 2:
            time.sleep(0.25)
            continue

    raise RuntimeError(f"IR capture failed on {device} ({mode.label}): {last_err}")


def capture_frame(
    device: str,
    mode: CameraMode,
    as_grey: bool,
    warmup_frames: Optional[int] = None,
    timeout_sec: float = 8.0,
) -> Image.Image:
    """Capture a single frame from a V4L2 device using GStreamer."""
    if as_grey and warmup_frames is None:
        candidates = _capture_ir_until_settled(device, mode, timeout_sec=timeout_sec)
        return max(candidates, key=lambda img: ImageStat.Stat(img).mean[0])

    w, h = mode.width, mode.height
    channels = 1 if as_grey else 3
    frame_bytes = w * h * channels
    stdout = _run_gst_capture(device, mode, as_grey, warmup_frames, timeout_sec)

    if as_grey:
        return _pick_best_grey_frame(stdout, w, h, frame_bytes)

    last_frame = stdout[-frame_bytes:]
    return Image.frombytes("RGB", (w, h), last_frame)


def capture_ir_candidates(
    device: str,
    mode: CameraMode,
    warmup_frames: Optional[int] = None,
    timeout_sec: float = 8.0,
) -> list[Image.Image]:
    """Capture the final two IR frames (typically flash-on and flash-off)."""
    if warmup_frames is None:
        return _capture_ir_until_settled(device, mode, timeout_sec=timeout_sec)

    w, h = mode.width, mode.height
    frame_bytes = w * h
    stdout = _run_gst_capture(device, mode, True, warmup_frames, timeout_sec)
    return _extract_grey_candidates(stdout, w, h, frame_bytes)


def capture_pair_with_ir_candidates(
    rgb_device: str,
    rgb_mode: CameraMode,
    ir_device: str,
    ir_mode: CameraMode,
    simultaneous: bool = True,
    warmup_frames: Optional[int] = None,
) -> tuple[Image.Image, list[Image.Image]]:
    """Capture an RGB image and the final two IR candidate frames."""
    if simultaneous and rgb_device != ir_device:
        with ThreadPoolExecutor(max_workers=2) as pool:
            rgb_fut = pool.submit(
                capture_frame, rgb_device, rgb_mode, False, warmup_frames
            )
            ir_fut = pool.submit(
                capture_ir_candidates, ir_device, ir_mode, warmup_frames
            )
            return rgb_fut.result(), ir_fut.result()

    rgb_img = capture_frame(rgb_device, rgb_mode, False, warmup_frames)
    ir_candidates = capture_ir_candidates(ir_device, ir_mode, warmup_frames)
    return rgb_img, ir_candidates


def capture_pair(
    rgb_device: str,
    rgb_mode: CameraMode,
    ir_device: str,
    ir_mode: CameraMode,
    simultaneous: bool = True,
    warmup_frames: Optional[int] = None,
) -> tuple[Image.Image, Image.Image]:
    """Capture an RGB image and an IR image simultaneously or in rapid succession."""
    if simultaneous and rgb_device != ir_device:
        with ThreadPoolExecutor(max_workers=2) as pool:
            rgb_fut = pool.submit(
                capture_frame, rgb_device, rgb_mode, False, warmup_frames
            )
            ir_fut = pool.submit(
                capture_frame, ir_device, ir_mode, True, warmup_frames
            )
            return rgb_fut.result(), ir_fut.result()

    rgb_img = capture_frame(rgb_device, rgb_mode, False, warmup_frames)
    ir_img = capture_frame(ir_device, ir_mode, True, warmup_frames)
    return rgb_img, ir_img
