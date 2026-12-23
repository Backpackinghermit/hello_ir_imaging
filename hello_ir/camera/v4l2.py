"""V4L2 video capture device discovery and RGB/IR camera pairing on Linux."""

from __future__ import annotations

import glob
import os
import re
import struct
import sys
from typing import Optional

try:
    import fcntl
except ImportError:  # Windows has no fcntl/V4L2
    fcntl = None  # type: ignore[assignment]

from hello_ir.camera.models import CameraDevice, CameraMode

VIDIOC_QUERYCAP = 0x80685600
VIDIOC_ENUM_FMT = 0xC0405602
VIDIOC_ENUM_FRAMESIZES = 0xC02C564A

V4L2_BUF_TYPE_VIDEO_CAPTURE = 1
V4L2_CAP_VIDEO_CAPTURE = 0x00000001
V4L2_CAP_DEVICE_CAPS = 0x80000000
V4L2_FRMSIZE_TYPE_DISCRETE = 1
V4L2_FRMSIZE_TYPE_CONTINUOUS = 2
V4L2_FRMSIZE_TYPE_STEPWISE = 3

IR_FORMATS = {"GREY", "Y8", "Y10", "Y12", "Y16"}

_VIDEO_NUM_RE = re.compile(r"(\d+)$")


def _device_sort_key(path: str) -> tuple[int, str]:
    match = _VIDEO_NUM_RE.search(path)
    return (int(match.group(1)) if match else 10**9, path)


def _mode_sort_key(mode: CameraMode, is_ir: bool) -> tuple[int, int, int]:
    """Sort modes by resolution descending, preferring MJPG for RGB (lower USB bandwidth)."""
    if is_ir:
        fmt_prio = 2 if mode.pixfmt_clean in {"GREY", "Y8"} else (1 if mode.pixfmt_clean == "Y16" else 0)
    else:
        fmt_prio = 2 if mode.pixfmt_clean == "MJPG" else (1 if mode.pixfmt_clean == "YUYV" else 0)
    return (mode.area, fmt_prio, mode.width)


def _query_v4l2_device(device: str) -> Optional[CameraDevice]:
    """Query a /dev/video* node and return CameraDevice if it supports video capture."""
    if fcntl is None or not sys.platform.startswith("linux"):
        return None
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
        effective_caps = device_caps if (capabilities & V4L2_CAP_DEVICE_CAPS) else capabilities
        if not (effective_caps & V4L2_CAP_VIDEO_CAPTURE):
            return None

        sys_name_path = f"/sys/class/video4linux/{os.path.basename(device)}/name"
        try:
            with open(sys_name_path, encoding="utf-8") as f:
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
            formats.append(pixfmt.strip().upper())
            pixfmt_fourcc = struct.unpack_from("I", fmt_buf, 44)[0]

            for fidx in range(64):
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
                elif ftype in (V4L2_FRMSIZE_TYPE_STEPWISE, V4L2_FRMSIZE_TYPE_CONTINUOUS):
                    min_w, max_w, _step_w, min_h, max_h, _step_h = struct.unpack_from(
                        "IIIIII", size_buf, 12
                    )
                    for w, h in ((max_w, max_h), (min_w, min_h)):
                        key = (pixfmt, w, h)
                        if w > 0 and h > 0 and key not in seen_modes:
                            seen_modes.add(key)
                            modes.append(CameraMode(pixfmt=pixfmt, width=w, height=h))
                    break

        if not modes:
            return None

        is_ir = ("IR" in sys_name.upper()) or (
            bool(formats) and all(fmt in IR_FORMATS for fmt in formats)
        )
        modes.sort(key=lambda m: _mode_sort_key(m, is_ir), reverse=True)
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
    """Discover all V4L2 video capture devices sorted numerically by /dev/videoN."""
    if fcntl is None or not sys.platform.startswith("linux"):
        return []
    devices: list[CameraDevice] = []
    for path in sorted(glob.glob("/dev/video*"), key=_device_sort_key):
        cam = _query_v4l2_device(path)
        if cam is not None:
            devices.append(cam)
    return devices


def pick_default_mode(cam: CameraDevice) -> CameraMode:
    """Pick a balanced default mode (MJPG 720p/480p/360p for RGB, native max for IR)."""
    if cam.is_ir:
        for m in cam.modes:
            if m.pixfmt_clean in {"GREY", "Y8"} and m.width <= 1280:
                return m
        return cam.modes[0]

    # Prefer compressed MJPG at 1280x720 or 640x360/480 to avoid USB2 bus saturation
    preferred = [
        lambda m: m.pixfmt_clean == "MJPG" and m.width == 1280 and m.height == 720,
        lambda m: m.pixfmt_clean == "MJPG" and m.width == 640 and m.height in (360, 480),
        lambda m: m.width == 640 and m.height in (360, 480),
        lambda m: m.width <= 1280,
    ]
    for predicate in preferred:
        for m in cam.modes:
            if predicate(m):
                return m
    return cam.modes[0]


def pick_default_pair(
    cameras: list[CameraDevice],
) -> tuple[Optional[CameraDevice], Optional[CameraDevice]]:
    """Select the best matching (RGB, IR) camera pair, preferring shared USB bus_info."""
    if not cameras:
        return None, None

    rgb_cams = [c for c in cameras if not c.is_ir]
    ir_cams = [c for c in cameras if c.is_ir]

    # Match sensors residing on the same physical USB composite webcam first
    for rgb in rgb_cams:
        if not rgb.bus_info:
            continue
        for ir in ir_cams:
            if ir.bus_info == rgb.bus_info:
                return rgb, ir

    return (rgb_cams[0] if rgb_cams else cameras[0]), (ir_cams[0] if ir_cams else cameras[0])
