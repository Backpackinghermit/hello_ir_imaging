#!/usr/bin/env python3
"""Capture an image from the integrated Windows Hello IR camera on Linux."""

import argparse
from datetime import datetime
import glob
import os
import subprocess
import sys
from PIL import Image, ImageStat


WIDTH = 640
HEIGHT = 360
FRAME_BYTES = WIDTH * HEIGHT


def find_ir_device() -> str:
    """Find the V4L2 capture device node for the integrated IR camera."""
    for sys_path in sorted(glob.glob("/sys/class/video4linux/video*")):
        name_file = os.path.join(sys_path, "name")
        index_file = os.path.join(sys_path, "index")
        try:
            with open(name_file, "r", encoding="utf-8") as f:
                name = f.read().strip()
            with open(index_file, "r", encoding="utf-8") as f:
                index = f.read().strip()
        except OSError:
            continue

        if "IR" in name.upper() and index == "0":
            return f"/dev/{os.path.basename(sys_path)}"

    return "/dev/video2"


def capture_ir_frame(device: str, warmup_frames: int = 16) -> Image.Image:
    """Capture a single 8-bit greyscale frame via GStreamer after warmup."""
    total_frames = max(1, warmup_frames + 2)
    cmd = [
        "gst-launch-1.0",
        "-q",
        "v4l2src",
        f"device={device}",
        f"num-buffers={total_frames}",
        "!",
        f"video/x-raw,format=GRAY8,width={WIDTH},height={HEIGHT}",
        "!",
        "fdsink",
        "fd=1",
    ]

    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        err = proc.stderr.decode(errors="replace").strip()
        raise RuntimeError(f"gst-launch-1.0 failed (exit {proc.returncode}): {err}")

    expected_bytes = total_frames * FRAME_BYTES
    if len(proc.stdout) < expected_bytes:
        raise RuntimeError(
            f"Expected {expected_bytes} bytes from {device}, got {len(proc.stdout)}"
        )

    total = len(proc.stdout) // FRAME_BYTES
    start = max(0, total - 2)
    candidates: list[tuple[bool, float, Image.Image]] = []
    for idx in range(start, total):
        chunk = proc.stdout[idx * FRAME_BYTES : (idx + 1) * FRAME_BYTES]
        img = Image.frombytes("L", (WIDTH, HEIGHT), chunk)
        lo, hi = img.getextrema()
        mean = ImageStat.Stat(img).mean[0]
        candidates.append((hi > lo, mean, img))

    non_blank = [c for c in candidates if c[0]]
    if non_blank:
        return max(non_blank, key=lambda c: c[1])[2]
    return candidates[-1][2]


def main() -> int:
    parser = argparse.ArgumentParser(description="Take a photo using the IR camera.")
    parser.add_argument(
        "-d",
        "--device",
        default=None,
        help="V4L2 device path (default: auto-detect IR camera)",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output image path (default: ir_YYYYMMDD_HHMMSS.png)",
    )
    parser.add_argument(
        "-w",
        "--warmup",
        type=int,
        default=16,
        help="Number of warmup frames to discard before saving (default: 16)",
    )
    args = parser.parse_args()

    device = args.device or find_ir_device()
    output = args.output or f"ir_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"

    try:
        img = capture_ir_frame(device, warmup_frames=args.warmup)
        img.save(output)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Saved IR image from {device} to {os.path.abspath(output)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
