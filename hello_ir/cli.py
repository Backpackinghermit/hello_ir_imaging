"""Command-line interface for discovering Windows Hello cameras and capturing IR or RGB+IR pairs."""

from __future__ import annotations

import argparse
from datetime import datetime
import os
import sys

from hello_ir.camera import (
    capture_ir_frames,
    capture_pair,
    discover_cameras,
    pick_default_mode,
    pick_default_pair,
)


def _find_camera_by_device(device: str):
    for cam in discover_cameras():
        if cam.device == device:
            return cam
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Discover Windows Hello webcams and capture IR or dual RGB+IR images."
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List discovered V4L2 RGB and IR cameras with supported modes and exit.",
    )
    parser.add_argument(
        "-d",
        "--device",
        default=None,
        help="IR V4L2 device path (default: auto-detect IR camera)",
    )
    parser.add_argument(
        "--rgb-device",
        default=None,
        help="RGB V4L2 device path when using --pair (default: auto-paired RGB camera)",
    )
    parser.add_argument(
        "--pair",
        action="store_true",
        help="Capture both RGB and IR images simultaneously.",
    )
    parser.add_argument(
        "--all-strobe",
        action="store_true",
        help="Also save Flash OFF (ambient) and Active IR (ON - OFF) frames when strobe pair is detected.",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output image path (IR-only) or output prefix/directory (with --pair).",
    )
    parser.add_argument(
        "-w",
        "--warmup",
        type=int,
        default=None,
        help="Optional fixed warmup frame count (default: auto-settle on non-blank frames).",
    )
    args = parser.parse_args(argv)

    cameras = discover_cameras()
    if args.list:
        if not cameras:
            print("No V4L2 capture devices found.")
            return 0
        for cam in cameras:
            print(f"{cam.label}  bus={cam.bus_info}")
            for mode in cam.modes:
                print(f"    - {mode.label}")
        return 0

    default_rgb, default_ir = pick_default_pair(cameras)
    ir_cam = _find_camera_by_device(args.device) if args.device else default_ir
    if ir_cam is None:
        print("Error: No IR V4L2 camera found.", file=sys.stderr)
        return 1
    ir_mode = pick_default_mode(ir_cam)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    try:
        if args.pair:
            rgb_cam = (
                _find_camera_by_device(args.rgb_device) if args.rgb_device else default_rgb
            )
            if rgb_cam is None:
                print("Error: No RGB V4L2 camera found.", file=sys.stderr)
                return 1
            rgb_mode = pick_default_mode(rgb_cam)
            result = capture_pair(
                rgb_cam.device,
                rgb_mode,
                ir_cam.device,
                ir_mode,
                simultaneous=True,
                warmup_frames=args.warmup,
            )
            prefix = args.output or f"capture_{stamp}"
            if os.path.isdir(prefix):
                prefix = os.path.join(prefix, f"capture_{stamp}")
            rgb_path = f"{prefix}_rgb.png"
            ir_path = f"{prefix}_ir.png"
            result.rgb.save(rgb_path)
            result.ir_frames.flash_on.save(ir_path)
            print(f"Saved RGB -> {os.path.abspath(rgb_path)}")
            print(f"Saved IR  -> {os.path.abspath(ir_path)}")
            if args.all_strobe and result.ir_frames.has_strobe_pair:
                if result.ir_frames.flash_off is not None:
                    off_path = f"{prefix}_ir_off.png"
                    result.ir_frames.flash_off.save(off_path)
                    print(f"Saved IR (Flash OFF) -> {os.path.abspath(off_path)}")
                if result.ir_frames.ambient_subtracted is not None:
                    act_path = f"{prefix}_ir_active.png"
                    result.ir_frames.ambient_subtracted.save(act_path)
                    print(f"Saved IR (Active ON-OFF) -> {os.path.abspath(act_path)}")
            return 0

        ir_set = capture_ir_frames(ir_cam.device, ir_mode, warmup_frames=args.warmup)
        output = args.output or f"ir_{stamp}.png"
        ir_set.flash_on.save(output)
        print(f"Saved IR ({ir_mode.label}) from {ir_cam.device} -> {os.path.abspath(output)}")
        if args.all_strobe and ir_set.has_strobe_pair:
            stem, ext = os.path.splitext(output)
            ext = ext or ".png"
            if ir_set.flash_off is not None:
                off_path = f"{stem}_off{ext}"
                ir_set.flash_off.save(off_path)
                print(f"Saved IR (Flash OFF) -> {os.path.abspath(off_path)}")
            if ir_set.ambient_subtracted is not None:
                act_path = f"{stem}_active{ext}"
                ir_set.ambient_subtracted.save(act_path)
                print(f"Saved IR (Active ON-OFF) -> {os.path.abspath(act_path)}")
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
