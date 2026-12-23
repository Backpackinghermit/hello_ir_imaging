"""Tests for V4L2 camera pairing, mode selection, strobe subtraction, and GStreamer command building."""

from __future__ import annotations

import unittest

import numpy as np
from PIL import Image

from hello_ir.camera.gst_backend import build_gst_command, build_gst_pipeline_str
from hello_ir.camera.models import CameraDevice, CameraMode
from hello_ir.camera.strobe import analyze_ir_candidates
from hello_ir.camera.v4l2 import _device_sort_key, pick_default_mode, pick_default_pair


class TestCameraBackend(unittest.TestCase):
    def test_numeric_video_device_sorting(self) -> None:
        paths = ["/dev/video10", "/dev/video2", "/dev/video0", "/dev/video1"]
        self.assertEqual(
            sorted(paths, key=_device_sort_key),
            ["/dev/video0", "/dev/video1", "/dev/video2", "/dev/video10"],
        )

    def test_pair_selection_prefers_shared_usb_bus(self) -> None:
        cams = [
            CameraDevice("/dev/video0", "External USB", "Ext", "usb-1", False, [CameraMode("MJPG", 1280, 720)]),
            CameraDevice("/dev/video2", "Laptop RGB", "Lap", "usb-2", False, [CameraMode("MJPG", 1280, 720)]),
            CameraDevice("/dev/video4", "Laptop IR", "Lap", "usb-2", True, [CameraMode("GREY", 640, 360)]),
        ]
        rgb, ir = pick_default_pair(cams)
        self.assertEqual(rgb.device, "/dev/video2")
        self.assertEqual(ir.device, "/dev/video4")

    def test_default_mode_prefers_mjpg_720p_for_rgb_and_grey_for_ir(self) -> None:
        rgb_cam = CameraDevice(
            "/dev/video0",
            "RGB",
            "RGB",
            "usb-1",
            False,
            [
                CameraMode("MJPG", 1920, 1080),
                CameraMode("YUYV", 1280, 720),
                CameraMode("MJPG", 1280, 720),
                CameraMode("YUYV", 640, 360),
            ],
        )
        self.assertEqual(pick_default_mode(rgb_cam), CameraMode("MJPG", 1280, 720))

        ir_cam = CameraDevice(
            "/dev/video2",
            "IR",
            "IR",
            "usb-1",
            True,
            [CameraMode("GREY", 640, 360)],
        )
        self.assertEqual(pick_default_mode(ir_cam), CameraMode("GREY", 640, 360))

    def test_strobe_analysis_and_ambient_subtraction(self) -> None:
        dark = Image.fromarray(np.full((32, 32), 40, dtype=np.uint8), mode="L")
        bright = Image.fromarray(np.full((32, 32), 165, dtype=np.uint8), mode="L")
        frame_set = analyze_ir_candidates([dark, bright, dark, bright])

        self.assertTrue(frame_set.has_strobe_pair)
        self.assertIsNotNone(frame_set.flash_off)
        self.assertIsNotNone(frame_set.viil)
        self.assertIsNotNone(frame_set.ambient_subtracted)
        assert frame_set.ambient_subtracted is not None
        assert frame_set.viil is not None
        self.assertEqual(int(np.asarray(frame_set.ir_reflection)[0, 0]), 165)
        self.assertEqual(int(np.asarray(frame_set.viil)[0, 0]), 40)
        self.assertEqual(int(np.asarray(frame_set.ambient_subtracted)[0, 0]), 125)
        self.assertAlmostEqual(frame_set.strobe_delta, 125.0)
        self.assertEqual(len(frame_set.options()), 3)

    def test_gst_command_and_pipeline_for_fourccs(self) -> None:
        mjpg_cmd = build_gst_command("/dev/video0", CameraMode("MJPG", 1280, 720), as_grey=False, num_buffers=5)
        self.assertIn("jpegdec", mjpg_cmd)
        self.assertIn("num-buffers=5", mjpg_cmd)

        y16_pipe = build_gst_pipeline_str("/dev/video2", CameraMode("Y16 ", 640, 360), as_grey=True)
        self.assertIn("format=GRAY16_LE", y16_pipe)
        self.assertIn("format=GRAY8", y16_pipe)


if __name__ == "__main__":
    unittest.main()
