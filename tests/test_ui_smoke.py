"""Offscreen PyQt6 smoke and multi-swap export tests."""

from __future__ import annotations

import os
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PIL import Image
from PyQt6.QtWidgets import QApplication

from hello_ir.camera.models import CameraDevice, CameraMode, CapturePairResult
from hello_ir.camera.strobe import analyze_ir_candidates
from hello_ir.imaging.overlay import OVERLAY_MODES
from hello_ir.imaging.spectral import CHANNEL_PRESETS, VIIL_CHANNEL_PRESETS
from hello_ir.ui.dialogs import IrFramePickerDialog, OpenImagesDialog
from hello_ir.ui.main_window import DualCameraWindow


class TestUISmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_full_window_workflow_and_multi_swap_export(self) -> None:
        win = DualCameraWindow(auto_discover=False)
        win.show()

        self.assertNotIn("Pure IR", OVERLAY_MODES)
        self.assertNotIn("Pure RGB", OVERLAY_MODES)

        with tempfile.TemporaryDirectory() as tmp:
            rgb_path = os.path.join(tmp, "sample_rgb.png")
            ir_path = os.path.join(tmp, "sample_ir.png")

            rgb_arr = np.zeros((180, 320, 3), dtype=np.uint8)
            rgb_arr[:, :, 0] = 120
            rgb_arr[:, :, 1] = 80
            rgb_arr[:, :, 2] = 40
            ir_arr = np.full((180, 320), 210, dtype=np.uint8)

            Image.fromarray(rgb_arr, "RGB").save(rgb_path)
            Image.fromarray(ir_arr, "L").save(ir_path)

            win.load_image_pair(rgb_path, ir_path)
            self.assertIsNotNone(win.rgb_image)
            self.assertIsNotNone(win.ir_image)

            # Exercise alignment spinboxes (including rotation)
            win.dx_spin.setValue(10.0)
            win.dy_spin.setValue(-5.5)
            win.scale_spin.setValue(1.05)
            win.angle_spin.setValue(1.5)

            # Exercise overlay modes and IR tone enhancement
            win.overlay_mode_combo.setCurrentText("Reflectance Delta")
            win.overlay_mode_combo.setCurrentText("Split Comparison")
            win.ir_auto_levels_cb.setChecked(True)

            # Switch to Channel Swap tab and check two different swaps for export
            win.tabs.setCurrentIndex(2)
            self.app.processEvents()

            win.channel_patch.set_mapping(CHANNEL_PRESETS["IRFC (IR-R-G)"])
            self.assertFalse(win.channel_patch.include_export_cb.isChecked())
            win.channel_patch.include_export_cb.setChecked(True)

            win.channel_patch.set_mapping(CHANNEL_PRESETS["R-IR-B"])
            self.assertFalse(win.channel_patch.include_export_cb.isChecked())
            win.channel_patch.include_export_cb.setChecked(True)

            # Switching back to IRFC should show checkbox still checked
            win.channel_patch.set_mapping(CHANNEL_PRESETS["IRFC (IR-R-G)"])
            self.assertTrue(win.channel_patch.include_export_cb.isChecked())
            self.assertEqual(win.save_all_btn.text(), "Export (4)")

            pix = win.channel_patch.grab()
            self.assertFalse(pix.isNull())

            # One-time export of RGB, IR, and both checked swaps (no JSON metadata)
            out_dir = os.path.join(tmp, "out")
            os.makedirs(out_dir, exist_ok=True)
            saved = win.save_all(folder=out_dir)
            self.assertIsNotNone(saved)
            assert saved is not None
            self.assertEqual(
                set(saved.keys()),
                {"rgb", "ir", "swap_IR-R-G", "swap_R-IR-B"},
            )
            for path in saved.values():
                self.assertTrue(os.path.isfile(path))
            self.assertFalse(any(p.endswith(".json") for p in os.listdir(out_dir)))

            win.close()

    def test_viil_mode_toggle_viewer_align_channel_swap_and_export(self) -> None:
        win = DualCameraWindow(auto_discover=False)
        win.show()

        # Default: VIIL mode is checked/enabled on startup, with checkbox to turn it off
        self.assertTrue(win.is_viil_enabled())
        self.assertFalse(win.viil_layer_row_widget.isHidden())
        self.assertFalse(win.channel_patch.source_widgets["VIIL"].isHidden())

        # Simulate strobed capture with bright IRR and dark VIIL frames
        rgb_img = Image.new("RGB", (320, 180), (90, 110, 130))
        ir_bright = Image.new("L", (320, 180), 195)
        ir_dark = Image.new("L", (320, 180), 28)
        frame_set = analyze_ir_candidates([ir_dark, ir_bright, ir_dark, ir_bright])
        result = CapturePairResult(
            rgb=rgb_img,
            ir_frames=frame_set,
            rgb_device="/dev/video0",
            ir_device="/dev/video2",
            rgb_mode=CameraMode("MJPG", 320, 180),
            ir_mode=CameraMode("GREY", 320, 180),
        )
        win._on_capture_done(result)
        self.app.processEvents()

        # Viewer should display RGB, IR Reflection, and VIIL panes
        self.assertFalse(win.live_viil_canvas.isHidden())

        # Alignment: linked by default, independent when unlinked, with separate VIIL tone
        win.dx_spin.setValue(12.0)
        self.assertAlmostEqual(win.align_params.dx, 12.0)
        self.assertAlmostEqual(win.viil_align_params.dx, 12.0)

        win.active_layer_combo.setCurrentIndex(1)  # VIIL Fluorescence
        win.ir_auto_levels_cb.setChecked(True)
        self.assertTrue(win.viil_tone.auto_levels)
        self.assertFalse(win.ir_tone.auto_levels)

        win.link_viil_align_cb.setChecked(False)
        win.dx_spin.setValue(18.0)
        self.assertAlmostEqual(win.viil_align_params.dx, 18.0)
        self.assertAlmostEqual(win.align_params.dx, 12.0)

        # Channel swap: route VIIL and queue a VIIL swap + standard swap for export
        win.tabs.setCurrentIndex(2)
        self.app.processEvents()
        win.channel_patch.set_mapping(VIIL_CHANNEL_PRESETS["VIIL-R-G"])
        win.channel_patch.include_export_cb.setChecked(True)
        win.channel_patch.set_mapping(CHANNEL_PRESETS["IRFC (IR-R-G)"])
        win.channel_patch.include_export_cb.setChecked(True)
        self.assertEqual(win.save_all_btn.text(), "Export (5)")

        with tempfile.TemporaryDirectory() as tmp:
            saved = win.save_all(folder=tmp)
            assert saved is not None
            self.assertEqual(
                set(saved.keys()),
                {"rgb", "ir", "viil", "swap_VIIL-R-G", "swap_IR-R-G"},
            )
            for path in saved.values():
                self.assertTrue(os.path.isfile(path))

            # Verify OpenImagesDialog auto-pairs _viil.png when enable_viil=True
            dlg = OpenImagesDialog(tmp, enable_viil=True)
            dlg.rgb_edit.setText(saved["rgb"])
            dlg._auto_fill_sibling(
                saved["rgb"], dlg.viil_edit, (("_rgb.", "_viil."),)
            )
            self.assertEqual(dlg.viil_path(), saved["viil"])
            dlg.close()

        # Unchecking VIIL mode hides VIIL controls and skips VIIL on export
        win.channel_patch.set_mapping(VIIL_CHANNEL_PRESETS["VIIL-R-G"])
        win.viil_mode_cb.setChecked(False)
        self.app.processEvents()
        self.assertNotIn("VIIL", win.channel_patch.mapping())
        self.assertTrue(win.viil_layer_row_widget.isHidden())
        self.assertEqual(win.save_all_btn.text(), "Export (3)")

        win.close()

    def test_ir_frame_picker_dialog_with_strobe_set(self) -> None:
        dark = Image.new("L", (64, 36), 30)
        bright = Image.new("L", (64, 36), 190)
        frame_set = analyze_ir_candidates([dark, bright])
        dlg = IrFramePickerDialog(frame_set)
        self.assertEqual(dlg.selected_key, "flash_on")
        dlg.close()

    def test_live_preview_defaults_to_all_three_views(self) -> None:
        win = DualCameraWindow(auto_discover=False)
        win.show()
        self.assertEqual(win.live_mode_combo.currentText(), "All Live")

        rgb_cam = CameraDevice(
            device="/dev/video0",
            name="Test RGB",
            card="Test RGB",
            bus_info="usb-1",
            is_ir=False,
            modes=[CameraMode("MJPG", 640, 360)],
        )
        ir_cam = CameraDevice(
            device="/dev/video2",
            name="Test IR",
            card="Test IR",
            bus_info="usb-1",
            is_ir=True,
            modes=[CameraMode("GREY", 640, 360)],
        )

        win.rgb_combo.addItem(rgb_cam.label, rgb_cam)
        win.ir_combo.addItem(ir_cam.label, ir_cam)
        win._on_rgb_camera_changed()
        win._on_ir_camera_changed()

        with patch("hello_ir.ui.main_window.LiveStreamWorker.start") as mock_start:
            win.start_live_stream()
            self.app.processEvents()

            self.assertFalse(win.live_rgb_canvas.isHidden())
            self.assertFalse(win.live_ir_canvas.isHidden())
            self.assertFalse(win.live_viil_canvas.isHidden())
            self.assertIsNotNone(win.rgb_stream_worker)
            self.assertIsNotNone(win.ir_stream_worker)
            assert win.ir_stream_worker is not None
            self.assertTrue(win.ir_stream_worker.split_strobe)
            self.assertEqual(mock_start.call_count, 2)
            self.assertEqual(
                win.viewer_status_lbl.text(),
                "Live Preview — RGB • IR Reflection • VIIL Fluorescence",
            )

            # Unchecking VIIL hides the VIIL pane and disables strobe splitting
            mock_start.reset_mock()
            win.viil_mode_cb.setChecked(False)
            self.app.processEvents()

            self.assertFalse(win.live_rgb_canvas.isHidden())
            self.assertFalse(win.live_ir_canvas.isHidden())
            self.assertTrue(win.live_viil_canvas.isHidden())
            self.assertIsNotNone(win.rgb_stream_worker)
            self.assertIsNotNone(win.ir_stream_worker)
            assert win.ir_stream_worker is not None
            self.assertFalse(win.ir_stream_worker.split_strobe)
            self.assertEqual(mock_start.call_count, 2)
            self.assertEqual(win.viewer_status_lbl.text(), "Live Preview — RGB • IR")

            # Same device for RGB and IR should not launch a competing IR stream worker
            win.stop_live_stream()
            win.viil_mode_cb.setChecked(True)
            win.ir_combo.blockSignals(True)
            win.ir_combo.clear()
            win.ir_combo.addItem(rgb_cam.label, rgb_cam)
            win.ir_combo.blockSignals(False)
            win._on_ir_camera_changed()
            mock_start.reset_mock()
            win.start_live_stream()
            self.app.processEvents()

            self.assertIsNotNone(win.rgb_stream_worker)
            self.assertIsNone(win.ir_stream_worker)
            self.assertEqual(mock_start.call_count, 1)

        win.stop_live_stream()
        win.close()


if __name__ == "__main__":
    unittest.main()
