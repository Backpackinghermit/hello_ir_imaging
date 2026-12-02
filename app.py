#!/usr/bin/env python3
"""PyQt6 GUI for simultaneous RGB + IR webcam capture, alignment, and overlay."""

from datetime import datetime
import os
import subprocess
import sys
import time
from typing import Optional

from PIL import Image
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QImage, QMouseEvent, QPixmap, QWheelEvent
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSlider,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from alignment import (
    OVERLAY_MODES,
    AlignmentParams,
    estimate_translation,
    render_overlay,
    transform_ir_to_rgb,
)
from camera_backend import (
    CameraDevice,
    CameraMode,
    build_gst_command,
    capture_pair,
    discover_cameras,
    pick_default_mode,
)


def pil_to_qpixmap(img: Image.Image) -> QPixmap:
    """Convert a PIL Image to a QPixmap safely."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    data = rgb.tobytes("raw", "RGB")
    qimg = QImage(data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


class CaptureWorker(QThread):
    """Background thread for capturing an RGB + IR image pair."""

    finished_pair = pyqtSignal(object, object)
    failed = pyqtSignal(str)

    def __init__(
        self,
        rgb_dev: str,
        rgb_mode: CameraMode,
        ir_dev: str,
        ir_mode: CameraMode,
        simultaneous: bool,
    ) -> None:
        super().__init__()
        self.rgb_dev = rgb_dev
        self.rgb_mode = rgb_mode
        self.ir_dev = ir_dev
        self.ir_mode = ir_mode
        self.simultaneous = simultaneous

    def run(self) -> None:
        try:
            rgb_img, ir_img = capture_pair(
                self.rgb_dev,
                self.rgb_mode,
                self.ir_dev,
                self.ir_mode,
                simultaneous=self.simultaneous,
            )
            self.finished_pair.emit(rgb_img, ir_img)
        except Exception as exc:
            self.failed.emit(str(exc))


class RgbStreamWorker(QThread):
    """Background thread streaming continuous RGB frames from a V4L2 device."""

    frame_ready = pyqtSignal(QImage)
    failed = pyqtSignal(str)

    def __init__(self, device: str, mode: CameraMode) -> None:
        super().__init__()
        self.device = device
        self.mode = mode
        self._stop_requested = False
        self._proc: Optional[subprocess.Popen[bytes]] = None

    def stop(self) -> None:
        """Signal the stream loop to stop and terminate the GStreamer subprocess."""
        self._stop_requested = True
        proc = self._proc
        if proc is not None and proc.poll() is None:
            proc.terminate()

    def run(self) -> None:
        w, h = self.mode.width, self.mode.height
        frame_bytes = w * h * 3
        cmd = build_gst_command(self.device, self.mode, as_grey=False)
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            stdout = self._proc.stdout
            if stdout is None:
                raise RuntimeError("Failed to open GStreamer stdout pipe")

            while not self._stop_requested:
                chunk = stdout.read(frame_bytes)
                if len(chunk) < frame_bytes:
                    break
                if self._stop_requested:
                    break
                qimg = QImage(chunk, w, h, w * 3, QImage.Format.Format_RGB888).copy()
                self.frame_ready.emit(qimg)

            rc = self._proc.wait(timeout=2)
            if not self._stop_requested and rc != 0:
                err = (
                    self._proc.stderr.read().decode(errors="replace").strip()
                    if self._proc.stderr
                    else ""
                )
                self.failed.emit(
                    f"RGB livestream stopped on {self.device}: {err or f'exit {rc}'}"
                )
        except Exception as exc:
            if not self._stop_requested:
                self.failed.emit(str(exc))
        finally:
            if self._proc is not None and self._proc.poll() is None:
                self._proc.kill()
                self._proc.wait(timeout=2)
            self._proc = None


class InteractiveOverlayView(QLabel):
    """Image display label that supports mouse drag to shift and wheel to scale."""

    drag_delta = pyqtSignal(float, float)
    wheel_scale = pyqtSignal(float)

    def __init__(self, placeholder: str) -> None:
        super().__init__(placeholder)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(480, 320)
        self.setStyleSheet("background-color: #16181d; color: #9aa0a6; border: 1px solid #2c303a;")
        self._pixmap: Optional[QPixmap] = None
        self._last_pos = None
        self._image_size: tuple[int, int] = (640, 360)

    def set_image(self, img: Image.Image) -> None:
        self._image_size = img.size
        self._pixmap = pil_to_qpixmap(img)
        self._refresh_scaled()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._refresh_scaled()

    def _refresh_scaled(self) -> None:
        if self._pixmap is None:
            return
        scaled = self._pixmap.scaled(
            self.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.setPixmap(scaled)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._pixmap is not None:
            self._last_pos = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._last_pos is not None and self._pixmap is not None:
            pos = event.position()
            pm = self.pixmap()
            scale_x = self._image_size[0] / max(1, pm.width())
            scale_y = self._image_size[1] / max(1, pm.height())
            dx = (pos.x() - self._last_pos.x()) * scale_x
            dy = (pos.y() - self._last_pos.y()) * scale_y
            self._last_pos = pos
            self.drag_delta.emit(dx, dy)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._last_pos = None
            self.setCursor(Qt.CursorShape.ArrowCursor)

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self._pixmap is None:
            return
        steps = event.angleDelta().y() / 120.0
        if steps != 0:
            self.wheel_scale.emit(steps * 0.02)


class ScaledImageView(QLabel):
    """Read-only aspect-preserving image label for side-by-side preview."""

    def __init__(self, placeholder: str) -> None:
        super().__init__(placeholder)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(260, 240)
        self.setStyleSheet("background-color: #16181d; color: #9aa0a6; border: 1px solid #2c303a;")
        self._pixmap: Optional[QPixmap] = None

    def set_image(self, img: Image.Image) -> None:
        self._pixmap = pil_to_qpixmap(img)
        self._refresh_scaled()

    def set_qimage(self, qimg: QImage) -> None:
        self._pixmap = QPixmap.fromImage(qimg)
        self._refresh_scaled()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._refresh_scaled()

    def _refresh_scaled(self) -> None:
        if self._pixmap is None:
            return
        self.setPixmap(
            self._pixmap.scaled(
                self.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )


class DualCameraWindow(QMainWindow):
    """Main application window for dual RGB + IR camera capture and alignment."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("RGB + IR Camera Capture & Alignment")
        self.resize(1220, 760)

        self.cameras: list[CameraDevice] = []
        self.rgb_image: Optional[Image.Image] = None
        self.ir_image: Optional[Image.Image] = None
        self.aligned_ir: Optional[Image.Image] = None
        self.overlay_image: Optional[Image.Image] = None
        self.align_params = AlignmentParams()
        self.worker: Optional[CaptureWorker] = None
        self.stream_worker: Optional[RgbStreamWorker] = None
        self.last_save_dir = os.path.expanduser("~")

        self._build_ui()
        self.refresh_cameras()
        self.start_live_stream()

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setSpacing(10)

        # Top camera bar
        cam_bar = QHBoxLayout()
        root_layout.addLayout(cam_bar)

        self.rgb_combo = QComboBox()
        self.rgb_combo.currentIndexChanged.connect(self._on_rgb_camera_changed)
        self.rgb_mode_combo = QComboBox()
        self.rgb_mode_combo.currentIndexChanged.connect(self._on_rgb_mode_changed)

        self.ir_combo = QComboBox()
        self.ir_combo.currentIndexChanged.connect(self._on_ir_camera_changed)
        self.ir_mode_combo = QComboBox()

        self.refresh_btn = QPushButton("Refresh Devices")
        self.refresh_btn.clicked.connect(self.refresh_cameras)

        self.live_btn = QPushButton("Live RGB")
        self.live_btn.setCheckable(True)
        self.live_btn.setStyleSheet(
            "QPushButton { background-color: #374151; color: white; font-weight: bold; padding: 6px 12px; }"
            "QPushButton:checked { background-color: #16a34a; color: white; }"
            "QPushButton:disabled { background-color: #4b5563; }"
        )
        self.live_btn.clicked.connect(self._toggle_live_stream)

        self.capture_btn = QPushButton("Capture Pair")
        self.capture_btn.setStyleSheet(
            "QPushButton { background-color: #2563eb; color: white; font-weight: bold; padding: 6px 14px; }"
            "QPushButton:disabled { background-color: #4b5563; }"
        )
        self.capture_btn.clicked.connect(self.start_capture)

        cam_bar.addWidget(QLabel("RGB:"))
        cam_bar.addWidget(self.rgb_combo, 2)
        cam_bar.addWidget(self.rgb_mode_combo, 1)
        cam_bar.addWidget(QLabel("IR:"))
        cam_bar.addWidget(self.ir_combo, 2)
        cam_bar.addWidget(self.ir_mode_combo, 1)
        cam_bar.addWidget(self.refresh_btn)
        cam_bar.addWidget(self.live_btn)
        cam_bar.addWidget(self.capture_btn)

        # Main workspace: views on left, controls on right
        body_layout = QHBoxLayout()
        root_layout.addLayout(body_layout, 1)

        self.tabs = QTabWidget()
        body_layout.addWidget(self.tabs, 3)

        self.live_view = ScaledImageView(
            "RGB livestream stopped.\nClick 'Live RGB' to preview framing."
        )
        self.tabs.addTab(self.live_view, "Live RGB")

        self.overlay_view = InteractiveOverlayView(
            "Click 'Capture Pair' to capture RGB + IR images.\n"
            "Drag on the overlay to shift IR, or scroll to scale."
        )
        self.overlay_view.drag_delta.connect(self._on_canvas_drag)
        self.overlay_view.wheel_scale.connect(self._on_canvas_wheel)
        self.tabs.addTab(self.overlay_view, "Overlay & Align")

        side_widget = QWidget()
        side_layout = QHBoxLayout(side_widget)
        self.rgb_view = ScaledImageView("RGB Image")
        self.ir_view = ScaledImageView("IR Image")
        side_layout.addWidget(self.rgb_view)
        side_layout.addWidget(self.ir_view)
        self.tabs.addTab(side_widget, "Side-by-Side")

        # Right panel
        right_panel = QVBoxLayout()
        body_layout.addLayout(right_panel, 1)

        # Alignment group
        align_group = QGroupBox("IR Alignment (Drag / Scroll on Image)")
        align_btns = QHBoxLayout(align_group)
        self.auto_align_btn = QPushButton("Auto-Align (Edges)")
        self.auto_align_btn.clicked.connect(self.auto_align)
        self.reset_align_btn = QPushButton("Reset")
        self.reset_align_btn.clicked.connect(self.reset_alignment)
        align_btns.addWidget(self.auto_align_btn)
        align_btns.addWidget(self.reset_align_btn)

        right_panel.addWidget(align_group)

        # Overlay group
        overlay_group = QGroupBox("Overlay Visualization")
        overlay_form = QFormLayout(overlay_group)

        self.overlay_mode_combo = QComboBox()
        self.overlay_mode_combo.addItems(OVERLAY_MODES)
        self.overlay_mode_combo.setCurrentText("IR Red Tint")
        self.overlay_mode_combo.currentIndexChanged.connect(self._update_overlay)

        self.opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.opacity_slider.setRange(0, 100)
        self.opacity_slider.setValue(50)
        self.opacity_slider.valueChanged.connect(self._update_overlay)

        overlay_form.addRow("Blend Mode:", self.overlay_mode_combo)
        overlay_form.addRow("IR Opacity / Split:", self.opacity_slider)
        right_panel.addWidget(overlay_group)

        # Export group
        export_group = QGroupBox("Export")
        export_layout = QVBoxLayout(export_group)

        self.save_all_btn = QPushButton("Save All (RGB + IR + Aligned + Overlay)")
        self.save_all_btn.clicked.connect(self.save_all)

        export_layout.addWidget(self.save_all_btn)
        right_panel.addWidget(export_group)
        right_panel.addStretch(1)

        self.statusBar().showMessage("Ready")

    def refresh_cameras(self) -> None:
        self.cameras = discover_cameras()
        self.rgb_combo.blockSignals(True)
        self.ir_combo.blockSignals(True)
        self.rgb_combo.clear()
        self.ir_combo.clear()

        for cam in self.cameras:
            self.rgb_combo.addItem(cam.label, cam)
            self.ir_combo.addItem(cam.label, cam)

        # Auto-select first RGB and first IR camera
        rgb_idx = next((i for i, c in enumerate(self.cameras) if not c.is_ir), 0)
        ir_idx = next((i for i, c in enumerate(self.cameras) if c.is_ir), 0)
        if self.cameras:
            self.rgb_combo.setCurrentIndex(rgb_idx)
            self.ir_combo.setCurrentIndex(ir_idx)

        self.rgb_combo.blockSignals(False)
        self.ir_combo.blockSignals(False)
        self._on_rgb_camera_changed()
        self._on_ir_camera_changed()

        self.statusBar().showMessage(f"Found {len(self.cameras)} V4L2 capture device(s)")

    def _populate_modes(self, cam_combo: QComboBox, mode_combo: QComboBox) -> None:
        mode_combo.clear()
        cam: Optional[CameraDevice] = cam_combo.currentData()
        if cam is None:
            return
        default_mode = pick_default_mode(cam)
        default_idx = 0
        for i, mode in enumerate(cam.modes):
            mode_combo.addItem(mode.label, mode)
            if mode == default_mode:
                default_idx = i
        mode_combo.setCurrentIndex(default_idx)

    def _on_rgb_camera_changed(self) -> None:
        self.rgb_mode_combo.blockSignals(True)
        self._populate_modes(self.rgb_combo, self.rgb_mode_combo)
        self.rgb_mode_combo.blockSignals(False)
        if self.live_btn.isChecked():
            self.start_live_stream()

    def _on_rgb_mode_changed(self) -> None:
        if self.live_btn.isChecked():
            self.start_live_stream()

    def _on_ir_camera_changed(self) -> None:
        self._populate_modes(self.ir_combo, self.ir_mode_combo)

    def _toggle_live_stream(self, checked: bool) -> None:
        if checked:
            self.start_live_stream()
        else:
            self.stop_live_stream()
            self.statusBar().showMessage("RGB livestream stopped")

    def start_live_stream(self) -> None:
        self.stop_live_stream()
        rgb_cam: Optional[CameraDevice] = self.rgb_combo.currentData()
        rgb_mode: Optional[CameraMode] = self.rgb_mode_combo.currentData()
        if not rgb_cam or not rgb_mode:
            self.live_btn.setChecked(False)
            return

        self.live_btn.setChecked(True)
        self.live_btn.setText("Stop Live")
        self.tabs.setCurrentWidget(self.live_view)
        self.statusBar().showMessage(
            f"Streaming RGB {rgb_cam.device} ({rgb_mode.label})..."
        )
        self.stream_worker = RgbStreamWorker(rgb_cam.device, rgb_mode)
        self.stream_worker.frame_ready.connect(self.live_view.set_qimage)
        self.stream_worker.failed.connect(self._on_stream_failed)
        self.stream_worker.start()

    def stop_live_stream(self) -> None:
        if self.stream_worker is not None:
            self.stream_worker.stop()
            self.stream_worker.wait(3000)
            self.stream_worker = None
            # Give the UVC driver a brief moment to release the device before re-opening.
            time.sleep(0.15)
        self.live_btn.setChecked(False)
        self.live_btn.setText("Live RGB")

    def _on_stream_failed(self, msg: str) -> None:
        self.stop_live_stream()
        self.statusBar().showMessage("RGB livestream error")
        QMessageBox.warning(self, "RGB Livestream Error", msg)

    def start_capture(self) -> None:
        rgb_cam: Optional[CameraDevice] = self.rgb_combo.currentData()
        ir_cam: Optional[CameraDevice] = self.ir_combo.currentData()
        rgb_mode: Optional[CameraMode] = self.rgb_mode_combo.currentData()
        ir_mode: Optional[CameraMode] = self.ir_mode_combo.currentData()

        if not rgb_cam or not ir_cam or not rgb_mode or not ir_mode:
            QMessageBox.warning(self, "No Camera", "Select both an RGB and an IR camera.")
            return

        # Release the RGB V4L2 device before capturing the RGB + IR pair.
        self.stop_live_stream()

        self.capture_btn.setEnabled(False)
        self.live_btn.setEnabled(False)
        self.statusBar().showMessage("Capturing RGB + IR pair...")

        self.worker = CaptureWorker(
            rgb_cam.device,
            rgb_mode,
            ir_cam.device,
            ir_mode,
            simultaneous=True,
        )
        self.worker.finished_pair.connect(self._on_capture_done)
        self.worker.failed.connect(self._on_capture_failed)
        self.worker.start()

    def _on_capture_done(self, rgb_img: Image.Image, ir_img: Image.Image) -> None:
        self.capture_btn.setEnabled(True)
        self.live_btn.setEnabled(True)
        self.rgb_image = rgb_img
        self.ir_image = ir_img
        self.rgb_view.set_image(rgb_img)
        self.ir_view.set_image(ir_img)
        self._update_overlay()
        self.tabs.setCurrentWidget(self.overlay_view)
        self.statusBar().showMessage(
            f"Captured RGB {rgb_img.size[0]}x{rgb_img.size[1]} + "
            f"IR {ir_img.size[0]}x{ir_img.size[1]}"
        )

    def _on_capture_failed(self, msg: str) -> None:
        self.capture_btn.setEnabled(True)
        self.live_btn.setEnabled(True)
        self.statusBar().showMessage("Capture failed")
        QMessageBox.critical(self, "Capture Error", msg)

    def _update_overlay(self) -> None:
        if self.rgb_image is None or self.ir_image is None:
            return
        self.aligned_ir = transform_ir_to_rgb(
            self.ir_image, self.rgb_image.size, self.align_params
        )
        opacity = self.opacity_slider.value() / 100.0
        mode = self.overlay_mode_combo.currentText()
        self.overlay_image = render_overlay(
            self.rgb_image,
            self.aligned_ir,
            mode=mode,
            opacity=opacity,
            split_ratio=opacity,
        )
        self.overlay_view.set_image(self.overlay_image)

    def _on_canvas_drag(self, dx: float, dy: float) -> None:
        self.align_params.dx = max(-500.0, min(500.0, self.align_params.dx + dx))
        self.align_params.dy = max(-500.0, min(500.0, self.align_params.dy + dy))
        self._update_overlay()

    def _on_canvas_wheel(self, delta_scale: float) -> None:
        self.align_params.scale = max(0.25, min(3.00, self.align_params.scale + delta_scale))
        self._update_overlay()

    def auto_align(self) -> None:
        if self.rgb_image is None or self.ir_image is None:
            return
        dx, dy = estimate_translation(
            self.rgb_image, self.ir_image, self.align_params
        )
        self.align_params.dx = max(-500.0, min(500.0, dx))
        self.align_params.dy = max(-500.0, min(500.0, dy))
        self._update_overlay()
        self.statusBar().showMessage(f"Auto-aligned shift: dx={dx:.1f}px, dy={dy:.1f}px")

    def reset_alignment(self) -> None:
        self.align_params = AlignmentParams()
        self._update_overlay()

    def save_all(self) -> None:
        if self.rgb_image is None or self.ir_image is None or self.overlay_image is None:
            QMessageBox.information(self, "Nothing to Save", "Capture a pair first.")
            return
        folder = QFileDialog.getExistingDirectory(
            self, "Select Output Folder", self.last_save_dir
        )
        if not folder:
            return
        self.last_save_dir = folder
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        paths = {
            "rgb": os.path.join(folder, f"capture_{stamp}_rgb.png"),
            "ir": os.path.join(folder, f"capture_{stamp}_ir.png"),
            "aligned_ir": os.path.join(folder, f"capture_{stamp}_ir_aligned.png"),
            "overlay": os.path.join(folder, f"capture_{stamp}_overlay.png"),
        }
        self.rgb_image.save(paths["rgb"])
        self.ir_image.save(paths["ir"])
        if self.aligned_ir is not None:
            self.aligned_ir.save(paths["aligned_ir"])
        self.overlay_image.save(paths["overlay"])
        self.statusBar().showMessage(f"Saved 4 images to {folder}")

    def closeEvent(self, event) -> None:
        self.stop_live_stream()
        super().closeEvent(event)


def main() -> int:
    app = QApplication(sys.argv)
    win = DualCameraWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
