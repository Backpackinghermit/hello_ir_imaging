#!/usr/bin/env python3
"""PyQt6 GUI for simultaneous RGB + IR webcam capture, alignment, and overlay."""

from datetime import datetime
import os
import subprocess
import sys
import time
from typing import Optional

from PIL import Image, ImageOps, ImageStat
from PyQt6.QtCore import QMimeData, QPoint, QRect, QSize, Qt, QThread, pyqtSignal
from PyQt6.QtGui import (
    QColor,
    QDrag,
    QFont,
    QIcon,
    QImage,
    QLinearGradient,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QWheelEvent,
)
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSlider,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from alignment import (
    OVERLAY_MODES,
    AlignmentParams,
    estimate_alignment,
    render_overlay,
    transform_ir_to_rgb,
)
from camera_backend import (
    CameraDevice,
    CameraMode,
    build_gst_command,
    capture_pair_with_ir_candidates,
    discover_cameras,
    pick_default_mode,
)
from spectral import (
    CHANNEL_NAMES,
    apply_channel_swap,
    approximate_spectrum,
    sample_region_bands,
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
            rgb_img, ir_candidates = capture_pair_with_ir_candidates(
                self.rgb_dev,
                self.rgb_mode,
                self.ir_dev,
                self.ir_mode,
                simultaneous=self.simultaneous,
            )
            self.finished_pair.emit(rgb_img, ir_candidates)
        except Exception as exc:
            self.failed.emit(str(exc))


class IrFramePickerDialog(QDialog):
    """Popup thumbnail picker for choosing between the two strobed IR frames."""

    def __init__(
        self, candidates: list[Image.Image], parent: Optional[QWidget] = None
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Select IR Frame")
        self.setModal(True)
        self.selected_image: Image.Image = max(
            candidates, key=lambda img: ImageStat.Stat(img).mean[0]
        )

        layout = QVBoxLayout(self)
        hint = QLabel("Click the IR frame you want to use (strobe ON vs. OFF):")
        layout.addWidget(hint)

        row = QHBoxLayout()
        row.setSpacing(12)
        layout.addLayout(row)

        means = [ImageStat.Stat(img).mean[0] for img in candidates]
        brightest_idx = max(range(len(means)), key=lambda i: means[i])
        darkest_idx = min(range(len(means)), key=lambda i: means[i])

        for idx, img in enumerate(candidates):
            col = QVBoxLayout()
            thumb = pil_to_qpixmap(img).scaled(
                360,
                240,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            btn = QPushButton()
            btn.setIcon(QIcon(thumb))
            btn.setIconSize(QSize(thumb.width(), thumb.height()))
            btn.setFixedSize(thumb.width() + 16, thumb.height() + 16)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setStyleSheet(
                "QPushButton { background-color: #16181d; border: 2px solid #3b4252; padding: 4px; }"
                "QPushButton:hover { border: 2px solid #3b82f6; }"
            )
            btn.clicked.connect(lambda _=False, im=img: self._choose(im))

            if len(candidates) >= 2 and means[brightest_idx] > means[darkest_idx] + 3.0:
                tag = "Brighter (Flash ON)" if idx == brightest_idx else "Darker (Flash OFF)"
            else:
                tag = f"Frame {idx + 1}"
            lbl = QLabel(f"{tag}  •  mean {means[idx]:.1f}")
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)

            col.addWidget(btn)
            col.addWidget(lbl)
            row.addLayout(col)

    def _choose(self, img: Image.Image) -> None:
        self.selected_image = img
        self.accept()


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
            try:
                proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                proc.kill()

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
    """Image display label supporting IR drag/scale, locked zoom/pan, and sample picking."""

    drag_delta = pyqtSignal(float, float)
    wheel_scale = pyqtSignal(float)
    zoom_changed = pyqtSignal(float)
    sample_clicked = pyqtSignal(int, int)

    def __init__(self, placeholder: str) -> None:
        super().__init__(placeholder)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(480, 320)
        self.setStyleSheet("background-color: #16181d; color: #9aa0a6; border: 1px solid #2c303a;")
        self._pixmap: Optional[QPixmap] = None
        self._last_pos = None
        self._image_size: tuple[int, int] = (640, 360)
        self._locked: bool = False
        self._picking: bool = False
        self._view_zoom: float = 1.0
        self._pan_x: float = 0.0
        self._pan_y: float = 0.0

    def set_locked(self, locked: bool) -> None:
        self._locked = locked

    def set_picking_sample(self, picking: bool) -> None:
        self._picking = picking
        self.setCursor(
            Qt.CursorShape.CrossCursor if picking else Qt.CursorShape.ArrowCursor
        )

    def reset_view(self) -> None:
        self._view_zoom = 1.0
        self._pan_x = 0.0
        self._pan_y = 0.0
        self._refresh_scaled()
        self.zoom_changed.emit(self._view_zoom)

    def set_image(self, img: Image.Image) -> None:
        self._image_size = img.size
        self._pixmap = pil_to_qpixmap(img)
        self._refresh_scaled()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._refresh_scaled()

    def _clamped_crop_rect(self) -> QRect:
        iw, ih = self._pixmap.width(), self._pixmap.height()
        cw = max(16, int(round(iw / self._view_zoom)))
        ch = max(16, int(round(ih / self._view_zoom)))
        max_pan_x = max(0.0, (iw - cw) / 2.0)
        max_pan_y = max(0.0, (ih - ch) / 2.0)
        self._pan_x = max(-max_pan_x, min(max_pan_x, self._pan_x))
        self._pan_y = max(-max_pan_y, min(max_pan_y, self._pan_y))
        x = int(round((iw - cw) / 2.0 + self._pan_x))
        y = int(round((ih - ch) / 2.0 + self._pan_y))
        return QRect(x, y, cw, ch)

    def _refresh_scaled(self) -> None:
        if self._pixmap is None:
            return
        source = self._pixmap
        if self._view_zoom > 1.001:
            source = self._pixmap.copy(self._clamped_crop_rect())
        scaled = source.scaled(
            self.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.setPixmap(scaled)

    def _pos_to_image_coords(self, pos) -> Optional[tuple[int, int]]:
        pm = self.pixmap()
        if self._pixmap is None or pm.isNull():
            return None
        off_x = (self.width() - pm.width()) / 2.0
        off_y = (self.height() - pm.height()) / 2.0
        rx = (pos.x() - off_x) / max(1, pm.width())
        ry = (pos.y() - off_y) / max(1, pm.height())
        if not (0.0 <= rx <= 1.0 and 0.0 <= ry <= 1.0):
            return None
        if self._view_zoom > 1.001:
            crop = self._clamped_crop_rect()
            ix = int(round(crop.x() + rx * crop.width()))
            iy = int(round(crop.y() + ry * crop.height()))
        else:
            ix = int(round(rx * self._image_size[0]))
            iy = int(round(ry * self._image_size[1]))
        ix = max(0, min(self._image_size[0] - 1, ix))
        iy = max(0, min(self._image_size[1] - 1, iy))
        return ix, iy

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._pixmap is not None:
            if self._picking:
                coords = self._pos_to_image_coords(event.position())
                if coords is not None:
                    self.sample_clicked.emit(*coords)
                return
            self._last_pos = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._picking:
            return
        if self._last_pos is not None and self._pixmap is not None:
            pos = event.position()
            pm = self.pixmap()
            vis_w = self._image_size[0] / self._view_zoom
            vis_h = self._image_size[1] / self._view_zoom
            scale_x = vis_w / max(1, pm.width())
            scale_y = vis_h / max(1, pm.height())
            dx = (pos.x() - self._last_pos.x()) * scale_x
            dy = (pos.y() - self._last_pos.y()) * scale_y
            self._last_pos = pos
            if self._locked:
                self._pan_x -= dx
                self._pan_y -= dy
                self._refresh_scaled()
            else:
                self.drag_delta.emit(dx, dy)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._last_pos = None
            self.setCursor(
                Qt.CursorShape.CrossCursor if self._picking else Qt.CursorShape.ArrowCursor
            )

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if self._locked and self._pixmap is not None:
            self.reset_view()

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self._pixmap is None:
            return
        steps = event.angleDelta().y() / 120.0
        if steps == 0:
            return
        if self._locked:
            self._view_zoom = max(1.0, min(8.0, self._view_zoom * (1.15 ** steps)))
            self._refresh_scaled()
            self.zoom_changed.emit(self._view_zoom)
        else:
            self.wheel_scale.emit(steps * 0.02)


class ScaledImageView(QLabel):
    """Aspect-preserving image label with optional sample-area click picking."""

    sample_clicked = pyqtSignal(int, int)

    def __init__(self, placeholder: str) -> None:
        super().__init__(placeholder)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(260, 240)
        self.setStyleSheet("background-color: #16181d; color: #9aa0a6; border: 1px solid #2c303a;")
        self._pixmap: Optional[QPixmap] = None
        self._image_size: tuple[int, int] = (640, 360)
        self._picking: bool = False

    def set_picking_sample(self, picking: bool) -> None:
        self._picking = picking
        self.setCursor(
            Qt.CursorShape.CrossCursor if picking else Qt.CursorShape.ArrowCursor
        )

    def set_image(self, img: Image.Image) -> None:
        self._image_size = img.size
        self._pixmap = pil_to_qpixmap(img)
        self._refresh_scaled()

    def set_qimage(self, qimg: QImage) -> None:
        self._image_size = (qimg.width(), qimg.height())
        self._pixmap = QPixmap.fromImage(qimg)
        self._refresh_scaled()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if (
            self._picking
            and event.button() == Qt.MouseButton.LeftButton
            and self._pixmap is not None
        ):
            pm = self.pixmap()
            if pm.isNull():
                return
            off_x = (self.width() - pm.width()) / 2.0
            off_y = (self.height() - pm.height()) / 2.0
            rx = (event.position().x() - off_x) / max(1, pm.width())
            ry = (event.position().y() - off_y) / max(1, pm.height())
            if 0.0 <= rx <= 1.0 and 0.0 <= ry <= 1.0:
                ix = max(0, min(self._image_size[0] - 1, int(round(rx * self._image_size[0]))))
                iy = max(0, min(self._image_size[1] - 1, int(round(ry * self._image_size[1]))))
                self.sample_clicked.emit(ix, iy)
            return
        super().mousePressEvent(event)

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


CHANNEL_COLORS = {
    "R": "#ef4444",
    "G": "#22c55e",
    "B": "#3b82f6",
    "IR": "#d946ef",
}


class ChannelSourceLabel(QLabel):
    """Draggable square source channel chip (B, G, R, or IR)."""

    def __init__(self, channel_name: str) -> None:
        super().__init__(channel_name)
        self.channel_name = channel_name
        color = CHANNEL_COLORS.get(channel_name, "#9aa0a6")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setFixedSize(42, 42)
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.setStyleSheet(
            f"background-color: {color}; color: white; font-weight: bold; "
            f"font-size: 13px; border: 2px solid #e5e7eb; border-radius: 5px;"
        )

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            drag = QDrag(self)
            mime = QMimeData()
            mime.setText(self.channel_name)
            drag.setMimeData(mime)
            drag.setPixmap(self.grab())
            drag.exec(Qt.DropAction.CopyAction)


class ChannelTargetSlot(QLabel):
    """Drop target square representing one RGB output channel."""

    channel_changed = pyqtSignal()

    def __init__(self, target_channel: str, default_source: str) -> None:
        super().__init__()
        self.target_channel = target_channel
        self.source_name = default_source
        self.setAcceptDrops(True)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setFixedSize(42, 42)
        self.setToolTip(f"Output {target_channel} channel (drop B, G, R, or IR here)")
        self.set_source(default_source, emit=False)

    def set_source(self, source_name: str, emit: bool = True) -> None:
        self.source_name = source_name
        color = CHANNEL_COLORS.get(source_name, "#9aa0a6")
        self.setText(self.target_channel)
        self.setStyleSheet(
            f"background-color: #16181d; color: #f3f4f6; font-weight: bold; "
            f"font-size: 13px; border: 3px solid {color}; border-radius: 5px;"
        )
        if emit:
            self.channel_changed.emit()

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasText() and event.mimeData().text() in CHANNEL_NAMES:
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        name = event.mimeData().text()
        if name in CHANNEL_NAMES:
            self.set_source(name)
            event.acceptProposedAction()


class ChannelPatchPanel(QWidget):
    """Left sidebar with Input Channels above Output Image and connecting threads."""

    mapping_changed = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self.setFixedWidth(230)
        self.setStyleSheet(
            "ChannelPatchPanel { background-color: #1e222a; border: 1px solid #2c303a; border-radius: 6px; }"
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 16, 14, 16)
        layout.setSpacing(10)

        in_lbl = QLabel("Input Channels")
        in_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        in_lbl.setStyleSheet("color: #e5e7eb; font-weight: bold;")
        layout.addWidget(in_lbl)

        # Input boxes: B, G, R, IR
        self.source_widgets: dict[str, ChannelSourceLabel] = {}
        in_row = QHBoxLayout()
        in_row.setSpacing(8)
        for ch_name in ("B", "G", "R", "IR"):
            chip = ChannelSourceLabel(ch_name)
            self.source_widgets[ch_name] = chip
            in_row.addWidget(chip)
        layout.addLayout(in_row)

        # Vertical gap where connecting threads are painted
        layout.addSpacing(68)

        # Output boxes: B, G, R (visually aligned under B, G, R inputs)
        out_b = ChannelTargetSlot("B", "B")
        out_g = ChannelTargetSlot("G", "G")
        out_r = ChannelTargetSlot("R", "R")
        self.slots_rgb: list[ChannelTargetSlot] = [out_r, out_g, out_b]

        out_row = QHBoxLayout()
        out_row.setSpacing(8)
        out_row.addStretch(1)
        for slot in (out_b, out_g, out_r):
            slot.channel_changed.connect(self._on_slot_changed)
            out_row.addWidget(slot)
        out_row.addStretch(1)
        layout.addLayout(out_row)

        out_lbl = QLabel("Output Image")
        out_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        out_lbl.setStyleSheet("color: #e5e7eb; font-weight: bold;")
        layout.addWidget(out_lbl)

        hint_lbl = QLabel("Drag an input channel onto an output slot")
        hint_lbl.setWordWrap(True)
        hint_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hint_lbl.setStyleSheet("color: #9aa0a6; font-size: 11px;")
        layout.addWidget(hint_lbl)

        reset_btn = QPushButton("Reset RGB")
        reset_btn.clicked.connect(self.reset_mapping)
        layout.addWidget(reset_btn)
        layout.addStretch(1)

    def _on_slot_changed(self) -> None:
        self.update()
        self.mapping_changed.emit()

    def reset_mapping(self) -> None:
        for slot, default_src in zip(self.slots_rgb, ("R", "G", "B")):
            slot.set_source(default_src, emit=False)
        self.update()
        self.mapping_changed.emit()

    def mapping(self) -> tuple[str, str, str]:
        return (
            self.slots_rgb[0].source_name,
            self.slots_rgb[1].source_name,
            self.slots_rgb[2].source_name,
        )

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        for slot in self.slots_rgb:
            src_widget = self.source_widgets.get(slot.source_name)
            if src_widget is None:
                continue
            p0 = src_widget.mapTo(
                self, src_widget.rect().center() + QPoint(0, src_widget.height() // 2)
            )
            p1 = slot.mapTo(
                self, slot.rect().center() - QPoint(0, slot.height() // 2)
            )
            mid_y = (p0.y() + p1.y()) / 2.0
            path = QPainterPath()
            path.moveTo(p0.x(), p0.y())
            path.cubicTo(p0.x(), mid_y, p1.x(), mid_y, p1.x(), p1.y())

            color = QColor(CHANNEL_COLORS.get(slot.source_name, "#9aa0a6"))
            painter.setPen(QPen(color, 2.5))
            painter.drawPath(path)

            painter.setBrush(color)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(p0, 3, 3)
            painter.drawEllipse(p1, 3, 3)


class SpectrumPlotWidget(QWidget):
    """Compact 400-950 nm approximate spectrum plot drawn with QPainter."""

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumHeight(165)
        self._bands: Optional[tuple[float, float, float, float]] = None
        self._wavelengths = None
        self._intensities = None

    def set_spectrum(self, bands: Optional[tuple[float, float, float, float]]) -> None:
        self._bands = bands
        if bands is None:
            self._wavelengths = None
            self._intensities = None
        else:
            self._wavelengths, self._intensities = approximate_spectrum(*bands)
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        rect = self.rect()
        painter.fillRect(rect, QColor("#16181d"))
        painter.setPen(QPen(QColor("#2c303a"), 1))
        painter.drawRect(rect.adjusted(0, 0, -1, -1))

        pad_l, pad_r, pad_t, pad_b = 30, 12, 12, 26
        plot_w = max(10, rect.width() - pad_l - pad_r)
        plot_h = max(10, rect.height() - pad_t - pad_b)
        wl_min, wl_max = 400.0, 950.0

        def wl_to_x(wl: float) -> float:
            return pad_l + ((wl - wl_min) / (wl_max - wl_min)) * plot_w

        def val_to_y(val: float) -> float:
            return pad_t + (1.0 - max(0.0, min(1.0, val))) * plot_h

        # Subtle grid + wavelength labels
        font = QFont()
        font.setPointSize(7)
        painter.setFont(font)

        for frac in (0.0, 0.5, 1.0):
            y = val_to_y(frac)
            painter.setPen(QPen(QColor("#262b36"), 1))
            painter.drawLine(int(pad_l), int(y), int(pad_l + plot_w), int(y))
            painter.setPen(QColor("#9aa0a6"))
            painter.drawText(2, int(y + 3), f"{frac:.1f}")

        for wl in (400, 500, 600, 700, 800, 900):
            x = wl_to_x(float(wl))
            painter.setPen(QPen(QColor("#262b36"), 1))
            painter.drawLine(int(x), int(pad_t), int(x), int(pad_t + plot_h))
            painter.setPen(QColor("#9aa0a6"))
            painter.drawText(int(x - 10), int(pad_t + plot_h + 15), str(wl))

        # Visible + IR wavelength bar along bottom of plot
        bar_y = int(pad_t + plot_h + 2)
        vis_x0 = int(wl_to_x(400.0))
        vis_x1 = int(wl_to_x(700.0))
        grad = QLinearGradient(vis_x0, 0, vis_x1, 0)
        grad.setColorAt(0.0, QColor("#7c3aed"))
        grad.setColorAt(0.2, QColor("#3b82f6"))
        grad.setColorAt(0.47, QColor("#22c55e"))
        grad.setColorAt(0.75, QColor("#eab308"))
        grad.setColorAt(1.0, QColor("#ef4444"))
        painter.fillRect(vis_x0, bar_y, max(1, vis_x1 - vis_x0), 4, grad)
        ir_x1 = int(wl_to_x(950.0))
        painter.fillRect(vis_x1, bar_y, max(1, ir_x1 - vis_x1), 4, QColor("#7f1d1d"))

        if self._wavelengths is None or self._intensities is None or self._bands is None:
            painter.setPen(QColor("#9aa0a6"))
            painter.drawText(
                rect, Qt.AlignmentFlag.AlignCenter, "Click 'Pick Sample Area' then click image"
            )
            return

        # Curve + translucent fill
        path = QPainterPath()
        fill_path = QPainterPath()
        first_x = wl_to_x(float(self._wavelengths[0]))
        base_y = val_to_y(0.0)
        path.moveTo(first_x, val_to_y(float(self._intensities[0])))
        fill_path.moveTo(first_x, base_y)
        fill_path.lineTo(first_x, val_to_y(float(self._intensities[0])))

        for wl, val in zip(self._wavelengths[1:], self._intensities[1:]):
            px, py = wl_to_x(float(wl)), val_to_y(float(val))
            path.lineTo(px, py)
            fill_path.lineTo(px, py)

        fill_path.lineTo(wl_to_x(float(self._wavelengths[-1])), base_y)
        fill_path.closeSubpath()

        painter.fillPath(fill_path, QColor(59, 130, 246, 55))
        painter.setPen(QPen(QColor("#60a5fa"), 2))
        painter.drawPath(path)

        # Anchor points: B(460), G(540), R(630), IR(850)
        r_val, g_val, b_val, ir_val = self._bands
        anchors = [
            (460.0, b_val, CHANNEL_COLORS["B"]),
            (540.0, g_val, CHANNEL_COLORS["G"]),
            (630.0, r_val, CHANNEL_COLORS["R"]),
            (850.0, ir_val, CHANNEL_COLORS["IR"]),
        ]
        for wl, val, col in anchors:
            px, py = wl_to_x(wl), val_to_y(val)
            painter.setBrush(QColor(col))
            painter.setPen(QPen(QColor("#ffffff"), 1))
            painter.drawEllipse(int(px - 4), int(py - 4), 8, 8)


class OpenImagesDialog(QDialog):
    """Dialog to pick an RGB image and an IR image from disk."""

    IMAGE_FILTER = "Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp);;All Files (*)"

    def __init__(
        self, start_dir: str, parent: Optional[QWidget] = None
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Open RGB + IR Images")
        self.setModal(True)
        self.resize(520, 150)
        self.last_dir = start_dir

        layout = QVBoxLayout(self)
        form = QFormLayout()
        layout.addLayout(form)

        self.rgb_edit = QLineEdit()
        self.rgb_edit.setPlaceholderText("Select an RGB image...")
        rgb_browse = QPushButton("Browse...")
        rgb_browse.clicked.connect(self._browse_rgb)
        rgb_row = QHBoxLayout()
        rgb_row.addWidget(self.rgb_edit, 1)
        rgb_row.addWidget(rgb_browse)
        form.addRow("RGB Image:", rgb_row)

        self.ir_edit = QLineEdit()
        self.ir_edit.setPlaceholderText("Select an IR image...")
        ir_browse = QPushButton("Browse...")
        ir_browse.clicked.connect(self._browse_ir)
        ir_row = QHBoxLayout()
        ir_row.addWidget(self.ir_edit, 1)
        ir_row.addWidget(ir_browse)
        form.addRow("IR Image:", ir_row)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        self.ok_btn = buttons.button(QDialogButtonBox.StandardButton.Ok)
        self.ok_btn.setEnabled(False)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.rgb_edit.textChanged.connect(self._validate)
        self.ir_edit.textChanged.connect(self._validate)

    def _browse_rgb(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select RGB Image", self.last_dir, self.IMAGE_FILTER
        )
        if not path:
            return
        self.last_dir = os.path.dirname(path)
        self.rgb_edit.setText(path)
        if not self.ir_edit.text().strip():
            for src, dst in (("_rgb.", "_ir."), ("_RGB.", "_IR.")):
                candidate = path.replace(src, dst)
                if candidate != path and os.path.isfile(candidate):
                    self.ir_edit.setText(candidate)
                    break

    def _browse_ir(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select IR Image", self.last_dir, self.IMAGE_FILTER
        )
        if not path:
            return
        self.last_dir = os.path.dirname(path)
        self.ir_edit.setText(path)
        if not self.rgb_edit.text().strip():
            for src, dst in (("_ir.", "_rgb."), ("_IR.", "_RGB.")):
                candidate = path.replace(src, dst)
                if candidate != path and os.path.isfile(candidate):
                    self.rgb_edit.setText(candidate)
                    break

    def _validate(self) -> None:
        ok = os.path.isfile(self.rgb_edit.text().strip()) and os.path.isfile(
            self.ir_edit.text().strip()
        )
        self.ok_btn.setEnabled(ok)

    def paths(self) -> tuple[str, str]:
        return self.rgb_edit.text().strip(), self.ir_edit.text().strip()


class DualCameraWindow(QMainWindow):
    """Main application window for dual RGB + IR camera capture and alignment."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("RGB + IR Camera Capture & Alignment")
        self.resize(1220, 760)

        self.cameras: list[CameraDevice] = []
        self.rgb_image: Optional[Image.Image] = None
        self.ir_image: Optional[Image.Image] = None
        self.ir_candidates: list[Image.Image] = []
        self.aligned_ir: Optional[Image.Image] = None
        self.overlay_image: Optional[Image.Image] = None
        self.channel_swap_image: Optional[Image.Image] = None
        self.sample_point: Optional[tuple[int, int]] = None
        self.align_params = AlignmentParams()
        self.worker: Optional[CaptureWorker] = None
        self.stream_worker: Optional[RgbStreamWorker] = None
        self.last_save_dir = os.path.expanduser("~")

        self._build_ui()
        self.refresh_cameras()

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

        self.open_btn = QPushButton("Open Images...")
        self.open_btn.setToolTip("Open existing RGB and IR image files from disk")
        self.open_btn.clicked.connect(self.open_images_dialog)

        self.pick_ir_btn = QPushButton("Switch IR Frame")
        self.pick_ir_btn.setEnabled(False)
        self.pick_ir_btn.setToolTip(
            "Choose between the two strobed IR frames from the last capture"
        )
        self.pick_ir_btn.clicked.connect(self.pick_ir_frame)

        self.live_btn = QPushButton("Viewer")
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
        cam_bar.addWidget(self.open_btn)
        cam_bar.addWidget(self.pick_ir_btn)
        cam_bar.addWidget(self.live_btn)
        cam_bar.addWidget(self.capture_btn)

        # Main workspace: views on left, controls on right
        body_layout = QHBoxLayout()
        root_layout.addLayout(body_layout, 1)

        self.tabs = QTabWidget()
        body_layout.addWidget(self.tabs, 3)

        self.live_stack = QStackedWidget()
        self.live_landing = QWidget()
        self.live_landing.setStyleSheet(
            "QWidget { background-color: #16181d; border: 1px solid #2c303a; }"
        )
        landing_layout = QVBoxLayout(self.live_landing)
        landing_layout.addStretch(1)

        landing_title = QLabel("Start a camera stream or load saved RGB + IR images")
        landing_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        landing_title.setStyleSheet("color: #d1d5db; font-size: 14px; border: none;")
        landing_layout.addWidget(landing_title)
        landing_layout.addSpacing(14)

        landing_btns = QHBoxLayout()
        landing_btns.addStretch(1)

        self.landing_open_cam_btn = QPushButton("Open Camera")
        self.landing_open_cam_btn.setStyleSheet(
            "QPushButton { background-color: #16a34a; color: white; font-weight: bold; "
            "font-size: 14px; padding: 12px 24px; border-radius: 6px; border: none; }"
            "QPushButton:hover { background-color: #15803d; }"
        )
        self.landing_open_cam_btn.clicked.connect(self.start_live_stream)

        self.landing_load_btn = QPushButton("Load Images")
        self.landing_load_btn.setStyleSheet(
            "QPushButton { background-color: #2563eb; color: white; font-weight: bold; "
            "font-size: 14px; padding: 12px 24px; border-radius: 6px; border: none; }"
            "QPushButton:hover { background-color: #1d4ed8; }"
        )
        self.landing_load_btn.clicked.connect(self.open_images_dialog)

        landing_btns.addWidget(self.landing_open_cam_btn)
        landing_btns.addSpacing(12)
        landing_btns.addWidget(self.landing_load_btn)
        landing_btns.addStretch(1)
        landing_layout.addLayout(landing_btns)
        landing_layout.addStretch(1)

        self.live_view = ScaledImageView("Starting RGB livestream...")
        self.live_stack.addWidget(self.live_landing)
        self.live_stack.addWidget(self.live_view)
        self.tabs.addTab(self.live_stack, "Viewer")

        self.overlay_view = InteractiveOverlayView(
            "Click 'Capture Pair' to capture RGB + IR images.\n"
            "Drag on the overlay to shift IR, or scroll to scale."
        )
        self.overlay_view.drag_delta.connect(self._on_canvas_drag)
        self.overlay_view.wheel_scale.connect(self._on_canvas_wheel)
        self.overlay_view.zoom_changed.connect(self._on_view_zoom_changed)
        self.overlay_view.sample_clicked.connect(self._on_sample_picked)
        self.tabs.addTab(self.overlay_view, "Overlay/Align")

        swap_widget = QWidget()
        swap_layout = QHBoxLayout(swap_widget)
        self.channel_patch = ChannelPatchPanel()
        self.channel_patch.mapping_changed.connect(self._update_channel_swap)
        swap_layout.addWidget(self.channel_patch)

        self.channel_swap_view = ScaledImageView(
            "Capture a pair to preview swapped RGB + IR channels."
        )
        self.channel_swap_view.sample_clicked.connect(self._on_sample_picked)
        swap_layout.addWidget(self.channel_swap_view, 1)
        self.tabs.addTab(swap_widget, "Channel Swap")

        # Right panel
        right_panel = QVBoxLayout()
        body_layout.addLayout(right_panel, 1)

        # Alignment group
        align_group = QGroupBox("IR Alignment (Drag / Scroll on Image)")
        align_layout = QVBoxLayout(align_group)
        align_btns = QHBoxLayout()
        self.auto_align_btn = QPushButton("AutoAlign")
        self.auto_align_btn.clicked.connect(self.auto_align)
        self.reset_align_btn = QPushButton("Reset")
        self.reset_align_btn.clicked.connect(self.reset_alignment)
        align_btns.addWidget(self.auto_align_btn)
        align_btns.addWidget(self.reset_align_btn)

        self.lock_align_btn = QPushButton("Lock Alignment (Zoom / Pan View)")
        self.lock_align_btn.setCheckable(True)
        self.lock_align_btn.setToolTip(
            "Lock IR alignment so mouse scroll/drag zooms and pans the overlay (double-click to reset 1x)"
        )
        self.lock_align_btn.setStyleSheet(
            "QPushButton { padding: 5px 10px; }"
            "QPushButton:checked { background-color: #d97706; color: white; font-weight: bold; }"
        )
        self.lock_align_btn.toggled.connect(self._on_lock_toggled)

        align_layout.addLayout(align_btns)
        align_layout.addWidget(self.lock_align_btn)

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

        # Spectral analysis group (underneath Export)
        spectral_group = QGroupBox("Spectral Analysis (Approx. 400-950 nm)")
        spectral_layout = QVBoxLayout(spectral_group)

        self.pick_sample_btn = QPushButton("Pick Sample Area")
        self.pick_sample_btn.setCheckable(True)
        self.pick_sample_btn.setToolTip(
            "Click to enable area picking, then click on the Overlay or Channel Swap image"
        )
        self.pick_sample_btn.setStyleSheet(
            "QPushButton { padding: 5px 10px; }"
            "QPushButton:checked { background-color: #0284c7; color: white; font-weight: bold; }"
        )
        self.pick_sample_btn.toggled.connect(self._on_pick_sample_toggled)

        self.spectrum_plot = SpectrumPlotWidget()
        self.spectrum_readout = QLabel("No sample selected (IR assumed 850 nm)")
        self.spectrum_readout.setWordWrap(True)
        self.spectrum_readout.setStyleSheet("color: #9aa0a6; font-size: 11px;")

        spectral_layout.addWidget(self.pick_sample_btn)
        spectral_layout.addWidget(self.spectrum_plot)
        spectral_layout.addWidget(self.spectrum_readout)
        right_panel.addWidget(spectral_group)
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
        self.tabs.setCurrentWidget(self.live_stack)
        self.live_stack.setCurrentWidget(self.live_view)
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
        self.live_btn.setText("Viewer")
        self.live_stack.setCurrentWidget(self.live_landing)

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

    def _on_capture_done(
        self, rgb_img: Image.Image, ir_candidates: list[Image.Image]
    ) -> None:
        self.capture_btn.setEnabled(True)
        self.live_btn.setEnabled(True)
        self.ir_candidates = ir_candidates
        self.pick_ir_btn.setEnabled(len(ir_candidates) > 1)

        ir_img = max(ir_candidates, key=lambda img: ImageStat.Stat(img).mean[0])

        self.rgb_image = rgb_img
        self.ir_image = ir_img
        self.sample_point = (rgb_img.size[0] // 2, rgb_img.size[1] // 2)
        self._update_overlay()
        self.tabs.setCurrentWidget(self.overlay_view)
        self.statusBar().showMessage(
            f"Captured RGB {rgb_img.size[0]}x{rgb_img.size[1]} + "
            f"IR {ir_img.size[0]}x{ir_img.size[1]}"
        )

    def pick_ir_frame(self) -> None:
        if len(self.ir_candidates) < 2:
            return
        dlg = IrFramePickerDialog(self.ir_candidates, parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self.ir_image = dlg.selected_image
            self._update_overlay()
            mean = ImageStat.Stat(self.ir_image).mean[0]
            self.statusBar().showMessage(f"Switched IR frame (mean {mean:.1f})")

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
        self._update_channel_swap()
        self._update_spectrum()

    def _update_channel_swap(self) -> None:
        if self.rgb_image is None or self.aligned_ir is None:
            return
        self.channel_swap_image = apply_channel_swap(
            self.rgb_image, self.aligned_ir, self.channel_patch.mapping()
        )
        self.channel_swap_view.set_image(self.channel_swap_image)

    def _on_pick_sample_toggled(self, picking: bool) -> None:
        self.overlay_view.set_picking_sample(picking)
        self.channel_swap_view.set_picking_sample(picking)
        if picking:
            self.statusBar().showMessage(
                "Click anywhere on the Overlay or Channel Swap image to sample its spectrum"
            )

    def _on_sample_picked(self, ix: int, iy: int) -> None:
        self.sample_point = (ix, iy)
        self._update_spectrum()
        self.pick_sample_btn.setChecked(False)

    def _update_spectrum(self) -> None:
        if self.rgb_image is None or self.aligned_ir is None or self.sample_point is None:
            self.spectrum_plot.set_spectrum(None)
            return
        cx, cy = self.sample_point
        bands = sample_region_bands(self.rgb_image, self.aligned_ir, cx, cy, radius=5)
        self.spectrum_plot.set_spectrum(bands)
        r_val, g_val, b_val, ir_val = bands
        self.spectrum_readout.setText(
            f"({cx}, {cy})  •  B:{b_val:.2f}  G:{g_val:.2f}  R:{r_val:.2f}  IR(850nm):{ir_val:.2f}"
        )

    def _on_canvas_drag(self, dx: float, dy: float) -> None:
        self.align_params.dx = max(-500.0, min(500.0, self.align_params.dx + dx))
        self.align_params.dy = max(-500.0, min(500.0, self.align_params.dy + dy))
        self._update_overlay()

    def _on_canvas_wheel(self, delta_scale: float) -> None:
        self.align_params.scale = max(0.25, min(3.00, self.align_params.scale + delta_scale))
        self._update_overlay()

    def _on_lock_toggled(self, locked: bool) -> None:
        self.overlay_view.set_locked(locked)
        self.auto_align_btn.setEnabled(not locked)
        self.reset_align_btn.setEnabled(not locked)
        if locked:
            self.lock_align_btn.setText("Unlock Alignment")
            self.statusBar().showMessage(
                "Alignment locked — scroll to zoom, drag to pan, double-click to reset 1x"
            )
        else:
            self.lock_align_btn.setText("Lock Alignment (Zoom / Pan View)")
            self.statusBar().showMessage("Alignment unlocked — drag to shift IR, scroll to scale IR")

    def _on_view_zoom_changed(self, zoom: float) -> None:
        self.statusBar().showMessage(f"Overlay zoom: {zoom:.2f}x (double-click to reset)")

    def auto_align(self) -> None:
        if self.rgb_image is None or self.ir_image is None:
            return
        dx, dy, scale = estimate_alignment(
            self.rgb_image, self.ir_image, self.align_params
        )
        self.align_params.dx = max(-500.0, min(500.0, dx))
        self.align_params.dy = max(-500.0, min(500.0, dy))
        self.align_params.scale = max(0.25, min(3.00, scale))
        self._update_overlay()
        self.statusBar().showMessage(
            f"Auto-aligned: dx={dx:.1f}px, dy={dy:.1f}px, scale={scale:.2f}x"
        )

    def reset_alignment(self) -> None:
        self.align_params = AlignmentParams()
        self._update_overlay()

    def open_images_dialog(self) -> None:
        self.stop_live_stream()
        dlg = OpenImagesDialog(self.last_save_dir, parent=self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        rgb_path, ir_path = dlg.paths()
        self.last_save_dir = os.path.dirname(rgb_path)
        try:
            self.load_image_pair(rgb_path, ir_path)
        except Exception as exc:
            QMessageBox.critical(self, "Open Error", f"Failed to load images:\n{exc}")

    def load_image_pair(self, rgb_path: str, ir_path: str) -> None:
        self.stop_live_stream()
        max_dim = 1600
        with Image.open(rgb_path) as im_rgb:
            rgb_img = ImageOps.exif_transpose(im_rgb).convert("RGB")
        if max(rgb_img.size) > max_dim:
            rgb_img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)

        with Image.open(ir_path) as im_ir:
            ir_img = ImageOps.exif_transpose(im_ir).convert("L")
        if max(ir_img.size) > max_dim:
            ir_img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)

        self.ir_candidates = []
        self.pick_ir_btn.setEnabled(False)
        self.align_params = AlignmentParams()
        self.rgb_image = rgb_img
        self.ir_image = ir_img
        self.sample_point = (rgb_img.size[0] // 2, rgb_img.size[1] // 2)
        self._update_overlay()
        self.tabs.setCurrentWidget(self.overlay_view)
        self.statusBar().showMessage(
            f"Loaded RGB {rgb_img.size[0]}x{rgb_img.size[1]} + "
            f"IR {ir_img.size[0]}x{ir_img.size[1]}"
        )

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
        if self.channel_swap_image is not None:
            swap_path = os.path.join(folder, f"capture_{stamp}_channel_swap.png")
            self.channel_swap_image.save(swap_path)
            self.statusBar().showMessage(f"Saved 5 images to {folder}")
        else:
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
