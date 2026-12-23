"""High-performance QPainter image viewport with zoom-to-cursor, pan, IR drag, and split handle."""

from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import (
    QColor,
    QFont,
    QImage,
    QMouseEvent,
    QPainter,
    QPen,
    QPixmap,
    QWheelEvent,
)
from PyQt6.QtWidgets import QSizePolicy, QWidget


class ImageCanvas(QWidget):
    """Smooth custom-painted viewport supporting zoom, pan, IR alignment, and split divider."""

    drag_delta = pyqtSignal(float, float)
    wheel_scale = pyqtSignal(float)
    wheel_rotate = pyqtSignal(float)
    zoom_changed = pyqtSignal(float)
    view_changed = pyqtSignal(float, float, float)  # zoom, pan_x, pan_y
    split_ratio_changed = pyqtSignal(float)

    def __init__(
        self,
        placeholder: str = "",
        allow_align_drag: bool = False,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setMinimumSize(320, 220)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)

        self._placeholder = placeholder
        self._allow_align_drag = allow_align_drag
        self._pixmap: Optional[QPixmap] = None
        self._image_size: tuple[int, int] = (0, 0)

        self._locked: bool = not allow_align_drag
        self._split_mode: bool = False
        self._split_ratio: float = 0.5
        self._dragging_split: bool = False

        self._view_zoom: float = 1.0
        self._pan_x: float = 0.0
        self._pan_y: float = 0.0
        self._last_pos: Optional[QPointF] = None

        self._badge_text: str = ""

    def set_placeholder(self, text: str) -> None:
        self._placeholder = text
        self.update()

    def set_qimage(self, qimg: QImage) -> None:
        self._image_size = (qimg.width(), qimg.height())
        self._pixmap = QPixmap.fromImage(qimg)
        self._clamp_pan()
        self.update()

    def clear_image(self) -> None:
        self._pixmap = None
        self._image_size = (0, 0)
        self.update()

    def set_locked(self, locked: bool) -> None:
        self._locked = locked or (not self._allow_align_drag)
        self._update_cursor()

    def set_split_mode(self, enabled: bool, ratio: float = 0.5) -> None:
        self._split_mode = enabled
        self._split_ratio = max(0.0, min(1.0, ratio))
        self.update()

    def set_badge(self, text: str) -> None:
        if self._badge_text != text:
            self._badge_text = text
            self.update()

    def set_view_state(self, zoom: float, pan_x: float, pan_y: float) -> None:
        self._view_zoom = max(1.0, min(12.0, zoom))
        self._pan_x = pan_x
        self._pan_y = pan_y
        self._clamp_pan()
        self.update()

    def reset_view(self) -> None:
        self._view_zoom = 1.0
        self._pan_x = 0.0
        self._pan_y = 0.0
        self.update()
        self.zoom_changed.emit(self._view_zoom)
        self.view_changed.emit(self._view_zoom, self._pan_x, self._pan_y)

    def _update_cursor(self) -> None:
        if self._dragging_split:
            self.setCursor(Qt.CursorShape.SplitHCursor)
        elif self._last_pos is not None:
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)

    def _clamp_pan(self) -> None:
        iw, ih = self._image_size
        if iw <= 0 or ih <= 0:
            self._pan_x = 0.0
            self._pan_y = 0.0
            return
        vis_w = iw / self._view_zoom
        vis_h = ih / self._view_zoom
        max_px = max(0.0, (iw - vis_w) / 2.0)
        max_py = max(0.0, (ih - vis_h) / 2.0)
        self._pan_x = max(-max_px, min(max_px, self._pan_x))
        self._pan_y = max(-max_py, min(max_py, self._pan_y))

    def _viewport_geometry(self) -> Optional[tuple[QRectF, QRectF]]:
        if self._pixmap is None or self._pixmap.isNull():
            return None
        iw, ih = float(self._pixmap.width()), float(self._pixmap.height())
        ww, wh = float(self.width()), float(self.height())
        if iw <= 0 or ih <= 0 or ww <= 0 or wh <= 0:
            return None

        vis_w = iw / self._view_zoom
        vis_h = ih / self._view_zoom
        sx = (iw - vis_w) / 2.0 + self._pan_x
        sy = (ih - vis_h) / 2.0 + self._pan_y
        src_rect = QRectF(sx, sy, vis_w, vis_h)

        scale = min(ww / vis_w, wh / vis_h)
        tw = vis_w * scale
        th = vis_h * scale
        tx = (ww - tw) / 2.0
        ty = (wh - th) / 2.0
        dst_rect = QRectF(tx, ty, tw, th)
        return src_rect, dst_rect

    def _widget_to_image(self, pos: QPointF) -> Optional[tuple[float, float]]:
        geom = self._viewport_geometry()
        if geom is None:
            return None
        src_rect, dst_rect = geom
        if not dst_rect.contains(pos):
            return None
        rx = (pos.x() - dst_rect.left()) / max(1e-6, dst_rect.width())
        ry = (pos.y() - dst_rect.top()) / max(1e-6, dst_rect.height())
        ix = src_rect.left() + rx * src_rect.width()
        iy = src_rect.top() + ry * src_rect.height()
        return ix, iy

    def _image_to_widget(self, ix: float, iy: float) -> Optional[QPointF]:
        geom = self._viewport_geometry()
        if geom is None:
            return None
        src_rect, dst_rect = geom
        rx = (ix - src_rect.left()) / max(1e-6, src_rect.width())
        ry = (iy - src_rect.top()) / max(1e-6, src_rect.height())
        wx = dst_rect.left() + rx * dst_rect.width()
        wy = dst_rect.top() + ry * dst_rect.height()
        return QPointF(wx, wy)

    def _is_near_split_line(self, pos: QPointF) -> bool:
        if not self._split_mode or self._pixmap is None:
            return False
        split_ix = self._split_ratio * self._pixmap.width()
        pt = self._image_to_widget(split_ix, 0.0)
        if pt is None:
            return False
        return abs(pos.x() - pt.x()) <= 10.0

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        rect = self.rect()
        painter.fillRect(rect, QColor("#11141a"))
        painter.setPen(QPen(QColor("#2a303d"), 1))
        painter.drawRect(rect.adjusted(0, 0, -1, -1))

        geom = self._viewport_geometry()
        if geom is None or self._pixmap is None:
            painter.setPen(QColor("#94a3b8"))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, self._placeholder)
            return

        src_rect, dst_rect = geom
        painter.drawPixmap(dst_rect, self._pixmap, src_rect)

        if self._split_mode:
            split_ix = self._split_ratio * self._pixmap.width()
            split_pt = self._image_to_widget(split_ix, 0.0)
            if split_pt is not None and dst_rect.left() <= split_pt.x() <= dst_rect.right():
                sx = split_pt.x()
                painter.setPen(QPen(QColor("#22d3ee"), 2))
                painter.drawLine(QPointF(sx, dst_rect.top()), QPointF(sx, dst_rect.bottom()))
                cy = dst_rect.center().y()
                painter.setBrush(QColor("#0e7490"))
                painter.setPen(QPen(QColor("#67e8f9"), 1.5))
                painter.drawRoundedRect(QRectF(sx - 9, cy - 16, 18, 32), 6, 6)
                painter.setPen(QPen(QColor("#ffffff"), 1.5))
                painter.drawLine(QPointF(sx - 3, cy - 6), QPointF(sx - 3, cy + 6))
                painter.drawLine(QPointF(sx + 3, cy - 6), QPointF(sx + 3, cy + 6))

        badges = []
        if self._badge_text:
            badges.append(self._badge_text)
        if self._view_zoom > 1.02:
            badges.append(f"{self._view_zoom:.2f}x")
        if badges:
            text = "  •  ".join(badges)
            font = QFont()
            font.setPointSize(8)
            font.setBold(True)
            painter.setFont(font)
            fm = painter.fontMetrics()
            tw = fm.horizontalAdvance(text) + 16
            pill = QRectF(10, 10, tw, 22)
            painter.setPen(QPen(QColor("#334155"), 1))
            painter.setBrush(QColor(15, 20, 30, 210))
            painter.drawRoundedRect(pill, 5, 5)
            painter.setPen(QColor("#e2e8f0"))
            painter.drawText(pill, Qt.AlignmentFlag.AlignCenter, text)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._pixmap is not None:
            pos = event.position()
            if self._is_near_split_line(pos):
                self._dragging_split = True
                self._update_cursor()
                return
            self._last_pos = pos
            self._update_cursor()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        if self._dragging_split and self._pixmap is not None:
            geom = self._viewport_geometry()
            if geom is not None:
                src_rect, dst_rect = geom
                rx = (pos.x() - dst_rect.left()) / max(1e-6, dst_rect.width())
                ix = src_rect.left() + rx * src_rect.width()
                ratio = max(0.0, min(1.0, ix / max(1, self._pixmap.width())))
                self._split_ratio = ratio
                self.split_ratio_changed.emit(ratio)
                self.update()
            return

        if self._last_pos is not None and self._pixmap is not None:
            geom = self._viewport_geometry()
            if geom is None:
                return
            src_rect, dst_rect = geom
            scale_x = src_rect.width() / max(1e-6, dst_rect.width())
            scale_y = src_rect.height() / max(1e-6, dst_rect.height())
            dx = (pos.x() - self._last_pos.x()) * scale_x
            dy = (pos.y() - self._last_pos.y()) * scale_y
            self._last_pos = pos

            if self._locked or (event.modifiers() & Qt.KeyboardModifier.ControlModifier):
                self._pan_x -= dx
                self._pan_y -= dy
                self._clamp_pan()
                self.update()
                self.view_changed.emit(self._view_zoom, self._pan_x, self._pan_y)
            else:
                self.drag_delta.emit(dx, dy)
            return

        if self._is_near_split_line(pos):
            self.setCursor(Qt.CursorShape.SplitHCursor)
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._last_pos = None
            self._dragging_split = False
            self._update_cursor()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if self._pixmap is not None and (self._locked or self._view_zoom > 1.01):
            self.reset_view()

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self._pixmap is None:
            return
        steps = event.angleDelta().y() / 120.0
        if steps == 0:
            return
        mods = event.modifiers()

        if (not self._locked) and (mods & Qt.KeyboardModifier.ShiftModifier):
            self.wheel_rotate.emit(steps * 0.5)
            return

        zoom_viewport = self._locked or bool(mods & Qt.KeyboardModifier.ControlModifier)
        if zoom_viewport:
            before = self._widget_to_image(event.position())
            new_zoom = max(1.0, min(12.0, self._view_zoom * (1.18**steps)))
            self._view_zoom = new_zoom
            if before is not None and new_zoom > 1.01:
                self._clamp_pan()
                after = self._widget_to_image(event.position())
                if after is not None:
                    self._pan_x += before[0] - after[0]
                    self._pan_y += before[1] - after[1]
            self._clamp_pan()
            self.update()
            self.zoom_changed.emit(self._view_zoom)
            self.view_changed.emit(self._view_zoom, self._pan_x, self._pan_y)
        else:
            self.wheel_scale.emit(steps * 0.015)
