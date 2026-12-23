"""Interactive drag-and-drop & preset channel routing patch bay for RGB + IR (+ optional VIIL)."""

from __future__ import annotations

from PyQt6.QtCore import QMimeData, QPoint, QPointF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QDrag, QMouseEvent, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import (
    QCheckBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
)

from hello_ir.imaging.spectral import CHANNEL_PRESETS, VIIL_CHANNEL_PRESETS
from hello_ir.ui.theme import CHANNEL_COLORS


class ChannelSourceChip(QLabel):
    """Draggable square source channel chip (B, G, R, IR, or VIIL)."""

    def __init__(self, channel_name: str) -> None:
        super().__init__(channel_name)
        self.channel_name = channel_name
        color = CHANNEL_COLORS.get(channel_name, "#94a3b8")
        font_sz = 11 if len(channel_name) > 2 else 13
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setFixedSize(42, 42)
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.setToolTip(f"Drag {channel_name} onto an output R/G/B slot")
        self.setStyleSheet(
            f"background-color: {color}; color: #ffffff; font-weight: 700; "
            f"font-size: {font_sz}px; border: 2px solid #e2e8f0; border-radius: 6px;"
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
    """Fixed RGB output box accepting drag-drop (or click-to-cycle) from input bands."""

    channel_changed = pyqtSignal()

    def __init__(self, target_channel: str, default_source: str) -> None:
        super().__init__()
        self.target_channel = target_channel
        self.source_name = default_source
        self._allowed_sources: tuple[str, ...] = ("B", "G", "R", "IR")
        self.setAcceptDrops(True)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setFixedSize(44, 44)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip(
            f"Output {target_channel} channel — drop an input band here or click to cycle"
        )
        target_color = CHANNEL_COLORS.get(target_channel, "#94a3b8")
        self.setText(target_channel)
        self.setStyleSheet(
            f"background-color: #12151b; color: #f8fafc; font-weight: 700; "
            f"font-size: 13px; border: 3px solid {target_color}; border-radius: 6px;"
        )
        self.set_source(default_source, emit=False)

    def set_allowed_sources(self, sources: tuple[str, ...]) -> None:
        self._allowed_sources = sources

    def set_source(self, source_name: str, emit: bool = True) -> None:
        self.source_name = source_name
        if emit:
            self.channel_changed.emit()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            order = self._allowed_sources
            idx = order.index(self.source_name) if self.source_name in order else 0
            self.set_source(order[(idx + 1) % len(order)])
            return
        super().mousePressEvent(event)

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasText() and event.mimeData().text() in self._allowed_sources:
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        name = event.mimeData().text()
        if name in self._allowed_sources:
            self.set_source(name)
            event.acceptProposedAction()


class ChannelPatchPanel(QFrame):
    """Visual patch-bay sidebar with Bezier cables, false-color presets, and export queue."""

    mapping_changed = pyqtSignal()
    export_selection_changed = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self.setFixedWidth(266)
        self.setProperty("card", True)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._viil_enabled: bool = False
        self._queued_swaps: list[tuple[str, str, str]] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 14, 12, 14)
        layout.setSpacing(10)

        in_lbl = QLabel("Input Bands")
        in_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        in_lbl.setStyleSheet("color: #e2e8f0; font-weight: 700; background: transparent;")
        layout.addWidget(in_lbl)

        self.source_widgets: dict[str, ChannelSourceChip] = {}
        in_row = QHBoxLayout()
        in_row.setSpacing(6)
        in_row.addStretch(1)
        for ch_name in ("B", "G", "R", "IR", "VIIL"):
            chip = ChannelSourceChip(ch_name)
            self.source_widgets[ch_name] = chip
            in_row.addWidget(chip)
        in_row.addStretch(1)
        layout.addLayout(in_row)

        # Space for Bezier patch cables
        layout.addSpacing(72)

        # Default to IRFC (IR-R-G) so Channel Swap immediately shows an active swap
        out_b = ChannelTargetSlot("B", "G")
        out_g = ChannelTargetSlot("G", "R")
        out_r = ChannelTargetSlot("R", "IR")
        # Stored in (R, G, B) output order for apply_channel_swap
        self.slots_rgb: list[ChannelTargetSlot] = [out_r, out_g, out_b]

        out_row = QHBoxLayout()
        out_row.setSpacing(10)
        out_row.addStretch(1)
        for slot in (out_b, out_g, out_r):
            slot.channel_changed.connect(self._on_slot_changed)
            out_row.addWidget(slot)
        out_row.addStretch(1)
        layout.addLayout(out_row)

        out_lbl = QLabel("Output RGB Channels")
        out_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        out_lbl.setStyleSheet("color: #e2e8f0; font-weight: 700; background: transparent;")
        layout.addWidget(out_lbl)

        hint_lbl = QLabel("Drag an input band onto an output slot, or click a slot to cycle")
        hint_lbl.setWordWrap(True)
        hint_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hint_lbl.setStyleSheet("color: #94a3b8; font-size: 11px; background: transparent;")
        layout.addWidget(hint_lbl)

        preset_lbl = QLabel("False-Color Presets")
        preset_lbl.setProperty("cardTitle", True)
        layout.addWidget(preset_lbl)

        preset_grid = QGridLayout()
        preset_grid.setSpacing(6)
        for i, (name, mapping) in enumerate(CHANNEL_PRESETS.items()):
            btn = QPushButton(name)
            btn.setToolTip(f"Output R←{mapping[0]}, G←{mapping[1]}, B←{mapping[2]}")
            btn.clicked.connect(lambda _=False, m=mapping: self.set_mapping(m))
            preset_grid.addWidget(btn, i // 2, i % 2)

        self._viil_preset_buttons: list[QPushButton] = []
        base_idx = len(CHANNEL_PRESETS)
        for offset, (name, mapping) in enumerate(VIIL_CHANNEL_PRESETS.items()):
            idx = base_idx + offset
            btn = QPushButton(name)
            btn.setToolTip(f"Output R←{mapping[0]}, G←{mapping[1]}, B←{mapping[2]}")
            btn.clicked.connect(lambda _=False, m=mapping: self.set_mapping(m))
            preset_grid.addWidget(btn, idx // 2, idx % 2)
            self._viil_preset_buttons.append(btn)
        layout.addLayout(preset_grid)

        export_lbl = QLabel("Export Queue")
        export_lbl.setProperty("cardTitle", True)
        layout.addWidget(export_lbl)

        self.include_export_cb = QCheckBox("Include this swap in Export")
        self.include_export_cb.setToolTip(
            "Check to include the current channel mapping when clicking Export"
        )
        self.include_export_cb.toggled.connect(self._on_include_export_toggled)
        layout.addWidget(self.include_export_cb)

        queue_row = QHBoxLayout()
        queue_row.setSpacing(6)
        self.queue_summary_lbl = QLabel("Selected swaps: none")
        self.queue_summary_lbl.setWordWrap(True)
        self.queue_summary_lbl.setStyleSheet(
            "color: #94a3b8; font-size: 11px; background: transparent;"
        )
        self.clear_queue_btn = QPushButton("Clear")
        self.clear_queue_btn.setFixedWidth(54)
        self.clear_queue_btn.setEnabled(False)
        self.clear_queue_btn.clicked.connect(self.clear_queued_swaps)
        queue_row.addWidget(self.queue_summary_lbl, 1)
        queue_row.addWidget(self.clear_queue_btn)
        layout.addLayout(queue_row)

        layout.addStretch(1)
        self.set_viil_enabled(True)

    def set_viil_enabled(self, enabled: bool) -> None:
        """Show or hide the VIIL input band and VIIL false-color presets."""
        self._viil_enabled = enabled
        self.source_widgets["VIIL"].setVisible(enabled)
        for btn in self._viil_preset_buttons:
            btn.setVisible(enabled)

        allowed = ("B", "G", "R", "IR", "VIIL") if enabled else ("B", "G", "R", "IR")
        mapping_dirty = False
        for slot in self.slots_rgb:
            slot.set_allowed_sources(allowed)
            if not enabled and slot.source_name == "VIIL":
                slot.set_source("IR", emit=False)
                mapping_dirty = True

        self._sync_export_checkbox()
        self._refresh_queue_summary()
        self.update()
        if mapping_dirty:
            self.mapping_changed.emit()
        self.export_selection_changed.emit()

    def _on_slot_changed(self) -> None:
        self._sync_export_checkbox()
        self.update()
        self.mapping_changed.emit()

    def set_mapping(self, mapping: tuple[str, str, str]) -> None:
        for slot, src in zip(self.slots_rgb, mapping):
            if src == "VIIL" and not self._viil_enabled:
                src = "IR"
            slot.set_source(src, emit=False)
        self._sync_export_checkbox()
        self.update()
        self.mapping_changed.emit()

    def mapping(self) -> tuple[str, str, str]:
        return (
            self.slots_rgb[0].source_name,
            self.slots_rgb[1].source_name,
            self.slots_rgb[2].source_name,
        )

    def queued_swaps(self, include_viil: bool | None = None) -> list[tuple[str, str, str]]:
        use_viil = self._viil_enabled if include_viil is None else include_viil
        if use_viil:
            return list(self._queued_swaps)
        return [m for m in self._queued_swaps if "VIIL" not in m]

    def clear_queued_swaps(self) -> None:
        if not self._queued_swaps:
            return
        self._queued_swaps.clear()
        self._sync_export_checkbox()
        self._refresh_queue_summary()
        self.export_selection_changed.emit()

    def _sync_export_checkbox(self) -> None:
        current = self.mapping()
        self.include_export_cb.blockSignals(True)
        self.include_export_cb.setChecked(current in self._queued_swaps)
        self.include_export_cb.blockSignals(False)

    def _on_include_export_toggled(self, checked: bool) -> None:
        current = self.mapping()
        if checked:
            if current not in self._queued_swaps:
                self._queued_swaps.append(current)
        else:
            if current in self._queued_swaps:
                self._queued_swaps.remove(current)
        self._refresh_queue_summary()
        self.export_selection_changed.emit()

    def _refresh_queue_summary(self) -> None:
        active = self.queued_swaps()
        if not active:
            self.queue_summary_lbl.setText("Selected swaps: none")
            self.clear_queue_btn.setEnabled(bool(self._queued_swaps))
        else:
            tags = ", ".join(f"{r}-{g}-{b}" for r, g, b in active)
            self.queue_summary_lbl.setText(f"Selected ({len(active)}): {tags}")
            self.clear_queue_btn.setEnabled(True)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        for slot in self.slots_rgb:
            src_widget = self.source_widgets.get(slot.source_name)
            if src_widget is None or not src_widget.isVisible():
                continue
            p0 = QPointF(
                src_widget.mapTo(
                    self, src_widget.rect().center() + QPoint(0, src_widget.height() // 2)
                )
            )
            p1 = QPointF(
                slot.mapTo(
                    self, slot.rect().center() - QPoint(0, slot.height() // 2)
                )
            )
            mid_y = (p0.y() + p1.y()) / 2.0
            path = QPainterPath()
            path.moveTo(p0)
            path.cubicTo(p0.x(), mid_y, p1.x(), mid_y, p1.x(), p1.y())

            color = QColor(CHANNEL_COLORS.get(slot.source_name, "#94a3b8"))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(color, 2.5))
            painter.drawPath(path)

            painter.setBrush(color)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(p0, 3.5, 3.5)
            painter.drawEllipse(p1, 3.5, 3.5)
