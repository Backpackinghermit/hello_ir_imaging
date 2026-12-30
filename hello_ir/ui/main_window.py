"""Main application window for dual RGB + IR (+ optional VIIL fluorescence) capture and alignment."""

from __future__ import annotations

from datetime import datetime
import json
import os
import sys
from typing import Optional

import numpy as np
from PIL import Image, ImageOps
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QIcon, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from hello_ir.camera import (
    CameraDevice,
    CameraMode,
    CapturePairResult,
    IrFrameSet,
    backend_name,
    discover_cameras,
    pick_default_mode,
    pick_default_pair,
)
from hello_ir.imaging import (
    OVERLAY_MODES,
    AlignmentParams,
    AlignmentPresetStore,
    AlignmentResult,
    IrToneParams,
    apply_channel_swap_array,
    enhance_ir_array,
    render_overlay_array,
    transform_ir_to_rgb,
)
from hello_ir.ui.canvas import ImageCanvas
from hello_ir.ui.channel_patch import ChannelPatchPanel
from hello_ir.ui.dialogs import OpenImagesDialog
from hello_ir.ui.image_utils import numpy_grey_to_qimage, numpy_rgb_to_qimage
from hello_ir.ui.theme import DARK_STYLESHEET
from hello_ir.ui.workers import AutoAlignWorker, CaptureWorker, LiveStreamWorker


def _find_icon_path() -> Optional[str]:
    here = os.path.dirname(os.path.abspath(__file__))
    candidates: list[str] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(os.path.join(meipass, "icon.png"))
    candidates.extend(
        [
            os.path.join(here, "..", "..", "icon.png"),
            os.path.join(os.getcwd(), "icon.png"),
        ]
    )
    for path in candidates:
        norm = os.path.normpath(path)
        if os.path.isfile(norm):
            return norm
    return None


def _make_card(title: str) -> tuple[QFrame, QVBoxLayout]:
    """Create a dark styled sidebar card with a crisp, non-overlapping title header."""
    card = QFrame()
    card.setProperty("card", True)
    layout = QVBoxLayout(card)
    layout.setContentsMargins(12, 10, 12, 12)
    layout.setSpacing(8)

    header = QLabel(title)
    header.setProperty("cardTitle", True)
    layout.addWidget(header)
    return card, layout


class DualCameraWindow(QMainWindow):
    """Main application window for RGB + IR Reflection (+ optional VIIL fluorescence) imaging."""

    def __init__(self, auto_discover: bool = True) -> None:
        super().__init__()
        self.setWindowTitle("Hello IR Imaging — Dual Vis/NIR Capture & Alignment")
        self.resize(1340, 790)

        icon_path = _find_icon_path()
        if icon_path is not None:
            self.setWindowIcon(QIcon(icon_path))

        self.cameras: list[CameraDevice] = []
        self.preset_store = AlignmentPresetStore()

        # Source & cached NumPy buffers
        self.rgb_image: Optional[Image.Image] = None
        self.ir_image: Optional[Image.Image] = None
        self.viil_image: Optional[Image.Image] = None
        self._rgb_u8: Optional[np.ndarray] = None

        self._aligned_ir_raw: Optional[Image.Image] = None
        self._aligned_ir_raw_u8: Optional[np.ndarray] = None
        self._aligned_ir_u8: Optional[np.ndarray] = None

        self._aligned_viil_raw: Optional[Image.Image] = None
        self._aligned_viil_raw_u8: Optional[np.ndarray] = None
        self._aligned_viil_u8: Optional[np.ndarray] = None

        self._overlay_u8: Optional[np.ndarray] = None
        self._channel_swap_u8: Optional[np.ndarray] = None
        self._channel_swap_dirty: bool = True

        self.ir_frame_set: Optional[IrFrameSet] = None
        self.align_params = AlignmentParams()
        self.viil_align_params = AlignmentParams()
        self.ir_tone = IrToneParams()
        self.viil_tone = IrToneParams()

        # Workers
        self.capture_worker: Optional[CaptureWorker] = None
        self.align_worker: Optional[AutoAlignWorker] = None
        self._align_target_layer: str = "ir"
        self.rgb_stream_worker: Optional[LiveStreamWorker] = None
        self.ir_stream_worker: Optional[LiveStreamWorker] = None
        self.last_save_dir = os.path.expanduser("~")
        self._syncing_views = False

        self._build_ui()
        self._setup_shortcuts()
        if auto_discover:
            self.refresh_cameras()

    # ------------------------------------------------------------------ Helpers for active layer

    def is_viil_enabled(self) -> bool:
        return self.viil_mode_cb.isChecked()

    def _active_layer_is_viil(self) -> bool:
        return self.is_viil_enabled() and self.active_layer_combo.currentIndex() == 1

    def _current_align_params(self) -> AlignmentParams:
        if self._active_layer_is_viil() and not self.link_viil_align_cb.isChecked():
            return self.viil_align_params
        return self.align_params

    def _set_current_align_params(self, params: AlignmentParams) -> None:
        clamped = params.clamped()
        if self._active_layer_is_viil() and not self.link_viil_align_cb.isChecked():
            self.viil_align_params = clamped
        else:
            self.align_params = clamped
            if self.link_viil_align_cb.isChecked():
                self.viil_align_params = clamped.copy()

    def _current_tone(self) -> IrToneParams:
        return self.viil_tone if self._active_layer_is_viil() else self.ir_tone

    # ------------------------------------------------------------------ UI construction

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(10, 10, 10, 8)
        root_layout.setSpacing(8)

        # Top toolbar
        cam_bar = QHBoxLayout()
        cam_bar.setSpacing(6)
        root_layout.addLayout(cam_bar)

        self.rgb_combo = QComboBox()
        self.rgb_combo.currentIndexChanged.connect(self._on_rgb_camera_changed)
        self.rgb_mode_combo = QComboBox()
        self.rgb_mode_combo.currentIndexChanged.connect(self._on_stream_setting_changed)

        self.ir_combo = QComboBox()
        self.ir_combo.currentIndexChanged.connect(self._on_ir_camera_changed)
        self.ir_mode_combo = QComboBox()
        self.ir_mode_combo.currentIndexChanged.connect(self._on_stream_setting_changed)

        self.refresh_btn = QPushButton("Refresh")
        self.refresh_btn.setToolTip("Rescan connected RGB and IR cameras")
        self.refresh_btn.clicked.connect(self.refresh_cameras)

        self.viil_mode_cb = QCheckBox("VIIL")
        self.viil_mode_cb.setChecked(True)
        self.viil_mode_cb.setToolTip(
            "Visible-Induced IR Luminescence (VIIL) mode (on by default — uncheck to disable):\n"
            "Splits strobed IR frames into IR Reflection (brighter, emitter ON) "
            "and VIIL fluorescence (darker, emitter OFF)."
        )
        self.viil_mode_cb.toggled.connect(self._on_viil_mode_toggled)

        self.live_mode_combo = QComboBox()
        self.live_mode_combo.addItems(["All Live", "RGB Live", "IR Live"])
        self.live_mode_combo.setToolTip("Choose which camera(s) to preview live")
        self.live_mode_combo.currentIndexChanged.connect(self._on_stream_setting_changed)

        self.live_btn = QPushButton("Live")
        self.live_btn.setCheckable(True)
        self.live_btn.setProperty("accent", "success")
        self.live_btn.clicked.connect(self._toggle_live_stream)

        self.capture_btn = QPushButton("Capture Images")
        self.capture_btn.setProperty("accent", "primary")
        self.capture_btn.setToolTip("Capture RGB + IR (and VIIL when enabled) (F5)")
        self.capture_btn.clicked.connect(self.start_capture)

        self.save_all_btn = QPushButton("Export")
        self.save_all_btn.setToolTip(
            "Export RGB, IR, and any channel swaps checked in the Channel Swap tab (Ctrl+S)"
        )
        self.save_all_btn.clicked.connect(lambda _=False: self.save_all())

        cam_bar.addWidget(QLabel("RGB:"))
        cam_bar.addWidget(self.rgb_combo, 2)
        cam_bar.addWidget(self.rgb_mode_combo, 1)
        cam_bar.addWidget(QLabel("IR:"))
        cam_bar.addWidget(self.ir_combo, 2)
        cam_bar.addWidget(self.ir_mode_combo, 1)
        cam_bar.addWidget(self.refresh_btn)
        cam_bar.addWidget(self.viil_mode_cb)
        cam_bar.addWidget(self.live_mode_combo)
        cam_bar.addWidget(self.live_btn)
        cam_bar.addWidget(self.capture_btn)
        cam_bar.addWidget(self.save_all_btn)

        # Main tab workspace (full width; Overlay/Align tab owns its own right tool sidebar)
        self.tabs = QTabWidget()
        self.tabs.currentChanged.connect(self._on_tab_changed)
        root_layout.addWidget(self.tabs, 1)

        # --- Tab 1: Viewer (landing + live/captured RGB, IR, optional VIIL panes) ---
        self.live_stack = QStackedWidget()
        self.live_landing = QFrame()
        self.live_landing.setStyleSheet(
            "QFrame { background-color: #11141a; border: 1px solid #2a303d; border-radius: 6px; }"
        )
        landing_layout = QVBoxLayout(self.live_landing)
        landing_layout.addStretch(1)

        landing_title = QLabel("Windows Hello Dual Visible + NIR Imaging Studio")
        landing_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        landing_title.setStyleSheet(
            "color: #f1f5f9; font-size: 16px; font-weight: 700; border: none;"
        )
        landing_sub = QLabel(
            "Preview RGB, IR Reflection, and VIIL live, capture images, or open saved images from disk."
        )
        landing_sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        landing_sub.setStyleSheet("color: #94a3b8; font-size: 12px; border: none;")
        landing_layout.addWidget(landing_title)
        landing_layout.addSpacing(4)
        landing_layout.addWidget(landing_sub)
        landing_layout.addSpacing(18)

        landing_btns = QHBoxLayout()
        landing_btns.addStretch(1)
        self.landing_open_cam_btn = QPushButton("Start Live Preview")
        self.landing_open_cam_btn.setProperty("accent", "success")
        self.landing_open_cam_btn.setStyleSheet("padding: 10px 22px; font-size: 13px;")
        self.landing_open_cam_btn.clicked.connect(self.start_live_stream)

        self.landing_capture_btn = QPushButton("Capture Images")
        self.landing_capture_btn.setProperty("accent", "primary")
        self.landing_capture_btn.setStyleSheet("padding: 10px 22px; font-size: 13px;")
        self.landing_capture_btn.clicked.connect(self.start_capture)

        self.landing_load_btn = QPushButton("Load Images...")
        self.landing_load_btn.setStyleSheet("padding: 10px 22px; font-size: 13px;")
        self.landing_load_btn.clicked.connect(self.open_images_dialog)

        landing_btns.addWidget(self.landing_open_cam_btn)
        landing_btns.addSpacing(10)
        landing_btns.addWidget(self.landing_capture_btn)
        landing_btns.addSpacing(10)
        landing_btns.addWidget(self.landing_load_btn)
        landing_btns.addStretch(1)
        landing_layout.addLayout(landing_btns)
        landing_layout.addStretch(1)

        # Viewer active page (canvases + persistent Load Images bar so Open is always accessible)
        self.live_views_container = QWidget()
        live_page_layout = QVBoxLayout(self.live_views_container)
        live_page_layout.setContentsMargins(6, 6, 6, 6)
        live_page_layout.setSpacing(6)

        viewer_bar = QHBoxLayout()
        viewer_bar.setSpacing(8)
        self.viewer_status_lbl = QLabel("")
        self.viewer_status_lbl.setStyleSheet("color: #94a3b8; font-size: 11px;")
        self.viewer_load_btn = QPushButton("Load Images...")
        self.viewer_load_btn.setToolTip("Open RGB + IR (+ optional VIIL) images from disk (Ctrl+O)")
        self.viewer_load_btn.clicked.connect(self.open_images_dialog)
        viewer_bar.addWidget(self.viewer_status_lbl, 1)
        viewer_bar.addWidget(self.viewer_load_btn)
        live_page_layout.addLayout(viewer_bar)

        live_views_layout = QHBoxLayout()
        live_views_layout.setContentsMargins(0, 0, 0, 0)
        live_views_layout.setSpacing(8)
        self.live_rgb_canvas = ImageCanvas("RGB", allow_align_drag=False)
        self.live_ir_canvas = ImageCanvas("IR Reflection", allow_align_drag=False)
        self.live_viil_canvas = ImageCanvas(
            "VIIL (Emitter OFF — waiting for strobe contrast)", allow_align_drag=False
        )
        self.live_viil_canvas.setVisible(True)
        live_views_layout.addWidget(self.live_rgb_canvas, 1)
        live_views_layout.addWidget(self.live_ir_canvas, 1)
        live_views_layout.addWidget(self.live_viil_canvas, 1)
        live_page_layout.addLayout(live_views_layout, 1)

        self.live_stack.addWidget(self.live_landing)
        self.live_stack.addWidget(self.live_views_container)
        self.tabs.addTab(self.live_stack, "Viewer")

        # --- Tab 2: Overlay / Align (canvas + Registration & Overlay sidebar) ---
        self.overlay_tab = QWidget()
        overlay_tab_layout = QHBoxLayout(self.overlay_tab)
        overlay_tab_layout.setContentsMargins(6, 6, 6, 6)
        overlay_tab_layout.setSpacing(10)

        self.overlay_canvas = ImageCanvas(
            "Press 'Capture Images' (F5) or load images from the Viewer tab (Ctrl+O).\n"
            "Drag to shift IR • Scroll to scale • Shift+Scroll to rotate • Ctrl+Scroll to zoom",
            allow_align_drag=True,
        )
        self.overlay_canvas.drag_delta.connect(self._on_canvas_drag)
        self.overlay_canvas.wheel_scale.connect(self._on_canvas_wheel_scale)
        self.overlay_canvas.wheel_rotate.connect(self._on_canvas_wheel_rotate)
        self.overlay_canvas.zoom_changed.connect(self._on_view_zoom_changed)
        self.overlay_canvas.view_changed.connect(self._on_overlay_view_changed)
        self.overlay_canvas.split_ratio_changed.connect(self._on_canvas_split_dragged)
        overlay_tab_layout.addWidget(self.overlay_canvas, 1)

        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setFixedWidth(335)
        right_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        overlay_tab_layout.addWidget(right_scroll)

        right_container = QWidget()
        right_panel = QVBoxLayout(right_container)
        right_panel.setContentsMargins(0, 0, 4, 4)
        right_panel.setSpacing(10)
        right_scroll.setWidget(right_container)

        # 1. Alignment card
        align_card, align_layout = _make_card("IR Registration & Alignment")

        # VIIL layer selector row (shown only when VIIL mode is checked)
        self.viil_layer_row_widget = QWidget()
        viil_layer_layout = QVBoxLayout(self.viil_layer_row_widget)
        viil_layer_layout.setContentsMargins(0, 0, 0, 2)
        viil_layer_layout.setSpacing(6)

        layer_sel_row = QHBoxLayout()
        layer_sel_row.setSpacing(6)
        layer_sel_row.addWidget(QLabel("Active Layer:"))
        self.active_layer_combo = QComboBox()
        self.active_layer_combo.addItems(["IR Reflection", "VIIL Fluorescence"])
        self.active_layer_combo.currentIndexChanged.connect(self._on_active_layer_changed)
        layer_sel_row.addWidget(self.active_layer_combo, 1)
        viil_layer_layout.addLayout(layer_sel_row)

        self.link_viil_align_cb = QCheckBox("Link IR Reflection && VIIL alignment")
        self.link_viil_align_cb.setChecked(True)
        self.link_viil_align_cb.setToolTip(
            "Keep VIIL locked to the same transform as IR Reflection (recommended for strobe captures). "
            "Uncheck to align VIIL independently."
        )
        self.link_viil_align_cb.toggled.connect(self._on_link_viil_toggled)
        viil_layer_layout.addWidget(self.link_viil_align_cb)
        self.viil_layer_row_widget.setVisible(True)
        align_layout.addWidget(self.viil_layer_row_widget)

        align_btns = QHBoxLayout()
        align_btns.setSpacing(6)
        self.auto_align_btn = QPushButton("AutoAlign")
        self.auto_align_btn.setProperty("accent", "primary")
        self.auto_align_btn.setToolTip("Multi-scale + rotation FFT alignment (A)")
        self.auto_align_btn.clicked.connect(self.auto_align)

        self.reset_align_btn = QPushButton("Reset")
        self.reset_align_btn.clicked.connect(self.reset_alignment)

        self.save_preset_btn = QPushButton("Save Preset")
        self.save_preset_btn.setToolTip(
            "Remember current alignment as default for this RGB + IR camera pair"
        )
        self.save_preset_btn.clicked.connect(self.save_alignment_preset)

        align_btns.addWidget(self.auto_align_btn)
        align_btns.addWidget(self.reset_align_btn)
        align_btns.addWidget(self.save_preset_btn)
        align_layout.addLayout(align_btns)

        spin_grid = QGridLayout()
        spin_grid.setSpacing(6)

        self.dx_spin = QDoubleSpinBox()
        self.dx_spin.setRange(-800.0, 800.0)
        self.dx_spin.setDecimals(1)
        self.dx_spin.setSingleStep(1.0)
        self.dx_spin.setSuffix(" px")
        self.dx_spin.valueChanged.connect(self._on_align_spin_changed)

        self.dy_spin = QDoubleSpinBox()
        self.dy_spin.setRange(-800.0, 800.0)
        self.dy_spin.setDecimals(1)
        self.dy_spin.setSingleStep(1.0)
        self.dy_spin.setSuffix(" px")
        self.dy_spin.valueChanged.connect(self._on_align_spin_changed)

        self.scale_spin = QDoubleSpinBox()
        self.scale_spin.setRange(0.20, 3.50)
        self.scale_spin.setDecimals(3)
        self.scale_spin.setSingleStep(0.01)
        self.scale_spin.setValue(1.0)
        self.scale_spin.setSuffix("x")
        self.scale_spin.valueChanged.connect(self._on_align_spin_changed)

        self.angle_spin = QDoubleSpinBox()
        self.angle_spin.setRange(-45.0, 45.0)
        self.angle_spin.setDecimals(1)
        self.angle_spin.setSingleStep(0.5)
        self.angle_spin.setSuffix("°")
        self.angle_spin.valueChanged.connect(self._on_align_spin_changed)

        spin_grid.addWidget(QLabel("dX:"), 0, 0)
        spin_grid.addWidget(self.dx_spin, 0, 1)
        spin_grid.addWidget(QLabel("dY:"), 0, 2)
        spin_grid.addWidget(self.dy_spin, 0, 3)
        spin_grid.addWidget(QLabel("Scale:"), 1, 0)
        spin_grid.addWidget(self.scale_spin, 1, 1)
        spin_grid.addWidget(QLabel("Angle:"), 1, 2)
        spin_grid.addWidget(self.angle_spin, 1, 3)
        align_layout.addLayout(spin_grid)

        self.lock_align_btn = QPushButton("Lock Alignment (Zoom / Pan View)")
        self.lock_align_btn.setCheckable(True)
        self.lock_align_btn.setProperty("accent", "warning")
        self.lock_align_btn.setToolTip(
            "Lock IR alignment so drag pans and scroll zooms (L; double-click resets 1x)"
        )
        self.lock_align_btn.toggled.connect(self._on_lock_toggled)
        align_layout.addWidget(self.lock_align_btn)
        right_panel.addWidget(align_card)

        # 2. Overlay & IR Enhancement card
        overlay_card, overlay_card_layout = _make_card("Overlay & IR Enhancement")
        overlay_form = QFormLayout()
        overlay_form.setSpacing(8)
        overlay_card_layout.addLayout(overlay_form)

        self.overlay_mode_combo = QComboBox()
        self.overlay_mode_combo.addItems(OVERLAY_MODES)
        self.overlay_mode_combo.setCurrentText("IR Red Tint")
        self.overlay_mode_combo.currentIndexChanged.connect(self._on_overlay_controls_changed)

        self.opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.opacity_slider.setRange(0, 100)
        self.opacity_slider.setValue(50)
        self.opacity_slider.valueChanged.connect(self._on_overlay_controls_changed)
        self.opacity_val_lbl = QLabel("50%")
        self.opacity_val_lbl.setFixedWidth(34)
        self.opacity_val_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        op_row = QHBoxLayout()
        op_row.addWidget(self.opacity_slider, 1)
        op_row.addWidget(self.opacity_val_lbl)
        self.opacity_row_lbl = QLabel("IR Opacity:")

        self.ir_auto_levels_cb = QCheckBox("Auto-Levels")
        self.ir_auto_levels_cb.setToolTip(
            "Stretch active IR/VIIL histogram (1%–99% percentiles) to boost faint features"
        )
        self.ir_auto_levels_cb.toggled.connect(self._on_ir_tone_changed)

        self.ir_invert_cb = QCheckBox("Invert")
        self.ir_invert_cb.setToolTip("Invert active IR/VIIL luminance")
        self.ir_invert_cb.toggled.connect(self._on_ir_tone_changed)

        tone_flags = QHBoxLayout()
        tone_flags.addWidget(self.ir_auto_levels_cb)
        tone_flags.addWidget(self.ir_invert_cb)

        self.ir_contrast_slider = QSlider(Qt.Orientation.Horizontal)
        self.ir_contrast_slider.setRange(50, 300)
        self.ir_contrast_slider.setValue(100)
        self.ir_contrast_slider.valueChanged.connect(self._on_ir_tone_changed)
        self.ir_contrast_lbl = QLabel("1.00x")
        self.ir_contrast_lbl.setFixedWidth(36)
        self.ir_contrast_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        contrast_row = QHBoxLayout()
        contrast_row.addWidget(self.ir_contrast_slider, 1)
        contrast_row.addWidget(self.ir_contrast_lbl)

        overlay_form.addRow("Blend Mode:", self.overlay_mode_combo)
        overlay_form.addRow(self.opacity_row_lbl, op_row)
        overlay_form.addRow("Tone:", tone_flags)
        overlay_form.addRow("Contrast:", contrast_row)
        right_panel.addWidget(overlay_card)
        right_panel.addStretch(1)

        self.tabs.addTab(self.overlay_tab, "Overlay / Align")

        # --- Tab 3: Channel Swap (only Channel Swap patch bay + canvas) ---
        swap_widget = QWidget()
        swap_layout = QHBoxLayout(swap_widget)
        swap_layout.setContentsMargins(6, 6, 6, 6)
        swap_layout.setSpacing(8)

        self.channel_patch = ChannelPatchPanel()
        self.channel_patch.mapping_changed.connect(self._on_channel_mapping_changed)
        self.channel_patch.export_selection_changed.connect(self._update_export_button)
        swap_layout.addWidget(self.channel_patch)

        self.channel_swap_canvas = ImageCanvas(
            "Capture or load a pair to preview swapped RGB + IR channels.",
            allow_align_drag=False,
        )
        self.channel_swap_canvas.view_changed.connect(self._on_swap_view_changed)
        swap_layout.addWidget(self.channel_swap_canvas, 1)
        self.tabs.addTab(swap_widget, "Channel Swap")

        self.statusBar().showMessage(f"Ready • Backend: {backend_name()}")

    def _setup_shortcuts(self) -> None:
        QShortcut(QKeySequence("Ctrl+O"), self, activated=self.open_images_dialog)
        QShortcut(QKeySequence("Ctrl+S"), self, activated=self.save_all)
        QShortcut(QKeySequence("F5"), self, activated=self.start_capture)
        QShortcut(QKeySequence("A"), self, activated=self.auto_align)
        QShortcut(QKeySequence("L"), self, activated=self.lock_align_btn.toggle)
        QShortcut(QKeySequence("Left"), self, activated=lambda: self._nudge(-1.0, 0.0))
        QShortcut(QKeySequence("Right"), self, activated=lambda: self._nudge(1.0, 0.0))
        QShortcut(QKeySequence("Up"), self, activated=lambda: self._nudge(0.0, -1.0))
        QShortcut(QKeySequence("Down"), self, activated=lambda: self._nudge(0.0, 1.0))
        QShortcut(QKeySequence("Shift+Left"), self, activated=lambda: self._nudge(-0.25, 0.0))
        QShortcut(QKeySequence("Shift+Right"), self, activated=lambda: self._nudge(0.25, 0.0))
        QShortcut(QKeySequence("Shift+Up"), self, activated=lambda: self._nudge(0.0, -0.25))
        QShortcut(QKeySequence("Shift+Down"), self, activated=lambda: self._nudge(0.0, 0.25))
        QShortcut(QKeySequence("["), self, activated=lambda: self._nudge_angle(-0.5))
        QShortcut(QKeySequence("]"), self, activated=lambda: self._nudge_angle(0.5))

    # ------------------------------------------------------------------ VIIL mode toggle

    def _on_viil_mode_toggled(self, enabled: bool) -> None:
        self.viil_layer_row_widget.setVisible(enabled)
        if not enabled and self.active_layer_combo.currentIndex() != 0:
            self.active_layer_combo.blockSignals(True)
            self.active_layer_combo.setCurrentIndex(0)
            self.active_layer_combo.blockSignals(False)
            self._sync_align_spinboxes()
            self._sync_tone_controls()

        self.channel_patch.set_viil_enabled(enabled)

        # Refresh live stream if running, or refresh static Viewer previews
        if self.live_btn.isChecked():
            self.start_live_stream()
        elif self.rgb_image is not None:
            self._refresh_viewer_static_previews()

        self._render_overlay_view()
        self._update_export_button()

        if enabled:
            self.statusBar().showMessage(
                "VIIL Fluorescence mode enabled — brighter IR = Reflection, darker IR = VIIL"
            )
        else:
            self.statusBar().showMessage("VIIL Fluorescence mode disabled (RGB + IR only)")

    def _on_active_layer_changed(self) -> None:
        self._sync_align_spinboxes()
        self._sync_tone_controls()
        self._render_overlay_view()

    def _on_link_viil_toggled(self, linked: bool) -> None:
        if linked:
            self.viil_align_params = self.align_params.copy()
            self._sync_align_spinboxes()
            self._recompute_aligned_viil()

    # ------------------------------------------------------------------ Camera discovery & streaming

    def _current_camera_pair_key(self) -> Optional[str]:
        rgb_cam: Optional[CameraDevice] = self.rgb_combo.currentData()
        ir_cam: Optional[CameraDevice] = self.ir_combo.currentData()
        if not rgb_cam or not ir_cam:
            return None
        rgb_id = rgb_cam.bus_info or rgb_cam.name
        ir_id = ir_cam.bus_info or ir_cam.name
        return f"{rgb_id}::{ir_id}"

    def refresh_cameras(self) -> None:
        self.cameras = discover_cameras()
        self.rgb_combo.blockSignals(True)
        self.ir_combo.blockSignals(True)
        self.rgb_combo.clear()
        self.ir_combo.clear()

        for cam in self.cameras:
            self.rgb_combo.addItem(cam.label, cam)
            self.ir_combo.addItem(cam.label, cam)

        rgb_default, ir_default = pick_default_pair(self.cameras)
        if rgb_default is not None:
            self.rgb_combo.setCurrentIndex(self.cameras.index(rgb_default))
        if ir_default is not None:
            self.ir_combo.setCurrentIndex(self.cameras.index(ir_default))

        self.rgb_combo.blockSignals(False)
        self.ir_combo.blockSignals(False)
        self._on_rgb_camera_changed()
        self._on_ir_camera_changed()

        self.statusBar().showMessage(
            f"Found {len(self.cameras)} camera(s) • Backend: {backend_name()}"
        )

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

    def _on_ir_camera_changed(self) -> None:
        self.ir_mode_combo.blockSignals(True)
        self._populate_modes(self.ir_combo, self.ir_mode_combo)
        self.ir_mode_combo.blockSignals(False)
        if self.live_btn.isChecked():
            self.start_live_stream()

    def _on_stream_setting_changed(self) -> None:
        if self.live_btn.isChecked():
            self.start_live_stream()

    def _toggle_live_stream(self, checked: bool) -> None:
        if checked:
            self.start_live_stream()
        else:
            self.stop_live_stream()
            self.statusBar().showMessage("Live preview stopped")

    def start_live_stream(self) -> None:
        self.stop_live_stream()
        mode_choice = self.live_mode_combo.currentText()
        rgb_cam: Optional[CameraDevice] = self.rgb_combo.currentData()
        rgb_mode: Optional[CameraMode] = self.rgb_mode_combo.currentData()
        ir_cam: Optional[CameraDevice] = self.ir_combo.currentData()
        ir_mode: Optional[CameraMode] = self.ir_mode_combo.currentData()

        want_rgb = mode_choice in ("All Live", "RGB Live")
        want_ir = mode_choice in ("All Live", "IR Live")
        want_viil = want_ir and self.is_viil_enabled()

        if want_rgb and (not rgb_cam or not rgb_mode):
            self.live_btn.setChecked(False)
            QMessageBox.warning(self, "No RGB Camera", "Select an RGB camera first.")
            return
        if want_ir and (not ir_cam or not ir_mode):
            self.live_btn.setChecked(False)
            QMessageBox.warning(self, "No IR Camera", "Select an IR camera first.")
            return

        same_device = (
            want_rgb
            and want_ir
            and rgb_cam is not None
            and ir_cam is not None
            and rgb_cam.device == ir_cam.device
        )

        self.live_rgb_canvas.setVisible(want_rgb)
        self.live_ir_canvas.setVisible(want_ir)
        self.live_viil_canvas.setVisible(want_viil)
        self.live_rgb_canvas.clear_image()
        self.live_ir_canvas.clear_image()
        self.live_viil_canvas.clear_image()
        self.live_rgb_canvas.set_badge("")
        self.live_ir_canvas.set_badge("")
        self.live_viil_canvas.set_badge("")

        self.live_btn.setChecked(True)
        self.live_btn.setText("Stop Live")
        self.tabs.setCurrentWidget(self.live_stack)
        self.live_stack.setCurrentWidget(self.live_views_container)
        if want_rgb and want_ir and want_viil:
            status_text = "Live Preview — RGB • IR Reflection • VIIL Fluorescence"
        elif want_rgb and want_ir:
            status_text = "Live Preview — RGB • IR"
        elif want_ir and want_viil:
            status_text = "Live Preview — IR Reflection • VIIL Fluorescence"
        else:
            status_text = f"Live Preview — {mode_choice}"
        self.viewer_status_lbl.setText(status_text)

        if want_rgb and rgb_cam and rgb_mode:
            self.live_rgb_canvas.set_placeholder(f"Starting RGB ({rgb_cam.device})...")
            self.rgb_stream_worker = LiveStreamWorker(
                rgb_cam.device, rgb_mode, as_grey=False, parent=self
            )
            self.rgb_stream_worker.frame_ready.connect(self._on_live_rgb_frame)
            self.rgb_stream_worker.failed.connect(lambda m: self._on_stream_failed("RGB", m))
            self.rgb_stream_worker.start()

        if want_ir and ir_cam and ir_mode:
            if same_device:
                self.live_ir_canvas.set_placeholder("Select a separate IR camera device")
                if want_viil:
                    self.live_viil_canvas.set_placeholder("Select a separate IR camera device")
            else:
                self.live_ir_canvas.set_placeholder(f"Starting IR ({ir_cam.device})...")
                if want_viil:
                    self.live_viil_canvas.set_placeholder(
                        "VIIL (waiting for darker strobe frames...)"
                    )
                self.ir_stream_worker = LiveStreamWorker(
                    ir_cam.device,
                    ir_mode,
                    as_grey=True,
                    split_strobe=want_viil,
                    parent=self,
                )
                self.ir_stream_worker.frame_ready.connect(self._on_live_ir_frame)
                if want_viil:
                    self.ir_stream_worker.viil_frame_ready.connect(self._on_live_viil_frame)
                self.ir_stream_worker.failed.connect(lambda m: self._on_stream_failed("IR", m))
                self.ir_stream_worker.start()

        self.statusBar().showMessage(f"Live preview active ({mode_choice})")

    def _on_live_rgb_frame(self, qimg, fps: float) -> None:
        self.live_rgb_canvas.set_qimage(qimg)
        badge = f"RGB {qimg.width()}x{qimg.height()}"
        if fps > 0.5:
            badge += f" • {fps:.1f} fps"
        self.live_rgb_canvas.set_badge(badge)

    def _on_live_ir_frame(self, qimg, fps: float) -> None:
        self.live_ir_canvas.set_qimage(qimg)
        label = "IR Reflection" if self.is_viil_enabled() else "IR"
        badge = f"{label} {qimg.width()}x{qimg.height()}"
        if fps > 0.5:
            badge += f" • {fps:.1f} fps"
        self.live_ir_canvas.set_badge(badge)

    def _on_live_viil_frame(self, qimg, fps: float) -> None:
        self.live_viil_canvas.set_qimage(qimg)
        badge = f"VIIL {qimg.width()}x{qimg.height()}"
        if fps > 0.5:
            badge += f" • {fps:.1f} fps"
        self.live_viil_canvas.set_badge(badge)

    def stop_live_stream(self) -> None:
        for attr in ("rgb_stream_worker", "ir_stream_worker"):
            worker: Optional[LiveStreamWorker] = getattr(self, attr)
            if worker is not None:
                worker.stop()
                worker.wait(2500)
                setattr(self, attr, None)
        self.live_btn.setChecked(False)
        self.live_btn.setText("Live")
        if self.rgb_image is not None and self.ir_image is not None:
            self._refresh_viewer_static_previews()
        else:
            self.live_stack.setCurrentWidget(self.live_landing)

    def _on_stream_failed(self, tag: str, msg: str) -> None:
        self.stop_live_stream()
        self.statusBar().showMessage(f"{tag} live preview error")
        QMessageBox.warning(self, f"{tag} Livestream Error", msg)

    def _refresh_viewer_static_previews(self) -> None:
        """Show the captured/loaded RGB, IR Reflection, and (when enabled) VIIL images in Viewer."""
        if self.rgb_image is None or self.ir_image is None:
            self.live_stack.setCurrentWidget(self.live_landing)
            return

        show_viil = self.is_viil_enabled()
        self.live_rgb_canvas.setVisible(True)
        self.live_ir_canvas.setVisible(True)
        self.live_viil_canvas.setVisible(show_viil)

        rgb_arr = np.asarray(self.rgb_image, dtype=np.uint8)
        ir_arr = np.asarray(self.ir_image, dtype=np.uint8)
        self.live_rgb_canvas.set_qimage(numpy_rgb_to_qimage(rgb_arr))
        self.live_rgb_canvas.set_badge(f"RGB {self.rgb_image.size[0]}x{self.rgb_image.size[1]}")

        self.live_ir_canvas.set_qimage(numpy_grey_to_qimage(ir_arr))
        ir_label = "IR Reflection" if show_viil else "IR"
        self.live_ir_canvas.set_badge(
            f"{ir_label} {self.ir_image.size[0]}x{self.ir_image.size[1]} • mean {ir_arr.mean():.1f}"
        )

        if show_viil:
            if self.viil_image is not None:
                viil_arr = np.asarray(self.viil_image, dtype=np.uint8)
                self.live_viil_canvas.set_qimage(numpy_grey_to_qimage(viil_arr))
                self.live_viil_canvas.set_badge(
                    f"VIIL {self.viil_image.size[0]}x{self.viil_image.size[1]} • mean {viil_arr.mean():.1f}"
                )
            else:
                self.live_viil_canvas.clear_image()
                self.live_viil_canvas.set_badge("VIIL")
                self.live_viil_canvas.set_placeholder(
                    "No VIIL image loaded.\nCapture with a strobing IR camera or load a VIIL image."
                )

        if show_viil and self.viil_image is not None:
            self.viewer_status_lbl.setText("Source Images — RGB • IR Reflection • VIIL Fluorescence")
        elif show_viil:
            self.viewer_status_lbl.setText("Source Images — RGB • IR Reflection (no VIIL frame)")
        else:
            self.viewer_status_lbl.setText("Source Images — RGB • IR")
        self.live_stack.setCurrentWidget(self.live_views_container)

    # ------------------------------------------------------------------ Capture

    def start_capture(self) -> None:
        if self.capture_worker is not None and self.capture_worker.isRunning():
            return
        rgb_cam: Optional[CameraDevice] = self.rgb_combo.currentData()
        ir_cam: Optional[CameraDevice] = self.ir_combo.currentData()
        rgb_mode: Optional[CameraMode] = self.rgb_mode_combo.currentData()
        ir_mode: Optional[CameraMode] = self.ir_mode_combo.currentData()

        if not rgb_cam or not ir_cam or not rgb_mode or not ir_mode:
            QMessageBox.warning(self, "No Camera", "Select both an RGB and an IR camera.")
            return

        self.stop_live_stream()
        self.capture_btn.setEnabled(False)
        self.live_btn.setEnabled(False)
        self.statusBar().showMessage(
            "Capturing RGB + IR Reflection + VIIL..."
            if self.is_viil_enabled()
            else "Capturing RGB + IR pair..."
        )

        self.capture_worker = CaptureWorker(
            rgb_cam.device,
            rgb_mode,
            ir_cam.device,
            ir_mode,
            simultaneous=True,
            parent=self,
        )
        self.capture_worker.finished_capture.connect(self._on_capture_done)
        self.capture_worker.failed.connect(self._on_capture_failed)
        self.capture_worker.start()

    def _on_capture_done(self, result: CapturePairResult) -> None:
        self.capture_btn.setEnabled(True)
        self.live_btn.setEnabled(True)

        self.ir_frame_set = result.ir_frames

        pair_key = self._current_camera_pair_key()
        if pair_key:
            preset = self.preset_store.get(pair_key)
            if preset is not None and self.rgb_image is None:
                self.align_params = preset.copy()
                self.viil_align_params = preset.copy()
                self._sync_align_spinboxes()

        self._set_image_set(
            result.rgb,
            result.ir_frames.ir_reflection,
            result.ir_frames.viil,
        )
        self.tabs.setCurrentWidget(self.overlay_tab)

        if self.is_viil_enabled():
            if result.ir_frames.has_strobe_pair and result.ir_frames.viil is not None:
                hi_m = max(result.ir_frames.means)
                lo_m = min(result.ir_frames.means)
                self.statusBar().showMessage(
                    f"Captured RGB + IR Reflection (mean {hi_m:.1f}) + VIIL (mean {lo_m:.1f})"
                )
            else:
                self.statusBar().showMessage(
                    f"Captured RGB + IR (low strobe delta {result.ir_frames.strobe_delta:.1f}; "
                    f"darkest frame assigned to VIIL)"
                )
        else:
            self.statusBar().showMessage(
                f"Captured RGB {result.rgb.size[0]}x{result.rgb.size[1]} + "
                f"IR {result.ir_frames.ir_reflection.size[0]}x{result.ir_frames.ir_reflection.size[1]}"
            )

    def _on_capture_failed(self, msg: str) -> None:
        self.capture_btn.setEnabled(True)
        self.live_btn.setEnabled(True)
        self.statusBar().showMessage("Capture failed")
        QMessageBox.critical(self, "Capture Error", msg)

    # ------------------------------------------------------------------ Image pipeline & lazy rendering

    def _set_image_set(
        self,
        rgb_img: Image.Image,
        ir_img: Image.Image,
        viil_img: Optional[Image.Image] = None,
    ) -> None:
        self.rgb_image = rgb_img if rgb_img.mode == "RGB" else rgb_img.convert("RGB")
        self.ir_image = ir_img if ir_img.mode == "L" else ir_img.convert("L")
        self.viil_image = (
            (viil_img if viil_img.mode == "L" else viil_img.convert("L"))
            if viil_img is not None
            else None
        )
        self._rgb_u8 = np.asarray(self.rgb_image, dtype=np.uint8)
        self._refresh_viewer_static_previews()
        self._recompute_aligned_ir()
        self._recompute_aligned_viil()
        self._update_export_button()

    def _recompute_aligned_ir(self) -> None:
        if self.rgb_image is None or self.ir_image is None:
            return
        self._aligned_ir_raw = transform_ir_to_rgb(
            self.ir_image, self.rgb_image.size, self.align_params
        )
        self._aligned_ir_raw_u8 = np.asarray(self._aligned_ir_raw, dtype=np.uint8)
        self._recompute_enhanced_ir()

    def _recompute_enhanced_ir(self) -> None:
        if self._aligned_ir_raw_u8 is None:
            return
        self._aligned_ir_u8 = enhance_ir_array(self._aligned_ir_raw_u8, self.ir_tone)
        self._channel_swap_dirty = True
        if not self._active_layer_is_viil():
            self._render_overlay_view()
        if self.tabs.currentIndex() == 2:
            self._render_channel_swap_view()

    def _recompute_aligned_viil(self) -> None:
        if self.rgb_image is None:
            return
        if self.viil_image is None:
            self._aligned_viil_raw = None
            self._aligned_viil_raw_u8 = None
            self._aligned_viil_u8 = None
            self._channel_swap_dirty = True
            if self._active_layer_is_viil():
                self._render_overlay_view()
            if self.tabs.currentIndex() == 2:
                self._render_channel_swap_view()
            return

        params = (
            self.align_params if self.link_viil_align_cb.isChecked() else self.viil_align_params
        )
        self._aligned_viil_raw = transform_ir_to_rgb(
            self.viil_image, self.rgb_image.size, params
        )
        self._aligned_viil_raw_u8 = np.asarray(self._aligned_viil_raw, dtype=np.uint8)
        self._recompute_enhanced_viil()

    def _recompute_enhanced_viil(self) -> None:
        if self._aligned_viil_raw_u8 is None:
            return
        self._aligned_viil_u8 = enhance_ir_array(self._aligned_viil_raw_u8, self.viil_tone)
        self._channel_swap_dirty = True
        if self._active_layer_is_viil():
            self._render_overlay_view()
        if self.tabs.currentIndex() == 2:
            self._render_channel_swap_view()

    def _render_overlay_view(self) -> None:
        if self._rgb_u8 is None:
            return
        use_viil = self._active_layer_is_viil()
        band_u8 = self._aligned_viil_u8 if use_viil else self._aligned_ir_u8

        if band_u8 is None:
            if use_viil:
                self.overlay_canvas.clear_image()
                self.overlay_canvas.set_badge("VIIL")
                self.overlay_canvas.set_placeholder(
                    "No VIIL fluorescence image available.\n"
                    "Capture from a strobing IR camera or load a VIIL image in Viewer."
                )
            return

        mode = self.overlay_mode_combo.currentText()
        opacity = self.opacity_slider.value() / 100.0
        self._overlay_u8 = render_overlay_array(
            self._rgb_u8,
            band_u8,
            mode=mode,
            opacity=opacity,
            split_ratio=opacity,
            draw_split_line=False,
        )
        self.overlay_canvas.set_split_mode(mode == "Split Comparison", opacity)
        self.overlay_canvas.set_badge("VIIL Fluorescence" if use_viil else "")
        self.overlay_canvas.set_qimage(numpy_rgb_to_qimage(self._overlay_u8))

    def _render_channel_swap_view(self) -> None:
        if self._rgb_u8 is None or self._aligned_ir_u8 is None:
            return
        viil_band = self._aligned_viil_u8 if self.is_viil_enabled() else None
        self._channel_swap_u8 = apply_channel_swap_array(
            self._rgb_u8,
            self._aligned_ir_u8,
            self.channel_patch.mapping(),
            viil_u8=viil_band,
        )
        self._channel_swap_dirty = False
        self.channel_swap_canvas.set_qimage(numpy_rgb_to_qimage(self._channel_swap_u8))

    def _on_tab_changed(self, index: int) -> None:
        if index == 2 and self._channel_swap_dirty:
            self._render_channel_swap_view()

    def _on_channel_mapping_changed(self) -> None:
        self._channel_swap_dirty = True
        if self.tabs.currentIndex() == 2:
            self._render_channel_swap_view()

    def _on_overlay_controls_changed(self) -> None:
        mode = self.overlay_mode_combo.currentText()
        val = self.opacity_slider.value()
        self.opacity_val_lbl.setText(f"{val}%")
        self.opacity_row_lbl.setText("Split Pos:" if mode == "Split Comparison" else "IR Opacity:")
        self._render_overlay_view()

    def _on_canvas_split_dragged(self, ratio: float) -> None:
        val = int(round(ratio * 100))
        if self.opacity_slider.value() != val:
            self.opacity_slider.blockSignals(True)
            self.opacity_slider.setValue(val)
            self.opacity_slider.blockSignals(False)
            self.opacity_val_lbl.setText(f"{val}%")
        self._render_overlay_view()

    def _sync_tone_controls(self) -> None:
        tone = self._current_tone()
        for w in (self.ir_auto_levels_cb, self.ir_invert_cb, self.ir_contrast_slider):
            w.blockSignals(True)
        self.ir_auto_levels_cb.setChecked(tone.auto_levels)
        self.ir_invert_cb.setChecked(tone.invert)
        self.ir_contrast_slider.setValue(int(round(tone.contrast * 100)))
        self.ir_contrast_lbl.setText(f"{tone.contrast:.2f}x")
        for w in (self.ir_auto_levels_cb, self.ir_invert_cb, self.ir_contrast_slider):
            w.blockSignals(False)

    def _on_ir_tone_changed(self) -> None:
        tone = self._current_tone()
        tone.auto_levels = self.ir_auto_levels_cb.isChecked()
        tone.invert = self.ir_invert_cb.isChecked()
        tone.contrast = self.ir_contrast_slider.value() / 100.0
        self.ir_contrast_lbl.setText(f"{tone.contrast:.2f}x")
        if self._active_layer_is_viil():
            self._recompute_enhanced_viil()
        else:
            self._recompute_enhanced_ir()

    # ------------------------------------------------------------------ Alignment controls

    def _sync_align_spinboxes(self) -> None:
        params = self._current_align_params()
        for w in (self.dx_spin, self.dy_spin, self.scale_spin, self.angle_spin):
            w.blockSignals(True)
        self.dx_spin.setValue(params.dx)
        self.dy_spin.setValue(params.dy)
        self.scale_spin.setValue(params.scale)
        self.angle_spin.setValue(params.angle_deg)
        for w in (self.dx_spin, self.dy_spin, self.scale_spin, self.angle_spin):
            w.blockSignals(False)

    def _recompute_active_alignment(self) -> None:
        if self._active_layer_is_viil() and not self.link_viil_align_cb.isChecked():
            self._recompute_aligned_viil()
        else:
            self._recompute_aligned_ir()
            if self.viil_image is not None and self.link_viil_align_cb.isChecked():
                self._recompute_aligned_viil()

    def _on_align_spin_changed(self) -> None:
        self._set_current_align_params(
            AlignmentParams(
                dx=self.dx_spin.value(),
                dy=self.dy_spin.value(),
                scale=self.scale_spin.value(),
                angle_deg=self.angle_spin.value(),
            )
        )
        self._recompute_active_alignment()

    def _on_canvas_drag(self, dx: float, dy: float) -> None:
        params = self._current_align_params().copy()
        params.dx += dx
        params.dy += dy
        self._set_current_align_params(params)
        self._sync_align_spinboxes()
        self._recompute_active_alignment()

    def _on_canvas_wheel_scale(self, delta_scale: float) -> None:
        params = self._current_align_params().copy()
        params.scale += delta_scale
        self._set_current_align_params(params)
        self._sync_align_spinboxes()
        self._recompute_active_alignment()

    def _on_canvas_wheel_rotate(self, delta_deg: float) -> None:
        params = self._current_align_params().copy()
        params.angle_deg += delta_deg
        self._set_current_align_params(params)
        self._sync_align_spinboxes()
        self._recompute_active_alignment()

    def _nudge(self, dx: float, dy: float) -> None:
        if self.rgb_image is None or self.lock_align_btn.isChecked():
            return
        self._on_canvas_drag(dx, dy)

    def _nudge_angle(self, delta_deg: float) -> None:
        if self.rgb_image is None or self.lock_align_btn.isChecked():
            return
        self._on_canvas_wheel_rotate(delta_deg)

    def _on_lock_toggled(self, locked: bool) -> None:
        self.overlay_canvas.set_locked(locked)
        for w in (
            self.auto_align_btn,
            self.reset_align_btn,
            self.dx_spin,
            self.dy_spin,
            self.scale_spin,
            self.angle_spin,
        ):
            w.setEnabled(not locked)
        if locked:
            self.lock_align_btn.setText("Unlock Alignment")
            self.statusBar().showMessage(
                "Alignment locked — scroll to zoom, drag to pan, double-click to reset 1x"
            )
        else:
            self.lock_align_btn.setText("Lock Alignment (Zoom / Pan View)")
            self.statusBar().showMessage(
                "Alignment unlocked — drag to shift, scroll to scale, Shift+scroll to rotate"
            )

    def _on_view_zoom_changed(self, zoom: float) -> None:
        self.statusBar().showMessage(f"Viewport zoom: {zoom:.2f}x (double-click to reset)")

    def _on_overlay_view_changed(self, zoom: float, pan_x: float, pan_y: float) -> None:
        if self._syncing_views:
            return
        self._syncing_views = True
        self.channel_swap_canvas.set_view_state(zoom, pan_x, pan_y)
        self._syncing_views = False

    def _on_swap_view_changed(self, zoom: float, pan_x: float, pan_y: float) -> None:
        if self._syncing_views:
            return
        self._syncing_views = True
        self.overlay_canvas.set_view_state(zoom, pan_x, pan_y)
        self._syncing_views = False

    def auto_align(self) -> None:
        if self.rgb_image is None or self.ir_image is None or self.lock_align_btn.isChecked():
            return
        if self.align_worker is not None and self.align_worker.isRunning():
            return

        if (
            self._active_layer_is_viil()
            and not self.link_viil_align_cb.isChecked()
            and self.viil_image is not None
        ):
            target_img = self.viil_image
            start_params = self.viil_align_params
            self._align_target_layer = "viil"
        else:
            target_img = self.ir_image
            start_params = self.align_params
            self._align_target_layer = "ir"

        self.auto_align_btn.setEnabled(False)
        self.auto_align_btn.setText("Aligning...")
        self.statusBar().showMessage("Running multi-scale + rotation FFT alignment...")

        self.align_worker = AutoAlignWorker(
            self.rgb_image,
            target_img,
            start_params,
            estimate_rotation=True,
            parent=self,
        )
        self.align_worker.finished_align.connect(self._on_auto_align_done)
        self.align_worker.failed.connect(self._on_auto_align_failed)
        self.align_worker.start()

    def _on_auto_align_done(self, result: AlignmentResult) -> None:
        self.auto_align_btn.setEnabled(not self.lock_align_btn.isChecked())
        self.auto_align_btn.setText("AutoAlign")
        new_params = result.to_params()
        if self._align_target_layer == "viil":
            self.viil_align_params = new_params
            self._recompute_aligned_viil()
        else:
            self.align_params = new_params
            if self.link_viil_align_cb.isChecked():
                self.viil_align_params = new_params.copy()
            self._recompute_aligned_ir()
            if self.viil_image is not None and self.link_viil_align_cb.isChecked():
                self._recompute_aligned_viil()

        self._sync_align_spinboxes()
        self.statusBar().showMessage(
            f"Auto-aligned: dx={result.dx:.1f}px, dy={result.dy:.1f}px, "
            f"scale={result.scale:.3f}x, angle={result.angle_deg:.1f}° (score {result.score:.2f})"
        )

    def _on_auto_align_failed(self, msg: str) -> None:
        self.auto_align_btn.setEnabled(not self.lock_align_btn.isChecked())
        self.auto_align_btn.setText("AutoAlign")
        self.statusBar().showMessage("AutoAlign failed")
        QMessageBox.warning(self, "AutoAlign Error", msg)

    def reset_alignment(self) -> None:
        self._set_current_align_params(AlignmentParams())
        self._sync_align_spinboxes()
        self._recompute_active_alignment()

    def save_alignment_preset(self) -> None:
        key = self._current_camera_pair_key()
        if not key:
            QMessageBox.information(self, "No Camera Pair", "Select RGB and IR cameras first.")
            return
        if self.preset_store.save(key, self.align_params):
            self.statusBar().showMessage(f"Saved alignment preset for camera pair ({key})")
        else:
            self.statusBar().showMessage("Could not write alignment preset file")

    # ------------------------------------------------------------------ Load & Export

    def open_images_dialog(self) -> None:
        self.stop_live_stream()
        dlg = OpenImagesDialog(
            self.last_save_dir,
            enable_viil=self.is_viil_enabled(),
            parent=self,
        )
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        rgb_path, ir_path = dlg.paths()
        viil_path = dlg.viil_path()
        meta_path = dlg.detected_metadata_path()
        self.last_save_dir = os.path.dirname(rgb_path)
        try:
            self.load_image_pair(
                rgb_path, ir_path, viil_path=viil_path, metadata_path=meta_path
            )
        except Exception as exc:
            QMessageBox.critical(self, "Open Error", f"Failed to load images:\n{exc}")

    def load_image_pair(
        self,
        rgb_path: str,
        ir_path: str,
        viil_path: Optional[str] = None,
        metadata_path: Optional[str] = None,
        max_dim: int = 2400,
    ) -> None:
        self.stop_live_stream()
        downscaled = False
        with Image.open(rgb_path) as im_rgb:
            rgb_img = ImageOps.exif_transpose(im_rgb).convert("RGB")
        if max(rgb_img.size) > max_dim:
            rgb_img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
            downscaled = True

        with Image.open(ir_path) as im_ir:
            ir_img = ImageOps.exif_transpose(im_ir).convert("L")
        if max(ir_img.size) > max_dim:
            ir_img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
            downscaled = True

        viil_img: Optional[Image.Image] = None
        if viil_path and os.path.isfile(viil_path):
            with Image.open(viil_path) as im_viil:
                viil_img = ImageOps.exif_transpose(im_viil).convert("L")
            if max(viil_img.size) > max_dim:
                viil_img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
                downscaled = True

        self.ir_frame_set = None
        self.align_params = AlignmentParams()
        self.viil_align_params = AlignmentParams()

        restored_meta = False
        if metadata_path and os.path.isfile(metadata_path):
            try:
                with open(metadata_path, encoding="utf-8") as f:
                    meta = json.load(f)
                if isinstance(meta.get("alignment"), dict):
                    self.align_params = AlignmentParams.from_dict(meta["alignment"])
                    self.viil_align_params = self.align_params.copy()
                    restored_meta = True
                if isinstance(meta.get("channel_mapping"), list) and len(meta["channel_mapping"]) == 3:
                    self.channel_patch.set_mapping(tuple(meta["channel_mapping"]))
            except (OSError, json.JSONDecodeError, ValueError):
                pass

        self._sync_align_spinboxes()
        self._set_image_set(rgb_img, ir_img, viil_img)
        self.tabs.setCurrentWidget(self.overlay_tab)

        notes = []
        if viil_img is not None:
            notes.append(f"VIIL {viil_img.size[0]}x{viil_img.size[1]}")
        if restored_meta:
            notes.append("alignment restored")
        if downscaled:
            notes.append(f"resized to ≤{max_dim}px")
        suffix = f" ({', '.join(notes)})" if notes else ""
        self.statusBar().showMessage(
            f"Loaded RGB {rgb_img.size[0]}x{rgb_img.size[1]} + "
            f"IR {ir_img.size[0]}x{ir_img.size[1]}{suffix}"
        )

    def _update_export_button(self) -> None:
        include_viil = self.is_viil_enabled() and self._aligned_viil_u8 is not None
        swaps = self.channel_patch.queued_swaps(include_viil=self.is_viil_enabled())
        base_count = 3 if include_viil else 2
        total = base_count + len(swaps)

        base_desc = "RGB, IR, VIIL" if include_viil else "RGB, IR"
        if swaps or include_viil:
            self.save_all_btn.setText(f"Export ({total})")
        else:
            self.save_all_btn.setText("Export")

        if swaps:
            tags = ", ".join(f"{r}-{g}-{b}" for r, g, b in swaps)
            self.save_all_btn.setToolTip(
                f"Export {base_desc}, and {len(swaps)} selected channel swap(s): {tags} (Ctrl+S)"
            )
        else:
            self.save_all_btn.setToolTip(
                f"Export {base_desc}, and any channel swaps checked in the Channel Swap tab (Ctrl+S)"
            )

    def save_all(
        self, _checked: bool = False, *, folder: Optional[str] = None
    ) -> Optional[dict[str, str]]:
        if (
            self.rgb_image is None
            or self.ir_image is None
            or self._rgb_u8 is None
            or self._aligned_ir_u8 is None
        ):
            QMessageBox.information(self, "Nothing to Save", "Capture or open a pair first.")
            return None

        if not isinstance(folder, str) or not folder:
            folder = QFileDialog.getExistingDirectory(
                self, "Select Output Folder", self.last_save_dir
            )
            if not folder:
                return None

        self.last_save_dir = folder
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        prefix = os.path.join(folder, f"capture_{stamp}")

        saved: dict[str, str] = {
            "rgb": f"{prefix}_rgb.png",
            "ir": f"{prefix}_ir.png",
        }
        self.rgb_image.save(saved["rgb"])
        Image.fromarray(self._aligned_ir_u8, mode="L").save(saved["ir"])

        include_viil = self.is_viil_enabled() and self._aligned_viil_u8 is not None
        if include_viil and self._aligned_viil_u8 is not None:
            saved["viil"] = f"{prefix}_viil.png"
            Image.fromarray(self._aligned_viil_u8, mode="L").save(saved["viil"])

        viil_band = self._aligned_viil_u8 if include_viil else None
        for mapping in self.channel_patch.queued_swaps(include_viil=self.is_viil_enabled()):
            tag = f"{mapping[0]}-{mapping[1]}-{mapping[2]}"
            swap_arr = apply_channel_swap_array(
                self._rgb_u8, self._aligned_ir_u8, mapping, viil_u8=viil_band
            )
            path = f"{prefix}_swap_{tag}.png"
            Image.fromarray(swap_arr, mode="RGB").save(path)
            saved[f"swap_{tag}"] = path

        self.statusBar().showMessage(f"Exported {len(saved)} image(s) to {folder}")
        return saved

    def closeEvent(self, event) -> None:
        self.stop_live_stream()
        for worker in (self.capture_worker, self.align_worker):
            if worker is not None and worker.isRunning():
                worker.wait(3000)
        super().closeEvent(event)


def main() -> int:
    app = QApplication(sys.argv)
    app.setStyleSheet(DARK_STYLESHEET)
    icon_path = _find_icon_path()
    if icon_path is not None:
        app.setWindowIcon(QIcon(icon_path))
    win = DualCameraWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
