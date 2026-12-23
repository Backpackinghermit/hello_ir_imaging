"""Dialogs for IR strobe frame selection (ON / OFF / Subtracted) and opening saved pairs."""

from __future__ import annotations

import os
from typing import Optional

from PIL import Image
from PyQt6.QtCore import QSize, Qt
from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from hello_ir.camera.models import IrFrameSet
from hello_ir.ui.image_utils import pil_to_qpixmap


class IrFramePickerDialog(QDialog):
    """Thumbnail picker for Flash ON, Flash OFF, and Active IR (ON - OFF) frames."""

    def __init__(
        self,
        frame_set: IrFrameSet,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Select IR Frame")
        self.setModal(True)
        self.selected_key: str = "flash_on"
        self.selected_image: Image.Image = frame_set.flash_on
        self.selected_label: str = "Flash ON"

        layout = QVBoxLayout(self)
        hint = QLabel(
            "Choose which IR frame to use (Active IR subtracts ambient room IR from the 850 nm strobe):"
        )
        hint.setWordWrap(True)
        layout.addWidget(hint)

        row = QHBoxLayout()
        row.setSpacing(12)
        layout.addLayout(row)

        options = frame_set.options()
        thumb_w = 280 if len(options) >= 3 else 340
        thumb_h = 200 if len(options) >= 3 else 230

        for key, title, img, mean in options:
            col = QVBoxLayout()
            thumb = pil_to_qpixmap(img).scaled(
                thumb_w,
                thumb_h,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            btn = QPushButton()
            btn.setIcon(QIcon(thumb))
            btn.setIconSize(QSize(thumb.width(), thumb.height()))
            btn.setFixedSize(thumb.width() + 14, thumb.height() + 14)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setStyleSheet(
                "QPushButton { background-color: #11141a; border: 2px solid #334155; padding: 4px; }"
                "QPushButton:hover { border: 2px solid #3b82f6; }"
            )
            btn.clicked.connect(
                lambda _=False, k=key, t=title, im=img: self._choose(k, t, im)
            )

            lbl = QLabel(f"{title}\nmean {mean:.1f}")
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl.setStyleSheet("color: #cbd5e1;")

            col.addWidget(btn)
            col.addWidget(lbl)
            row.addLayout(col)

    def _choose(self, key: str, label: str, img: Image.Image) -> None:
        self.selected_key = key
        self.selected_label = label
        self.selected_image = img
        self.accept()


class OpenImagesDialog(QDialog):
    """Dialog to open an RGB + IR (and optional VIIL) image set from disk with auto-pairing."""

    IMAGE_FILTER = "Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp);;All Files (*)"

    def __init__(
        self,
        start_dir: str,
        enable_viil: bool = False,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.enable_viil = enable_viil
        self.setWindowTitle(
            "Open RGB + IR + VIIL Images" if enable_viil else "Open RGB + IR Images"
        )
        self.setModal(True)
        self.resize(540, 210 if enable_viil else 170)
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
        self.ir_edit.setPlaceholderText("Select an IR reflection image...")
        ir_browse = QPushButton("Browse...")
        ir_browse.clicked.connect(self._browse_ir)
        ir_row = QHBoxLayout()
        ir_row.addWidget(self.ir_edit, 1)
        ir_row.addWidget(ir_browse)
        form.addRow("IR Image:", ir_row)

        self.viil_edit = QLineEdit()
        self.viil_edit.setPlaceholderText("Optional: select a VIIL fluorescence image...")
        viil_browse = QPushButton("Browse...")
        viil_browse.clicked.connect(self._browse_viil)
        viil_row = QHBoxLayout()
        viil_row.addWidget(self.viil_edit, 1)
        viil_row.addWidget(viil_browse)
        if enable_viil:
            form.addRow("VIIL Image:", viil_row)

        self.meta_hint = QLabel("")
        self.meta_hint.setStyleSheet("color: #38bdf8; font-size: 11px;")
        layout.addWidget(self.meta_hint)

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
        self.viil_edit.textChanged.connect(self._validate)

    def _auto_fill_sibling(self, path: str, target_edit: QLineEdit, pairs: tuple[tuple[str, str], ...]) -> None:
        if target_edit.text().strip():
            return
        for src, dst in pairs:
            candidate = path.replace(src, dst)
            if candidate != path and os.path.isfile(candidate):
                target_edit.setText(candidate)
                break

    def _browse_rgb(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select RGB Image", self.last_dir, self.IMAGE_FILTER
        )
        if not path:
            return
        self.last_dir = os.path.dirname(path)
        self.rgb_edit.setText(path)
        self._auto_fill_sibling(path, self.ir_edit, (("_rgb.", "_ir."), ("_RGB.", "_IR."), ("-rgb.", "-ir.")))
        if self.enable_viil:
            self._auto_fill_sibling(
                path, self.viil_edit, (("_rgb.", "_viil."), ("_RGB.", "_VIIL."), ("-rgb.", "-viil."))
            )

    def _browse_ir(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select IR Image", self.last_dir, self.IMAGE_FILTER
        )
        if not path:
            return
        self.last_dir = os.path.dirname(path)
        self.ir_edit.setText(path)
        self._auto_fill_sibling(path, self.rgb_edit, (("_ir.", "_rgb."), ("_IR.", "_RGB."), ("-ir.", "-rgb.")))
        if self.enable_viil:
            self._auto_fill_sibling(
                path, self.viil_edit, (("_ir.", "_viil."), ("_IR.", "_VIIL."), ("-ir.", "-viil."))
            )

    def _browse_viil(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select VIIL Image", self.last_dir, self.IMAGE_FILTER
        )
        if not path:
            return
        self.last_dir = os.path.dirname(path)
        self.viil_edit.setText(path)
        self._auto_fill_sibling(
            path, self.rgb_edit, (("_viil.", "_rgb."), ("_VIIL.", "_RGB."), ("-viil.", "-rgb."))
        )
        self._auto_fill_sibling(
            path, self.ir_edit, (("_viil.", "_ir."), ("_VIIL.", "_IR."), ("-viil.", "-ir."))
        )

    def detected_metadata_path(self) -> Optional[str]:
        rgb_path = self.rgb_edit.text().strip()
        if not rgb_path:
            return None
        for suffix in ("_rgb.png", "_RGB.png", "_rgb.jpg", "_rgb.tif"):
            if rgb_path.endswith(suffix):
                cand = rgb_path[: -len(suffix)] + "_metadata.json"
                if os.path.isfile(cand):
                    return cand
        return None

    def _validate(self) -> None:
        ok = os.path.isfile(self.rgb_edit.text().strip()) and os.path.isfile(
            self.ir_edit.text().strip()
        )
        viil_text = self.viil_edit.text().strip()
        if self.enable_viil and viil_text and not os.path.isfile(viil_text):
            ok = False
        self.ok_btn.setEnabled(ok)
        meta = self.detected_metadata_path()
        if meta:
            self.meta_hint.setText(
                f"Detected session metadata ({os.path.basename(meta)}) — saved alignment will be restored."
            )
        else:
            self.meta_hint.setText("")

    def paths(self) -> tuple[str, str]:
        return self.rgb_edit.text().strip(), self.ir_edit.text().strip()

    def viil_path(self) -> Optional[str]:
        if not self.enable_viil:
            return None
        text = self.viil_edit.text().strip()
        return text if text and os.path.isfile(text) else None
