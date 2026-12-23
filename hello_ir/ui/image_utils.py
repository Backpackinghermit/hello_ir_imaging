"""Fast conversion helpers between NumPy arrays, PIL images, and Qt images."""

from __future__ import annotations

import numpy as np
from PIL import Image
from PyQt6.QtGui import QImage, QPixmap


def numpy_rgb_to_qimage(arr: np.ndarray) -> QImage:
    """Convert a contiguous (H, W, 3) uint8 RGB array to an owned QImage."""
    contig = np.ascontiguousarray(arr, dtype=np.uint8)
    h, w, _ = contig.shape
    return QImage(contig.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()


def numpy_grey_to_qimage(arr: np.ndarray) -> QImage:
    """Convert a contiguous (H, W) uint8 greyscale array to an owned QImage."""
    contig = np.ascontiguousarray(arr, dtype=np.uint8)
    h, w = contig.shape
    return QImage(contig.data, w, h, w, QImage.Format.Format_Grayscale8).copy()


def pil_to_qimage(img: Image.Image) -> QImage:
    """Convert a PIL Image to an owned QImage."""
    if img.mode == "L":
        arr = np.asarray(img, dtype=np.uint8)
        return numpy_grey_to_qimage(arr)
    rgb = img if img.mode == "RGB" else img.convert("RGB")
    arr = np.asarray(rgb, dtype=np.uint8)
    return numpy_rgb_to_qimage(arr)


def pil_to_qpixmap(img: Image.Image) -> QPixmap:
    """Convert a PIL Image to a QPixmap."""
    return QPixmap.fromImage(pil_to_qimage(img))
