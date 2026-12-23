"""Data models for V4L2 cameras, capture modes, and IR strobe frame sets."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from PIL import Image


@dataclass(frozen=True)
class CameraMode:
    """A supported pixel format and resolution for a V4L2 camera."""

    pixfmt: str
    width: int
    height: int

    @property
    def pixfmt_clean(self) -> str:
        return self.pixfmt.strip().upper()

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def label(self) -> str:
        return f"{self.width}x{self.height} ({self.pixfmt_clean})"


@dataclass
class CameraDevice:
    """Metadata and supported modes for a V4L2 capture device."""

    device: str
    name: str
    card: str
    bus_info: str
    is_ir: bool
    modes: list[CameraMode] = field(default_factory=list)

    @property
    def label(self) -> str:
        tag = "IR" if self.is_ir else "RGB"
        if self.device.startswith(("winrt::", "cv2::")):
            return f"[{tag}] {self.name}"
        return f"[{tag}] {self.name} ({self.device})"


@dataclass
class IrFrameSet:
    """Captured IR candidates classified into IR Reflection (brighter) and VIIL (darker)."""

    candidates: list[Image.Image]
    means: list[float]
    flash_on: Image.Image
    flash_off: Optional[Image.Image] = None
    ambient_subtracted: Optional[Image.Image] = None
    has_strobe_pair: bool = False
    strobe_delta: float = 0.0

    @property
    def ir_reflection(self) -> Image.Image:
        """Brighter IR frame (integrated 850 nm emitter ON)."""
        return self.flash_on

    @property
    def viil(self) -> Optional[Image.Image]:
        """Darker IR frame (emitter OFF — captures visible-induced IR luminescence)."""
        return self.flash_off

    def options(self) -> list[tuple[str, str, Image.Image, float]]:
        """Return selectable (key, label, image, mean_intensity) tuples."""
        opts: list[tuple[str, str, Image.Image, float]] = []
        if self.has_strobe_pair and self.flash_off is not None:
            on_mean = max(self.means)
            off_mean = min(self.means)
            opts.append(("flash_on", "IR Reflection (Emitter ON)", self.flash_on, on_mean))
            opts.append(("flash_off", "VIIL Fluorescence (Emitter OFF)", self.flash_off, off_mean))
            if self.ambient_subtracted is not None:
                import numpy as np

                sub_mean = float(np.asarray(self.ambient_subtracted, dtype=np.float32).mean())
                opts.append(
                    (
                        "subtracted",
                        "Active IR Only (ON − OFF)",
                        self.ambient_subtracted,
                        sub_mean,
                    )
                )
        else:
            for idx, (img, mean) in enumerate(zip(self.candidates, self.means)):
                opts.append((f"frame_{idx}", f"Frame {idx + 1}", img, mean))
        return opts


@dataclass
class CapturePairResult:
    """Result of a dual RGB + IR capture operation."""

    rgb: Image.Image
    ir_frames: IrFrameSet
    rgb_device: str
    ir_device: str
    rgb_mode: CameraMode
    ir_mode: CameraMode
    captured_at: datetime = field(default_factory=datetime.now)
