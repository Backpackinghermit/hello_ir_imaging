"""Background QThread workers for live streaming, dual capture, and non-blocking AutoAlign."""

from __future__ import annotations

from collections import deque
import threading
import time
from typing import Optional

from PIL import Image
from PyQt6.QtCore import QThread, pyqtSignal
from PyQt6.QtGui import QImage

from hello_ir.camera.gst_backend import VideoStream, capture_pair
from hello_ir.camera.models import CameraMode
from hello_ir.imaging.alignment import AlignmentParams, estimate_alignment
from hello_ir.ui.image_utils import numpy_grey_to_qimage, numpy_rgb_to_qimage


class LiveStreamWorker(QThread):
    """Thread-safe continuous V4L2 video stream worker for RGB, IR, or strobe-split IRR + VIIL."""

    frame_ready = pyqtSignal(QImage, float)  # image, fps
    viil_frame_ready = pyqtSignal(QImage, float)  # darker strobe frame (VIIL), fps
    failed = pyqtSignal(str)

    def __init__(
        self,
        device: str,
        mode: CameraMode,
        as_grey: bool = False,
        split_strobe: bool = False,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.device = device
        self.mode = mode
        self.as_grey = as_grey
        self.split_strobe = split_strobe and as_grey
        self._stop_event = threading.Event()
        self._stream: Optional[VideoStream] = None
        self._stream_lock = threading.Lock()

    def stop(self) -> None:
        self._stop_event.set()
        with self._stream_lock:
            stream = self._stream
        if stream is not None:
            stream.close()

    def run(self) -> None:
        stream = VideoStream(
            self.device, self.mode, as_grey=self.as_grey, drop_old=not self.split_strobe
        )
        with self._stream_lock:
            self._stream = stream

        try:
            stream.start()
            frame_count = 0
            fps = 0.0
            fps_t0 = time.monotonic()
            recent_means: deque[float] = deque(maxlen=8)

            while not self._stop_event.is_set():
                arr = stream.read_frame(timeout_sec=1.0)
                if arr is None:
                    continue
                if self._stop_event.is_set():
                    break

                frame_count += 1
                now = time.monotonic()
                dt = now - fps_t0
                if dt >= 0.75:
                    fps = frame_count / dt
                    frame_count = 0
                    fps_t0 = now

                if self.split_strobe:
                    mean_val = float(arr.mean())
                    recent_means.append(mean_val)
                    qimg = numpy_grey_to_qimage(arr)
                    if len(recent_means) >= 2:
                        lo = min(recent_means)
                        hi = max(recent_means)
                        if hi - lo >= 2.0:
                            if mean_val >= 0.5 * (lo + hi):
                                self.frame_ready.emit(qimg, fps * 0.5)
                            else:
                                self.viil_frame_ready.emit(qimg, fps * 0.5)
                            continue
                    # Before strobe separation stabilizes, show feed on IRR
                    self.frame_ready.emit(qimg, fps)
                    continue

                qimg = (
                    numpy_grey_to_qimage(arr)
                    if self.as_grey
                    else numpy_rgb_to_qimage(arr)
                )
                self.frame_ready.emit(qimg, fps)
        except Exception as exc:
            if not self._stop_event.is_set():
                self.failed.emit(str(exc))
        finally:
            stream.close()
            with self._stream_lock:
                self._stream = None


class CaptureWorker(QThread):
    """Background worker capturing an RGB + IR frame set."""

    finished_capture = pyqtSignal(object)  # CapturePairResult
    failed = pyqtSignal(str)

    def __init__(
        self,
        rgb_dev: str,
        rgb_mode: CameraMode,
        ir_dev: str,
        ir_mode: CameraMode,
        simultaneous: bool = True,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.rgb_dev = rgb_dev
        self.rgb_mode = rgb_mode
        self.ir_dev = ir_dev
        self.ir_mode = ir_mode
        self.simultaneous = simultaneous

    def run(self) -> None:
        try:
            result = capture_pair(
                self.rgb_dev,
                self.rgb_mode,
                self.ir_dev,
                self.ir_mode,
                simultaneous=self.simultaneous,
            )
            self.finished_capture.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc))


class AutoAlignWorker(QThread):
    """Background worker for non-blocking multi-scale + rotation FFT alignment."""

    finished_align = pyqtSignal(object)  # AlignmentResult
    failed = pyqtSignal(str)

    def __init__(
        self,
        rgb_img: Image.Image,
        ir_img: Image.Image,
        params: AlignmentParams,
        estimate_rotation: bool = True,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.rgb_img = rgb_img
        self.ir_img = ir_img
        self.params = params.copy()
        self.estimate_rotation = estimate_rotation

    def run(self) -> None:
        try:
            result = estimate_alignment(
                self.rgb_img,
                self.ir_img,
                self.params,
                estimate_rotation=self.estimate_rotation,
            )
            self.finished_align.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc))
