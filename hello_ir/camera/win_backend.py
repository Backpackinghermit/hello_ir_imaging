"""Windows RGB + Windows Hello IR camera discovery and streaming (WinRT primary, OpenCV fallback)."""

from __future__ import annotations

import asyncio
import queue
import sys
import threading
import time
from typing import Any, Optional

import numpy as np

from hello_ir.camera.models import CameraDevice, CameraMode

WINRT_PREFIX = "winrt::"
OPENCV_PREFIX = "cv2::"

_WINRT_AVAILABLE = False
if sys.platform == "win32":  # pragma: no cover - Windows runtime imports
    try:
        from winrt.windows.graphics.imaging import (
            BitmapAlphaMode,
            BitmapPixelFormat,
            SoftwareBitmap,
        )
        from winrt.windows.media.capture import (
            MediaCapture,
            MediaCaptureInitializationSettings,
            MediaCaptureMemoryPreference,
            MediaCaptureSharingMode,
            StreamingCaptureMode,
        )
        from winrt.windows.media.capture.frames import (
            MediaFrameReaderStartStatus,
            MediaFrameSourceGroup,
            MediaFrameSourceKind,
        )
        from winrt.windows.media.mediaproperties import MediaEncodingSubtypes
        from winrt.windows.storage.streams import Buffer

        _WINRT_AVAILABLE = True
    except Exception:
        _WINRT_AVAILABLE = False

_CV2_AVAILABLE = False
try:
    import cv2

    _CV2_AVAILABLE = True
except Exception:
    cv2 = None  # type: ignore[assignment]


def winrt_available() -> bool:
    """Return True if PyWinRT MediaCapture frame APIs are available."""
    return _WINRT_AVAILABLE


def opencv_available() -> bool:
    """Return True if OpenCV (cv2) is available."""
    return _CV2_AVAILABLE


def windows_backend_name() -> str:
    if _WINRT_AVAILABLE:
        return "Windows WinRT (MediaFrameReader)"
    if _CV2_AVAILABLE:
        return "Windows OpenCV (MSMF)"
    return "No Windows Camera Backend"


def make_winrt_device_id(group_id: str, source_id: str) -> str:
    return f"{WINRT_PREFIX}{group_id}::{source_id}"


def parse_winrt_device_id(device: str) -> Optional[tuple[str, str]]:
    if not device.startswith(WINRT_PREFIX):
        return None
    rest = device[len(WINRT_PREFIX) :]
    if "::" not in rest:
        return None
    group_id, source_id = rest.split("::", 1)
    return group_id, source_id


def make_opencv_device_id(index: int, backend_tag: str = "msmf") -> str:
    return f"{OPENCV_PREFIX}{backend_tag}::{index}"


def parse_opencv_device_id(device: str) -> Optional[tuple[str, int]]:
    if not device.startswith(OPENCV_PREFIX):
        return None
    parts = device[len(OPENCV_PREFIX) :].split("::", 1)
    if len(parts) != 2:
        return None
    try:
        return parts[0], int(parts[1])
    except ValueError:
        return None


def _normalize_subtype(subtype: str) -> str:
    """Normalize a WinRT MediaFrameFormat subtype (or GUID) into a compact short tag."""
    s = (subtype or "").strip().upper()
    if s in {"L8", "GRAY8", "Y8", "Y800"}:
        return "GREY"
    if s in {"L16", "GRAY16", "Y16"}:
        return "Y16"
    if s in {"MJPG", "MJPEG"}:
        return "MJPG"
    if s in {"NV12", "YUY2", "YUYV", "UYVY", "BGRA8", "RGBA8", "RGB24", "RGB32"}:
        return s
    # Fallback for raw GUID strings returned by some IR UVC drivers
    if s.startswith("{") and len(s) >= 10:
        return s[1:9]
    return s[:8] or "RAW"


def _win_mode_sort_key(mode: CameraMode, is_ir: bool) -> tuple[int, int, int]:
    fmt = mode.pixfmt_clean
    if is_ir:
        prio = 3 if fmt in {"GREY", "L8", "GRAY8"} else (2 if fmt in {"Y16", "L16"} else 1)
    else:
        prio = 3 if fmt in {"MJPG", "NV12"} else (2 if fmt in {"YUY2", "BGRA8", "RGBA8"} else 1)
    return (mode.area, prio, mode.width)


def convert_grey16_to_uint8(arr_u16: np.ndarray) -> np.ndarray:
    """Convert 10/12/16-bit IR frames cleanly to 8-bit without crushing dynamic range."""
    peak = int(arr_u16.max()) if arr_u16.size else 0
    if peak <= 255:
        return arr_u16.astype(np.uint8)
    if peak <= 1023:
        return (arr_u16 >> 2).astype(np.uint8)
    if peak <= 4095:
        return (arr_u16 >> 4).astype(np.uint8)
    return (arr_u16 >> 8).astype(np.uint8)


def convert_bgra_to_output(bgra: np.ndarray, as_grey: bool) -> np.ndarray:
    """Convert an (H, W, 4) BGRA uint8 frame to RGB (H, W, 3) or GRAY8 (H, W)."""
    if as_grey:
        b = bgra[..., 0].astype(np.uint16)
        g = bgra[..., 1].astype(np.uint16)
        r = bgra[..., 2].astype(np.uint16)
        return np.ascontiguousarray(((r * 77 + g * 150 + b * 29) >> 8).astype(np.uint8))
    return np.ascontiguousarray(bgra[..., [2, 1, 0]])


def _software_bitmap_to_numpy(sb: Any, as_grey: bool) -> Optional[np.ndarray]:  # pragma: no cover
    """Convert a WinRT SoftwareBitmap into a contiguous uint8 NumPy array."""
    w = int(sb.pixel_width)
    h = int(sb.pixel_height)
    if w <= 0 or h <= 0:
        return None

    fmt = sb.bitmap_pixel_format
    converted = None
    try:
        if as_grey and fmt == BitmapPixelFormat.GRAY8:
            buf = Buffer(w * h)
            sb.copy_to_buffer(buf)
            return np.frombuffer(buf, dtype=np.uint8)[: w * h].reshape((h, w)).copy()

        if as_grey and fmt == BitmapPixelFormat.GRAY16:
            buf = Buffer(w * h * 2)
            sb.copy_to_buffer(buf)
            arr16 = np.frombuffer(buf, dtype=np.uint16)[: w * h].reshape((h, w))
            return convert_grey16_to_uint8(arr16)

        if as_grey and fmt == BitmapPixelFormat.NV12:
            buf = Buffer((w * h * 3) // 2)
            sb.copy_to_buffer(buf)
            return np.frombuffer(buf, dtype=np.uint8)[: w * h].reshape((h, w)).copy()

        if fmt == BitmapPixelFormat.BGRA8:
            target = sb
        else:
            converted = SoftwareBitmap.convert(sb, BitmapPixelFormat.BGRA8, BitmapAlphaMode.IGNORE)
            target = converted

        buf = Buffer(w * h * 4)
        target.copy_to_buffer(buf)
        bgra = np.frombuffer(buf, dtype=np.uint8)[: w * h * 4].reshape((h, w, 4))
        return convert_bgra_to_output(bgra, as_grey=as_grey)
    finally:
        if converted is not None:
            try:
                converted.close()
            except Exception:
                pass


def _extract_bus_hint(group: Any, source_info: Any) -> str:  # pragma: no cover
    """Derive a stable hardware-pairing key so RGB & IR on the same webcam pair automatically."""
    try:
        dev_info = source_info.device_information
        if dev_info is not None and dev_info.properties is not None:
            cid = dev_info.properties.get("System.Devices.ContainerId")
            if cid:
                return str(cid)
    except Exception:
        pass
    return str(group.id)


async def _query_group_formats_async(group: Any) -> dict[str, list[CameraMode]]:  # pragma: no cover
    """Briefly open a MediaFrameSourceGroup to enumerate supported resolutions per source."""
    modes_by_source: dict[str, list[CameraMode]] = {}
    mc = MediaCapture()
    opened = False
    try:
        for sharing in (
            MediaCaptureSharingMode.SHARED_READ_ONLY,
            MediaCaptureSharingMode.EXCLUSIVE_CONTROL,
        ):
            settings = MediaCaptureInitializationSettings()
            settings.source_group = group
            settings.sharing_mode = sharing
            settings.memory_preference = MediaCaptureMemoryPreference.CPU
            settings.streaming_capture_mode = StreamingCaptureMode.VIDEO
            try:
                await mc.initialize_async(settings)
                opened = True
                break
            except Exception:
                continue

        if not opened:
            return modes_by_source

        for src_id, frame_source in mc.frame_sources.items():
            seen: set[tuple[str, int, int]] = set()
            modes: list[CameraMode] = []
            try:
                for fmt in frame_source.supported_formats:
                    vf = fmt.video_format
                    if vf is None:
                        continue
                    w, h = int(vf.width), int(vf.height)
                    if w <= 0 or h <= 0:
                        continue
                    pix = _normalize_subtype(str(fmt.subtype))
                    key = (pix, w, h)
                    if key not in seen:
                        seen.add(key)
                        modes.append(CameraMode(pixfmt=pix, width=w, height=h))
            except Exception:
                pass
            modes_by_source[str(src_id)] = modes
    finally:
        try:
            mc.close()
        except Exception:
            pass
    return modes_by_source


async def _discover_winrt_cameras_async() -> list[CameraDevice]:  # pragma: no cover
    groups = await MediaFrameSourceGroup.find_all_async()
    devices: list[CameraDevice] = []
    seen_ids: set[str] = set()

    for group in groups:
        candidate_infos = []
        group_name = str(group.display_name or "Windows Camera").strip()

        for info in group.source_infos:
            kind = info.source_kind
            if kind == MediaFrameSourceKind.INFRARED:
                candidate_infos.append((info, True))
            elif kind == MediaFrameSourceKind.COLOR:
                is_ir = "IR" in group_name.upper() and "RGB" not in group_name.upper()
                candidate_infos.append((info, is_ir))
            elif kind == MediaFrameSourceKind.CUSTOM and "IR" in group_name.upper():
                candidate_infos.append((info, True))

        if not candidate_infos:
            continue

        formats_map = await _query_group_formats_async(group)

        for info, is_ir in candidate_infos:
            src_id = str(info.id)
            dev_id = make_winrt_device_id(str(group.id), src_id)
            if dev_id in seen_ids:
                continue
            seen_ids.add(dev_id)

            modes = formats_map.get(src_id, [])
            if not modes:
                fallback_fmt = "GREY" if is_ir else "NV12"
                modes = [
                    CameraMode(fallback_fmt, 1280, 720),
                    CameraMode(fallback_fmt, 640, 480),
                    CameraMode(fallback_fmt, 640, 360),
                ]
            modes.sort(key=lambda m: _win_mode_sort_key(m, is_ir), reverse=True)

            bus_hint = _extract_bus_hint(group, info)
            devices.append(
                CameraDevice(
                    device=dev_id,
                    name=group_name,
                    card=group_name,
                    bus_info=bus_hint,
                    is_ir=is_ir,
                    modes=modes,
                )
            )
    return devices


def _run_coro_in_fresh_thread(coro: Any) -> Any:  # pragma: no cover
    """Run an asyncio coroutine in a dedicated worker thread (safe alongside Qt's event loop)."""
    result_box: list[Any] = []
    error_box: list[BaseException] = []

    def _target() -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            result_box.append(loop.run_until_complete(coro))
        except BaseException as exc:
            error_box.append(exc)
        finally:
            loop.close()

    t = threading.Thread(target=_target, daemon=True)
    t.start()
    t.join(timeout=15.0)
    if error_box:
        raise error_box[0]
    if not result_box:
        raise RuntimeError("Windows camera discovery timed out")
    return result_box[0]


def _discover_opencv_cameras(max_index: int = 6) -> list[CameraDevice]:  # pragma: no cover
    if not _CV2_AVAILABLE or cv2 is None:
        return []
    devices: list[CameraDevice] = []
    backend = getattr(cv2, "CAP_MSMF", 0)
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx, backend)
        if not cap.isOpened():
            cap.release()
            continue
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
        cap.release()

        modes = [CameraMode("BGR", w, h)]
        for cw, ch in ((1280, 720), (640, 480), (640, 360)):
            if (cw, ch) != (w, h):
                modes.append(CameraMode("BGR", cw, ch))
        modes.sort(key=lambda m: m.area, reverse=True)
        devices.append(
            CameraDevice(
                device=make_opencv_device_id(idx, "msmf"),
                name=f"Camera {idx}",
                card=f"MSMF Camera {idx}",
                bus_info=f"msmf-{idx}",
                is_ir=False,
                modes=modes,
            )
        )
    return devices


def discover_windows_cameras() -> list[CameraDevice]:  # pragma: no cover
    """Discover RGB and Windows Hello IR cameras on Windows."""
    if _WINRT_AVAILABLE:
        try:
            cams = _run_coro_in_fresh_thread(_discover_winrt_cameras_async())
            if cams:
                return cams
        except Exception:
            pass
    return _discover_opencv_cameras()


class WinRtVideoStream:  # pragma: no cover
    """Thread-safe WinRT MediaFrameReader stream supporting RGB and Windows Hello IR cameras."""

    def __init__(
        self,
        device: str,
        mode: CameraMode,
        as_grey: bool = False,
        drop_old: bool = True,
    ) -> None:
        self.device = device
        self.mode = mode
        self.as_grey = as_grey
        self._drop_old = drop_old
        self._queue: queue.Queue[Optional[np.ndarray]] = queue.Queue(
            maxsize=2 if drop_old else 16
        )
        self._closed = False
        self._lock = threading.Lock()
        self._error: Optional[str] = None

        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._media_capture: Any = None
        self._reader: Any = None
        self._token: Any = None

    def start(self) -> None:
        if not _WINRT_AVAILABLE:
            raise RuntimeError("WinRT camera packages are not installed on this system")
        parsed = parse_winrt_device_id(self.device)
        if parsed is None:
            raise RuntimeError(f"Invalid WinRT device identifier: {self.device}")
        group_id, source_id = parsed

        ready_evt = threading.Event()
        start_err: list[BaseException] = []

        def _loop_runner() -> None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._loop = loop
            try:
                loop.run_until_complete(self._async_open(group_id, source_id))
            except BaseException as exc:
                start_err.append(exc)
                ready_evt.set()
                loop.close()
                return
            ready_evt.set()
            try:
                loop.run_forever()
            finally:
                try:
                    loop.run_until_complete(self._async_close())
                except Exception:
                    pass
                loop.close()

        self._thread = threading.Thread(target=_loop_runner, daemon=True)
        self._thread.start()
        if not ready_evt.wait(timeout=10.0):
            self.close()
            raise RuntimeError(f"Timed out opening Windows camera {self.device}")
        if start_err:
            self.close()
            raise RuntimeError(f"Failed to open Windows camera: {start_err[0]}") from start_err[0]

    async def _async_open(self, group_id: str, source_id: str) -> None:
        groups = await MediaFrameSourceGroup.find_all_async()
        target_group = next((g for g in groups if str(g.id) == group_id), None)
        if target_group is None:
            raise RuntimeError(f"Camera group no longer available: {group_id}")

        mc = MediaCapture()
        initialized = False
        last_exc: Optional[Exception] = None
        for sharing in (
            MediaCaptureSharingMode.EXCLUSIVE_CONTROL,
            MediaCaptureSharingMode.SHARED_READ_ONLY,
        ):
            settings = MediaCaptureInitializationSettings()
            settings.source_group = target_group
            settings.sharing_mode = sharing
            settings.memory_preference = MediaCaptureMemoryPreference.CPU
            settings.streaming_capture_mode = StreamingCaptureMode.VIDEO
            try:
                await mc.initialize_async(settings)
                initialized = True
                break
            except Exception as exc:
                last_exc = exc
        if not initialized:
            raise RuntimeError(f"MediaCapture init failed: {last_exc}")

        self._media_capture = mc
        frame_source = mc.frame_sources.get(source_id)
        if frame_source is None:
            # Fallback to first matching kind
            target_kind = (
                MediaFrameSourceKind.INFRARED if self.as_grey else MediaFrameSourceKind.COLOR
            )
            for src in mc.frame_sources.values():
                if src.info.source_kind == target_kind:
                    frame_source = src
                    break
        if frame_source is None:
            raise RuntimeError(f"Frame source not found: {source_id}")

        # Pick matching resolution & subtype format
        best_fmt = None
        best_score = -1
        for fmt in frame_source.supported_formats:
            vf = fmt.video_format
            if vf is None:
                continue
            w, h = int(vf.width), int(vf.height)
            pix = _normalize_subtype(str(fmt.subtype))
            score = 0
            if w == self.mode.width and h == self.mode.height:
                score += 10
            if pix == self.mode.pixfmt_clean:
                score += 5
            if score > best_score:
                best_score = score
                best_fmt = fmt

        if best_fmt is not None:
            try:
                await frame_source.set_format_async(best_fmt)
            except Exception:
                pass  # Shared read-only mode does not allow format change

        reader = None
        if not self.as_grey:
            try:
                reader = await mc.create_frame_reader_async(
                    frame_source, MediaEncodingSubtypes.bgra8
                )
            except Exception:
                reader = None
        if reader is None:
            reader = await mc.create_frame_reader_async(frame_source)

        self._reader = reader
        self._token = reader.add_frame_arrived(self._on_frame_arrived)
        status = await reader.start_async()
        if status != MediaFrameReaderStartStatus.SUCCESS:
            raise RuntimeError(f"MediaFrameReader failed to start: {status}")

    def _on_frame_arrived(self, sender: Any, _args: Any) -> None:
        if self._closed:
            return
        frame_ref = None
        sb = None
        try:
            frame_ref = sender.try_acquire_latest_frame()
            if frame_ref is None:
                return
            vmf = frame_ref.video_media_frame
            if vmf is None:
                return
            sb = vmf.software_bitmap
            if sb is None:
                return
            arr = _software_bitmap_to_numpy(sb, as_grey=self.as_grey)
            if arr is None:
                return
            if self._drop_old and self._queue.full():
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    pass
            try:
                self._queue.put_nowait(arr)
            except queue.Full:
                pass
        except Exception as exc:
            self._error = str(exc)
        finally:
            if sb is not None:
                try:
                    sb.close()
                except Exception:
                    pass
            if frame_ref is not None:
                try:
                    frame_ref.close()
                except Exception:
                    pass

    async def _async_close(self) -> None:
        if self._reader is not None:
            try:
                if self._token is not None:
                    self._reader.remove_frame_arrived(self._token)
            except Exception:
                pass
            try:
                await self._reader.stop_async()
            except Exception:
                pass
            try:
                self._reader.close()
            except Exception:
                pass
            self._reader = None
        if self._media_capture is not None:
            try:
                self._media_capture.close()
            except Exception:
                pass
            self._media_capture = None

    def read_frame(self, timeout_sec: float = 2.0) -> Optional[np.ndarray]:
        if self._closed:
            return None
        if self._error:
            err = self._error
            self._error = None
            raise RuntimeError(f"Windows capture error: {err}")
        try:
            return self._queue.get(timeout=max(0.05, timeout_sec))
        except queue.Empty:
            return None

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            loop = self._loop
            thread = self._thread
            self._loop = None
            self._thread = None

        if loop is not None and loop.is_running():
            loop.call_soon_threadsafe(loop.stop)
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass

    def __enter__(self) -> WinRtVideoStream:
        self.start()
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


class OpenCvVideoStream:  # pragma: no cover
    """Fallback OpenCV (MSMF/DirectShow) stream for standard UVC cameras on Windows."""

    def __init__(
        self,
        device: str,
        mode: CameraMode,
        as_grey: bool = False,
        drop_old: bool = True,
    ) -> None:
        self.device = device
        self.mode = mode
        self.as_grey = as_grey
        self._drop_old = drop_old
        self._cap: Any = None
        self._closed = False
        self._lock = threading.Lock()

    def start(self) -> None:
        if not _CV2_AVAILABLE or cv2 is None:
            raise RuntimeError("OpenCV (cv2) is not installed")
        parsed = parse_opencv_device_id(self.device)
        if parsed is None:
            raise RuntimeError(f"Invalid OpenCV device identifier: {self.device}")
        tag, idx = parsed
        backend = getattr(cv2, "CAP_DSHOW", 0) if tag == "dshow" else getattr(cv2, "CAP_MSMF", 0)
        cap = cv2.VideoCapture(idx, backend)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Could not open camera index {idx} ({tag})")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.mode.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.mode.height)
        self._cap = cap

    def read_frame(self, timeout_sec: float = 2.0) -> Optional[np.ndarray]:
        deadline = time.monotonic() + timeout_sec
        while not self._closed and time.monotonic() < deadline:
            with self._lock:
                cap = self._cap
                if cap is None:
                    return None
                ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.01)
                continue
            if frame.ndim == 2:
                if self.as_grey:
                    return np.ascontiguousarray(frame.astype(np.uint8))
                return np.ascontiguousarray(np.repeat(frame[..., None], 3, axis=2).astype(np.uint8))
            if self.as_grey:
                b = frame[..., 0].astype(np.uint16)
                g = frame[..., 1].astype(np.uint16)
                r = frame[..., 2].astype(np.uint16)
                return np.ascontiguousarray(((r * 77 + g * 150 + b * 29) >> 8).astype(np.uint8))
            return np.ascontiguousarray(frame[..., ::-1])  # BGR -> RGB
        return None

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            cap = self._cap
            self._cap = None
        if cap is not None:
            cap.release()

    def __enter__(self) -> OpenCvVideoStream:
        self.start()
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


def create_windows_video_stream(
    device: str,
    mode: CameraMode,
    as_grey: bool = False,
    drop_old: bool = True,
) -> Any:  # pragma: no cover
    if device.startswith(WINRT_PREFIX):
        return WinRtVideoStream(device, mode, as_grey=as_grey, drop_old=drop_old)
    if device.startswith(OPENCV_PREFIX):
        return OpenCvVideoStream(device, mode, as_grey=as_grey, drop_old=drop_old)
    raise RuntimeError(f"Unsupported Windows camera device identifier: {device}")
