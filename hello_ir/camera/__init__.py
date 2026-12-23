"""Cross-platform camera discovery, strobe analysis, and capture backend."""

from hello_ir.camera.backend import (
    backend_name,
    capture_ir_frames,
    capture_pair,
    capture_rgb_frame,
    discover_cameras,
    open_video_stream,
)
from hello_ir.camera.gst_backend import (
    VideoStream,
    build_gst_command,
    build_gst_pipeline_str,
    gst_native_available,
)
from hello_ir.camera.models import CameraDevice, CameraMode, CapturePairResult, IrFrameSet
from hello_ir.camera.strobe import analyze_ir_candidates
from hello_ir.camera.v4l2 import pick_default_mode, pick_default_pair

__all__ = [
    "CameraDevice",
    "CameraMode",
    "CapturePairResult",
    "IrFrameSet",
    "VideoStream",
    "analyze_ir_candidates",
    "backend_name",
    "build_gst_command",
    "build_gst_pipeline_str",
    "capture_ir_frames",
    "capture_pair",
    "capture_rgb_frame",
    "discover_cameras",
    "gst_native_available",
    "open_video_stream",
    "pick_default_mode",
    "pick_default_pair",
]
