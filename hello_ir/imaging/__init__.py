"""Image registration, overlay compositing, IR enhancement, and channel swapping."""

from hello_ir.imaging.alignment import (
    AlignmentParams,
    AlignmentPresetStore,
    AlignmentResult,
    estimate_alignment,
    transform_ir_to_rgb,
)
from hello_ir.imaging.overlay import (
    OVERLAY_MODES,
    IrToneParams,
    enhance_ir_array,
    render_overlay,
    render_overlay_array,
)
from hello_ir.imaging.spectral import (
    CHANNEL_NAMES,
    CHANNEL_PRESETS,
    VIIL_CHANNEL_PRESETS,
    apply_channel_swap,
    apply_channel_swap_array,
)

__all__ = [
    "CHANNEL_NAMES",
    "CHANNEL_PRESETS",
    "OVERLAY_MODES",
    "VIIL_CHANNEL_PRESETS",
    "AlignmentParams",
    "AlignmentPresetStore",
    "AlignmentResult",
    "IrToneParams",
    "apply_channel_swap",
    "apply_channel_swap_array",
    "enhance_ir_array",
    "estimate_alignment",
    "render_overlay",
    "render_overlay_array",
    "transform_ir_to_rgb",
]
