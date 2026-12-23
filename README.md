# hello_ir_imaging

Dual visible (RGB) + near-infrared (NIR) capture, registration, and multiband visualization for Windows Hello–capable webcams on **Linux** and **Windows**.

Built to make accessible multiband imaging—such as viewing underdrawings, detecting overpaint/retouching, and comparing visible vs. 850 nm reflectivity—practical for cultural heritage conservation and research using everyday integrated or USB Windows Hello webcams.

## Key Features

- **Cross-Platform Camera Backend (`hello_ir.camera`)**:
  - **Linux**: Automatic V4L2 discovery with numeric `/dev/videoN` sorting, USB `bus_info` pairing, and native PyGObject `Gst.appsink` streaming/capture (with automatic `gst-launch-1.0` CLI fallback).
  - **Windows 10/11**: Native PyWinRT `MediaFrameSourceGroup` / `MediaFrameReader` backend that unlocks Windows Hello `MediaFrameSourceKind.INFRARED` sensors directly (plus automatic OpenCV `CAP_MSMF` fallback for standard UVC webcams).
  - **Live RGB, Live IR, or Dual RGB + IR Preview** with live FPS readouts (plus optional strobe-split **VIIL** live preview).
  - **IR Reflection & VIIL Fluorescence Mode**: optional **VIIL** toggle in the toolbar separates strobed IR bursts into **IR Reflection** (brighter, emitter ON) and **VIIL** (Visible-Induced IR Luminescence — darker, emitter OFF), flowing through the Viewer, Alignment/Overlay, Channel Swap (`VIIL` band), and Export pipelines.
- **Fast Registration & Visualization (`hello_ir.imaging`)**:
  - Non-blocking multi-scale + rotation + sub-pixel FFT **AutoAlign** with per-camera-pair preset persistence (and optional linked/independent alignment for VIIL).
  - Interactive `QPainter` viewport: drag to shift IR, scroll to scale, `Shift+Scroll` to rotate, `Ctrl+Scroll` (or Lock Alignment) to zoom smoothly around cursor, plus an interactive draggable **Split Comparison** divider.
  - **Overlay Modes**: IR Red Tint, Alpha Blend, IR Heatmap, **Reflectance Delta** (diverging `IR − Vis` map), and Split Comparison.
  - **Non-destructive IR Tone Controls**: per-layer Auto-Levels (1%–99% stretch), Contrast, and Invert.
- **False-Color Channel Routing & Batch Export**:
  - Visual drag-and-drop (and click-to-cycle) patch bay with Bezier patch cables, false-color presets (`IRFC (IR-R-G)`, `NIR-G-B`, `R-IR-B`, `R-G-IR`, plus `VIIL-R-G` and `IR-VIIL-G` when VIIL is enabled), and per-swap **Export Queue** checkboxes.
  - One-click **Export** saves `rgb`, `ir`, `viil` (when enabled), and every queued channel swap image.

## Quick Start

### Dependencies (Windows 10/11)

- Download the standalone `HelloIRImaging.exe` from GitHub Actions artifacts or Releases (built automatically by `.github/workflows/build-windows.yml` on pushes to `main` and `v*` tags).
- Or run from source with Python 3.11+:
  ```powershell
  pip install .
  python app.py
  ```

### Dependencies (Linux)

- Python 3.10+
- `PyQt6`, `Pillow`, `numpy`
- GStreamer 1.0 (`gstreamer1.0-plugins-good`, `gstreamer1.0-plugins-base`, and optionally `python3-gi` + `gir1.2-gstreamer-1.0` for zero-subprocess native streaming)

### Run the GUI

```bash
python3 app.py
```

Or install in editable mode:

```bash
pip install -e .
hello-ir
```

### Run the CLI

```bash
# List discovered RGB and IR cameras
python3 capture_ir.py --list

# Capture a single settled IR image
python3 capture_ir.py -o sample_ir.png

# Capture simultaneous RGB + IR + strobe ON/OFF/Active frames
python3 capture_ir.py --pair --all-strobe -o ./captures/painting01
```

## Keyboard Shortcuts

| Shortcut | Action |
| --- | --- |
| `F5` | Capture RGB + IR pair |
| `Ctrl+O` | Open saved RGB + IR images |
| `Ctrl+S` | Save session (images + JSON metadata) |
| `A` | Run AutoAlign |
| `L` | Lock / Unlock alignment (toggle Zoom/Pan mode) |
| `Arrow keys` | Nudge IR alignment by `1 px` (`Shift+Arrow` = `0.25 px`) |
| `[` / `]` | Rotate IR by `±0.5°` |
| `Ctrl+Scroll` | Zoom viewport around cursor (even while unlocked) |
| `Shift+Scroll` | Rotate IR while unlocked |
| `Double-click` | Reset viewport zoom to `1.0x` |
