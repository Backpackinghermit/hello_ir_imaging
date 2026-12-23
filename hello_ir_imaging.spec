# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for building the standalone Windows HelloIRImaging.exe."""

import os
from PyInstaller.utils.hooks import collect_all

datas = []
binaries = []
hiddenimports = []

if os.path.isfile("icon.png"):
    datas.append(("icon.png", "."))

# Collect all compiled PyWinRT namespace packages for Windows Hello IR camera support
try:
    w_datas, w_bins, w_hidden = collect_all("winrt")
    datas += w_datas
    binaries += w_bins
    hiddenimports += w_hidden
except Exception:
    pass

icon_file = "build/icon.ico" if os.path.isfile("build/icon.ico") else None

a = Analysis(
    ["app.py"],
    pathex=["."],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["matplotlib", "tkinter", "scipy", "pytest"],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="HelloIRImaging",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=icon_file,
)
