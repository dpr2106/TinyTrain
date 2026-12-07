# -*- mode: python ; coding: utf-8 -*-
# PyInstaller spec for the TinyTrain engine sidecar (onedir).
from pathlib import Path

SPEC_DIR = Path(SPECPATH).resolve()  # apps/engine/build
ROOT = SPEC_DIR.parent  # apps/engine
SRC = ROOT / "src"

a = Analysis(
    [str(SPEC_DIR / "launcher.py")],
    pathex=[str(SRC)],
    binaries=[],
    datas=[],
    hiddenimports=[
        "joblib",
        "pyarrow",
        "tinytrain_engine.export.bundle",
        "tinytrain_engine.inference.predict",
        "tinytrain_engine.protocol.server",
        "tinytrain_engine.storage.store",
        "tinytrain_engine.worker",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "matplotlib", "IPython", "pytest"],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="tinytrain-engine",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="tinytrain-engine",
)
