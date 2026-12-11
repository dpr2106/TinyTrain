# -*- mode: python ; coding: utf-8 -*-
# PyInstaller spec for the LeanML engine sidecar (onedir).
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
        "leanml_engine.export.bundle",
        "leanml_engine.inference.predict",
        "leanml_engine.protocol.server",
        "leanml_engine.storage.store",
        "leanml_engine.worker",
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
    name="leanml-engine",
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
    name="leanml-engine",
)
