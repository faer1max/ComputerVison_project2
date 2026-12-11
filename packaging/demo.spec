# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller recipe for the standalone VisA inspection demo.

Build from the repository root:
    python -m PyInstaller --noconfirm --clean packaging/demo.spec
or use packaging/build_demo.py, which also runs the smoke test and zips the
result. The bundle is a one-directory build so that the 140 MB of TorchScript
weights are not unpacked to a temporary folder on every launch.
"""
from pathlib import Path

ROOT = Path(SPECPATH).resolve().parent
DEMO = ROOT / "demo"

datas = [
    (str(DEMO / "index.html"), "."),
    (str(DEMO / "assets" / "d8"), "assets/d8"),
    (str(DEMO / "examples"), "examples"),
]

a = Analysis(
    [str(DEMO / "inspect_image.py")],
    pathex=[str(DEMO)],
    binaries=[],
    datas=datas,
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "tkinter",
        "matplotlib",
        "pandas",
        "IPython",
        "jupyter",
        "notebook",
        "pytest",
        "sphinx",
        "torchvision",
        "torchaudio",
        "torch.test",
        "torch.utils.tensorboard",
        "tensorboard",
        "tensorboardX",
        "tensorflow",
        "keras",
        "jax",
        "jaxlib",
        "flax",
        "openvino",
        "onnx",
        "onnxruntime",
        "tensorrt",
        "paddle",
        "mxnet",
        "transformers",
        "datasets",
        "accelerate",
        "wandb",
        "mlflow",
        "ray",
        "pyspark",
        "PyQt5",
        "PySide2",
        "PySide6",
        "wx",
        "nvidia",
        "triton",
    ],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="VisA-Inspector",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="VisA-Inspector",
)
