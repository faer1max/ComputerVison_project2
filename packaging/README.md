# Standalone demo packaging

This folder turns the localhost browser demo in [`demo/`](../demo/) into a self-contained desktop bundle for Windows, Linux and Apple Silicon macOS. The bundle carries the TorchScript encoder, the six reference banks, the example images and the page; the target machine needs no Python, no model download and no VisA data.

## Build locally

The build needs the packages in [`requirements-build.txt`](requirements-build.txt) plus PyInstaller. On Linux, install the CPU PyTorch wheel first so pip does not pull the CUDA runtime:

```bash
python -m pip install "torch==2.12.0" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r packaging/requirements-build.txt
python packaging/build_demo.py
```

`build_demo.py` runs PyInstaller with [`demo.spec`](demo.spec), copies [`README.txt`](README.txt) into the bundle, launches the result, posts the two recorded cashew examples through the HTTP API, checks the OK/NG decisions and scores, and writes `release/VisA-Inspector-<os>-<arch>.zip` with a SHA-256 file. Pass `--skip-smoke` to skip the launch test or `--no-zip` to leave the folder unzipped.

PyInstaller keeps a one-directory bundle because the weights are about 145 MB and unpacking them on every launch would be slow. On a machine with a small workspace, point the output paths at another writable filesystem:

```bash
VISA_BUILD_DIST=/path/to/dist VISA_BUILD_WORK=/path/to/work \
  VISA_BUILD_RELEASE=/path/to/release python packaging/build_demo.py
```

The build is platform-specific: PyInstaller cannot cross-compile, so Windows bundles must be built on Windows, macOS bundles on macOS and Linux bundles on Linux.

## CI and releases

[`.github/workflows/build-demo.yml`](../.github/workflows/build-demo.yml) builds all three platforms on GitHub Actions. A push to a `demo-v*` tag creates a release with the three archives and their checksums; a manual dispatch only uploads workflow artifacts. The matrix pins Python 3.11 and uses `opencv-python-headless` so the Linux bundle does not depend on `libGL`.

To publish a new build:

```bash
git tag demo-v1.0.1
git push origin demo-v1.0.1
```

## Platform notes

- **Windows x64**: the executable is a console application so the URL and errors stay visible; double-clicking the `.exe` opens the browser. Windows SmartScreen warns because the binary is unsigned.
- **Linux x64**: built on Ubuntu 22.04 (glibc 2.35). Older distributions need a rebuild on their own base image.
- **macOS**: the runner is `macos-15` arm64. PyTorch 2.12 has no Intel macOS wheel, so there is no x86_64 Mac build. The archive contains a `Run VisA Inspector.command` launcher for double-clicking; Gatekeeper warns on first launch.

The binaries are not code-signed. Code signing and notarization would require an Apple Developer certificate and a Windows certificate; neither is part of this repository.

## Bundled data

`demo.spec` adds `demo/index.html`, `demo/assets/d8` (weights, banks, calibration and upstream licenses) and `demo/examples` at the bundle root. `demo/inspect_image.py` and `demo/d8_detector.py` resolve those paths through `sys._MEIPASS` when frozen and through `__file__` in a source checkout.
