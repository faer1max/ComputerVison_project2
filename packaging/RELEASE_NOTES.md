# VisA inspection demo - standalone builds

Self-contained builds of the browser demo in `demo/`. No Python installation, no model download and no VisA dataset are required; inference runs locally on the CPU.

| Platform | Download | Notes |
| --- | --- | --- |
| Windows 10/11 x64 | `VisA-Inspector-windows-x64.zip` | Unzip and run `VisA-Inspector.exe`. SmartScreen: More info -> Run anyway. |
| Linux x64 | `VisA-Inspector-linux-x64.zip` | `chmod +x VisA-Inspector && ./VisA-Inspector`. glibc 2.35+. |
| macOS Apple Silicon | `VisA-Inspector-macos-arm64.zip` | Unzip, right-click `Run VisA Inspector.command` -> Open. arm64 only (the pinned PyTorch release has no Intel macOS wheel). |

The app opens `http://127.0.0.1:8765/` in your browser. Choose a bundled example or upload a JPEG/PNG and press **Inspect image**. Close the console/Terminal window or press Ctrl+C to stop.

Every platform archive has a matching `.sha256` file. Verify with `sha256sum -c <file>.sha256` (Linux), `shasum -a 256 -c <file>.sha256` (macOS) or `certutil -hashfile <file> SHA256` (Windows).

These binaries are unsigned, so the operating system may show a first-run warning; the per-platform notes above explain how to proceed. To rebuild them, push a `demo-v*` tag or run the **Build standalone demo** workflow manually; see `packaging/` for the recipe.
