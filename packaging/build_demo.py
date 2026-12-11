"""Build, smoke-test and package the standalone VisA inspection demo.

Run from anywhere with any Python that has PyInstaller and the packages in
packaging/requirements-build.txt installed:

    python packaging/build_demo.py

The script produces release/VisA-Inspector-<os>-<arch>.zip. The bundle includes
the TorchScript encoder, the six reference banks, the example images and the web
page, so the receiving machine needs no Python installation and no VisA data.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPEC = ROOT / "packaging" / "demo.spec"
# Overridable for machines with a small workspace disk, e.g.
#   VISA_BUILD_DIST=/dev/shm/visa-dist VISA_BUILD_WORK=/dev/shm/visa-build \
#       python packaging/build_demo.py
DIST = Path(os.environ.get("VISA_BUILD_DIST", ROOT / "dist"))
WORK = Path(os.environ.get("VISA_BUILD_WORK", ROOT / "build" / "pyinstaller"))
RELEASE = Path(os.environ.get("VISA_BUILD_RELEASE", ROOT / "release"))
APP_NAME = "VisA-Inspector"


def platform_tag() -> str:
    if sys.platform.startswith("win"):
        system = "windows"
    elif sys.platform == "darwin":
        system = "macos"
    else:
        system = "linux"
    machine = platform.machine().lower()
    arch = "arm64" if machine in ("arm64", "aarch64") else "x64"
    return f"{system}-{arch}"


def run(command: list[str], **kwargs) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True, **kwargs)


def add_readme(app_dir: Path) -> None:
    shutil.copyfile(ROOT / "packaging" / "README.txt", app_dir / "README.txt")
    if sys.platform == "darwin":
        launcher = app_dir / "Run VisA Inspector.command"
        launcher.write_text('#!/bin/bash\ncd "$(dirname "$0")"\nexec ./VisA-Inspector\n', encoding="utf8")
        launcher.chmod(0o755)


def write_zip(app_dir: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        destination.unlink()
    print(f"Compressing {app_dir} -> {destination}", flush=True)
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(app_dir.rglob("*")):
            if not path.is_file():
                continue
            arcname = (Path(app_dir.name) / path.relative_to(app_dir)).as_posix()
            info = zipfile.ZipInfo.from_file(path, arcname)
            info.compress_type = zipfile.ZIP_DEFLATED
            with path.open("rb") as handle:
                archive.writestr(info, handle.read(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-smoke", action="store_true", help="build and zip without launching the app")
    parser.add_argument("--no-zip", action="store_true", help="leave the executable directory unzipped")
    parser.add_argument("--keep-build", action="store_true", help="keep PyInstaller's intermediate work directory")
    args = parser.parse_args(argv)

    missing = [p for p in (ROOT / "demo/assets/d8", ROOT / "demo/examples") if not p.exists()]
    if missing:
        parser.error(f"missing demo assets: {missing}")

    run(
        [
            sys.executable,
            "-m",
            "PyInstaller",
            "--noconfirm",
            "--clean",
            "--log-level",
            "WARN",
            "--distpath",
            str(DIST),
            "--workpath",
            str(WORK),
            str(SPEC),
        ],
        cwd=ROOT,
    )

    app_dir = DIST / APP_NAME
    executable = app_dir / (APP_NAME + (".exe" if os.name == "nt" else ""))
    if not executable.exists():
        raise SystemExit(f"PyInstaller did not create {executable}")
    add_readme(app_dir)

    if not args.skip_smoke:
        run([sys.executable, str(ROOT / "packaging" / "smoke_test.py"), str(executable)], cwd=ROOT)
    else:
        print("Skipping smoke test.", flush=True)

    # Drop the intermediate tree before compressing so that low-disk machines
    # only need room for the bundle plus the archive.
    if not args.keep_build and WORK.exists():
        shutil.rmtree(WORK, ignore_errors=True)

    if not args.no_zip:
        destination = RELEASE / f"{APP_NAME}-{platform_tag()}.zip"
        write_zip(app_dir, destination)
        checksum = sha256(destination)
        (destination.with_suffix(".zip.sha256")).write_text(f"{checksum}  {destination.name}\n", encoding="utf8")
        print(f"Created {destination} ({destination.stat().st_size / 1024**2:.1f} MiB)")
        print(f"SHA-256 {checksum}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
