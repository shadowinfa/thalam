#!/usr/bin/env python3
"""Build a self-contained platform wheel for `thalam` bundling `libthalam_ffi`.

Usage:
    python3 python/scripts/build_wheel.py \
        --lib target/release/libthalam_ffi.dylib \
        --plat-tag macosx_11_0_arm64 \
        --out dist
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import sys
import zipfile
from pathlib import Path

PACKAGE_NAME = "thalam"
VERSION = "0.2.0"


def _default_plat_tag() -> str:
    if sys.platform == "darwin":
        return "macosx_11_0_arm64"
    if sys.platform == "win32":
        return "win_amd64"
    return "manylinux_2_17_x86_64"


def _record_entry(arcname: str, data: bytes) -> str:
    digest = hashlib.sha256(data).digest()
    b64 = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return f"{arcname},sha256={b64},{len(data)}"


def build_wheel(lib_path: Path, plat_tag: str, out_dir: Path) -> Path:
    if not lib_path.exists():
        raise FileNotFoundError(f"Shared library not found: {lib_path}")

    repo_root = Path(__file__).resolve().parent.parent.parent
    init_py = repo_root / "python" / "thalam" / "__init__.py"
    readme_md = repo_root / "README.md"

    out_dir.mkdir(parents=True, exist_ok=True)
    wheel_name = f"{PACKAGE_NAME}-{VERSION}-py3-none-{plat_tag}.whl"
    wheel_path = out_dir / wheel_name
    dist_info = f"{PACKAGE_NAME}-{VERSION}.dist-info"

    readme_text = readme_md.read_text(encoding="utf-8") if readme_md.exists() else ""
    metadata = (
        "Metadata-Version: 2.1\n"
        f"Name: {PACKAGE_NAME}\n"
        f"Version: {VERSION}\n"
        "Summary: Pure-Rust SIMD-accelerated liquid-spiking hyperdimensional computing runtime\n"
        "Home-page: https://github.com/shadowinfa/thalam\n"
        "License: MIT OR Apache-2.0\n"
        "Requires-Python: >=3.9\n"
        "Description-Content-Type: text/markdown\n"
        "\n"
        f"{readme_text}"
    ).encode("utf-8")

    wheel_meta = (
        "Wheel-Version: 1.0\n"
        "Generator: thalam-build-wheel\n"
        "Root-Is-Purelib: false\n"
        f"Tag: py3-none-{plat_tag}\n"
    ).encode("utf-8")

    files: list[tuple[str, bytes]] = [
        (f"{PACKAGE_NAME}/__init__.py", init_py.read_bytes()),
        (f"{PACKAGE_NAME}/{lib_path.name}", lib_path.read_bytes()),
        (f"{dist_info}/METADATA", metadata),
        (f"{dist_info}/WHEEL", wheel_meta),
    ]

    records = [_record_entry(name, data) for name, data in files]
    record_name = f"{dist_info}/RECORD"
    records.append(f"{record_name},,")
    record_bytes = ("\n".join(records) + "\n").encode("utf-8")

    with zipfile.ZipFile(wheel_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in files:
            zf.writestr(name, data)
        zf.writestr(record_name, record_bytes)

    return wheel_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a platform wheel for thalam")
    parser.add_argument("--lib", required=True, type=Path, help="Path to compiled libthalam_ffi")
    parser.add_argument(
        "--plat-tag",
        default=_default_plat_tag(),
        help="PEP 425 platform tag (e.g. manylinux_2_17_x86_64, macosx_11_0_arm64, win_amd64)",
    )
    parser.add_argument("--out", default=Path("dist"), type=Path, help="Output directory")
    args = parser.parse_args()

    whl = build_wheel(args.lib, args.plat_tag, args.out)
    print(f"Built wheel: {whl} ({whl.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
