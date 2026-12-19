"""Pack a platform-tagged PEP 427 wheel bundling the compiled mempalace-wormdb binary.

Usage:
    python tools/build_wheel.py [--binary zig-out/bin/mempalace-wormdb.exe] [--plat-tag win_amd64] [--out-dir dist]
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import os
import platform
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _default_plat_tag() -> str:
    sys_name = sys.platform
    machine = platform.machine().lower()
    if sys_name == "win32":
        return "win_arm64" if machine in ("arm64", "aarch64") else "win_amd64"
    if sys_name == "darwin":
        arch = "arm64" if machine in ("arm64", "aarch64") else "x86_64"
        return f"macosx_11_0_{arch}"
    arch = "aarch64" if machine in ("arm64", "aarch64") else "x86_64"
    return f"manylinux_2_17_{arch}"


def _read_version() -> str:
    try:
        import tomllib
    except ImportError:
        import tomli as tomllib  # type: ignore[no-redef]

    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return str(data["project"]["version"])


def _hash_record(data: bytes) -> tuple[str, int]:
    digest = hashlib.sha256(data).digest()
    b64 = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return f"sha256={b64}", len(data)


def build_wheel(binary: Path, plat_tag: str, out_dir: Path) -> Path:
    if not binary.is_file():
        raise FileNotFoundError(
            f"Compiled binary not found at {binary}. Run `zig build -Doptimize=ReleaseFast` first."
        )
    version = _read_version()
    dist_name = "mempalace_wormdb"
    dist_info = f"{dist_name}-{version}.dist-info"
    wheel_name = f"{dist_name}-{version}-py3-none-{plat_tag}.whl"
    out_dir.mkdir(parents=True, exist_ok=True)
    wheel_path = out_dir / wheel_name

    exe_name = binary.name
    readme_text = (ROOT / "README.md").read_text(encoding="utf-8")

    metadata_text = (
        "Metadata-Version: 2.1\n"
        "Name: mempalace-wormdb\n"
        f"Version: {version}\n"
        "Summary: High-performance WormDB storage backend plugin for MemPalace (Zig engine over WormWire)\n"
        "Home-page: https://github.com/domiscd/mempalace-wormdb\n"
        "License: MIT\n"
        "Requires-Python: >=3.10\n"
        "Requires-Dist: numpy>=1.24\n"
        "Description-Content-Type: text/markdown\n"
        "\n"
        f"{readme_text}"
    )

    wheel_meta = (
        "Wheel-Version: 1.0\n"
        "Generator: mempalace-wormdb tools/build_wheel.py\n"
        "Root-Is-Purelib: false\n"
        f"Tag: py3-none-{plat_tag}\n"
    )

    entry_points = (
        "[mempalace.backends]\n"
        "wormdb = mempalace_wormwire:WormDBBackend\n"
        "wormwire = mempalace_wormwire:WormWireBackend\n"
    )

    entries: list[tuple[str, bytes, int]] = [
        ("mempalace_wormwire.py", (ROOT / "mempalace_wormwire.py").read_bytes(), 0o644),
        (f"mempalace_wormdb_bin/{exe_name}", binary.read_bytes(), 0o755),
        (f"{dist_info}/METADATA", metadata_text.encode("utf-8"), 0o644),
        (f"{dist_info}/WHEEL", wheel_meta.encode("utf-8"), 0o644),
        (f"{dist_info}/entry_points.txt", entry_points.encode("utf-8"), 0o644),
        (f"{dist_info}/LICENSE", (ROOT / "LICENSE").read_bytes(), 0o644),
    ]

    record_lines: list[str] = []
    with zipfile.ZipFile(wheel_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for arcname, payload, mode in entries:
            zi = zipfile.ZipInfo(arcname)
            zi.compress_type = zipfile.ZIP_DEFLATED
            # S_IFREG has to be set, or pip leaves the server non-executable.
            zi.external_attr = (0o100000 | mode) << 16
            zf.writestr(zi, payload)
            h, size = _hash_record(payload)
            record_lines.append(f"{arcname},{h},{size}")

        record_arcname = f"{dist_info}/RECORD"
        record_lines.append(f"{record_arcname},,")
        zi = zipfile.ZipInfo(record_arcname)
        zi.compress_type = zipfile.ZIP_DEFLATED
        zi.external_attr = (0o100000 | 0o644) << 16
        zf.writestr(zi, ("\n".join(record_lines) + "\n").encode("utf-8"))

    return wheel_path


def main() -> None:
    default_exe = "mempalace-wormdb.exe" if os.name == "nt" else "mempalace-wormdb"
    parser = argparse.ArgumentParser(description="Build a platform wheel for mempalace-wormdb")
    parser.add_argument(
        "--binary",
        type=Path,
        default=ROOT / "zig-out" / "bin" / default_exe,
        help="Path to compiled mempalace-wormdb binary",
    )
    parser.add_argument(
        "--plat-tag",
        default=_default_plat_tag(),
        help="PEP 425 platform tag (e.g. win_amd64, manylinux_2_17_x86_64, macosx_11_0_arm64)",
    )
    parser.add_argument("--out-dir", type=Path, default=ROOT / "dist")
    args = parser.parse_args()
    whl = build_wheel(args.binary, args.plat_tag, args.out_dir)
    print(f"Built {whl} ({whl.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
