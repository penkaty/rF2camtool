"""Build a portable Windows release bundle for rF2camtool using PyInstaller."""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path


def _read_pyproject_version(repo_root: Path) -> str:
    text = (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'(?m)^version\s*=\s*"([^"]+)"', text)
    return m.group(1) if m else "1.0.0"


def build_release(tag: str | None = None, version: str | None = None) -> tuple[Path, Path]:
    repo_root = Path(__file__).resolve().parent.parent
    ver = version or _read_pyproject_version(repo_root)
    release_tag = tag or f"v{ver}"

    entry_script = repo_root / "scripts" / "studio_entry.py"
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--console",
        "--name",
        "rF2camtool",
        "--paths",
        str(repo_root / "src"),
        "--exclude-module",
        "tkinter",
        "--exclude-module",
        "_tkinter",
        "--exclude-module",
        "pytest",
        "--exclude-module",
        "unittest",
        str(entry_script),
    ]
    print(f"[build_release] Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=repo_root, check=True)

    bundle_dir = repo_root / "dist" / "rF2camtool"
    exe_path = bundle_dir / "rF2camtool.exe"
    if not exe_path.is_file():
        raise FileNotFoundError(f"Expected built executable at {exe_path}")

    for doc_name in ("README.md", "CHANGELOG.md"):
        src_doc = repo_root / doc_name
        if src_doc.is_file():
            shutil.copy2(src_doc, bundle_dir / doc_name)

    zip_path = repo_root / "dist" / f"rF2camtool-{release_tag}-win64.zip"
    if zip_path.exists():
        zip_path.unlink()

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for item in sorted(bundle_dir.rglob("*")):
            if item.is_dir():
                continue
            rel = item.relative_to(bundle_dir)
            if rel.parts and rel.parts[0] == "cache":
                continue
            zf.write(item, Path("rF2camtool") / rel)

    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"[build_release] Executable: {exe_path}", flush=True)
    print(f"[build_release] Archive:    {zip_path} ({size_mb:.2f} MB)", flush=True)
    return exe_path, zip_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Build portable Windows PyInstaller release for rF2camtool.")
    parser.add_argument("--version", type=str, help="Override version string (defaults to pyproject.toml version)")
    parser.add_argument("--tag", type=str, help="Release tag for archive filename (e.g. v1.0)")
    args = parser.parse_args()
    build_release(tag=args.tag, version=args.version)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
