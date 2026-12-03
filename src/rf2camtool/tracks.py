"""Multi-track layout discovery, .SCN SearchPath resolution, and .MAS asset extraction."""

from __future__ import annotations

import json
import os
import re
import string
import struct
import subprocess
import zlib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

MAS_SIMPLE_MAGIC = b"GMOTOR2MAS1000\x00\x00"


@dataclass
class TrackLayout:
    """Resolved track layout descriptor for either loose unpacked or .MAS-packed tracks."""

    slug: str
    display_name: str
    source_kind: Literal["loose", "mas"]
    root_dir: Path
    layout_dir: Path
    scn_path: Path
    aiw_path: Path
    cam_path: Path | None
    gmt_dirs: list[Path]
    mas_files: list[Path]
    cache_dir: Path
    default_out_cam: Path


def slugify(text: str) -> str:
    """Convert track/layout labels into filesystem-safe lowercase slugs."""
    s = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return s or "track"


def find_modmgr_exe(start_path: Path, explicit: Path | None = None) -> Path | None:
    """Locate rFactor 2's ModMgr.exe starting from explicit path or walking up ancestors."""
    if explicit is not None:
        if explicit.exists() and explicit.is_file():
            return explicit
        raise FileNotFoundError(f"Specified ModMgr.exe not found: {explicit}")

    resolved = start_path.resolve()
    candidates_roots = [resolved] + list(resolved.parents)
    for base in candidates_roots:
        for rel in ("Bin64/ModMgr.exe", "Bin32/ModMgr.exe", "ModMgr.exe"):
            p = base / rel
            if p.exists() and p.is_file():
                return p
    return None


def _is_simple_mas(mas_path: Path) -> bool:
    try:
        with mas_path.open("rb") as fh:
            return fh.read(len(MAS_SIMPLE_MAGIC)) == MAS_SIMPLE_MAGIC
    except OSError:
        return False


def _match_pattern(filename: str, pattern: str) -> bool:
    fn = filename.lower()
    pat = pattern.strip().lower()
    if pat in ("*", "*.*"):
        return True
    if pat.startswith("*."):
        return fn.endswith(pat[1:])
    regex = "^" + re.escape(pat).replace(r"\*", ".*").replace(r"\?", ".") + "$"
    return re.match(regex, fn) is not None


def create_simple_mas(mas_path: Path, files: dict[str, bytes], *, compress: bool = True) -> None:
    """Write a pure-Python simple unencrypted MAS archive (for standalone tests/fixtures)."""
    names = sorted(files.keys())
    entry_size = 64 + 16
    header_size = len(MAS_SIMPLE_MAGIC) + 4
    data_offset = header_size + len(names) * entry_size

    table_chunks: list[bytes] = []
    payload_chunks: list[bytes] = []
    cur_off = data_offset

    for name in names:
        raw = files[name]
        name_bytes = name.encode("utf-8", errors="replace")[:63]
        name_buf = name_bytes + b"\x00" * (64 - len(name_bytes))
        if compress:
            comp = zlib.compress(raw, level=6)
            flags = 1
        else:
            comp = raw
            flags = 0
        table_chunks.append(name_buf + struct.pack("<4I", cur_off, len(comp), len(raw), flags))
        payload_chunks.append(comp)
        cur_off += len(comp)

    mas_path.parent.mkdir(parents=True, exist_ok=True)
    with mas_path.open("wb") as fh:
        fh.write(MAS_SIMPLE_MAGIC)
        fh.write(struct.pack("<I", len(names)))
        for chunk in table_chunks:
            fh.write(chunk)
        for chunk in payload_chunks:
            fh.write(chunk)


def _extract_simple_mas(mas_path: Path, pattern: str, out_dir: Path) -> list[Path]:
    data = mas_path.read_bytes()
    if len(data) < len(MAS_SIMPLE_MAGIC) + 4 or not data.startswith(MAS_SIMPLE_MAGIC):
        return []
    count = struct.unpack("<I", data[len(MAS_SIMPLE_MAGIC) : len(MAS_SIMPLE_MAGIC) + 4])[0]
    entry_size = 80
    pos = len(MAS_SIMPLE_MAGIC) + 4
    extracted: list[Path] = []
    out_dir.mkdir(parents=True, exist_ok=True)
    for _ in range(count):
        if pos + entry_size > len(data):
            break
        raw_name = data[pos : pos + 64].split(b"\x00", 1)[0].decode("utf-8", errors="replace")
        offset, comp_size, _raw_size, flags = struct.unpack("<4I", data[pos + 64 : pos + 80])
        pos += entry_size
        if not raw_name or not _match_pattern(Path(raw_name).name, pattern):
            continue
        blob = data[offset : offset + comp_size]
        if flags & 1:
            blob = zlib.decompress(blob)
        dest = out_dir / Path(raw_name).name
        dest.write_bytes(blob)
        extracted.append(dest)
    return extracted


def extract_from_mas(
    mas_path: Path,
    patterns: list[str] | tuple[str, ...],
    out_dir: Path,
    *,
    modmgr_exe: Path | None = None,
) -> list[Path]:
    """Extract matching files from a simple MAS or standard rF2 MAS2 archive via ModMgr.exe."""
    out_dir.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    if _is_simple_mas(mas_path):
        for pat in patterns:
            extracted.extend(_extract_simple_mas(mas_path, pat, out_dir))
        return extracted

    mm = find_modmgr_exe(mas_path, explicit=modmgr_exe)
    if mm is None:
        return []

    before = {p.name.lower() for p in out_dir.iterdir() if p.is_file()}
    for pat in patterns:
        try:
            subprocess.run(
                [str(mm), f"-x{mas_path}", pat, f"-o{out_dir}"],
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            continue

    after = [p for p in out_dir.iterdir() if p.is_file()]
    for p in after:
        if any(_match_pattern(p.name, pat) for pat in patterns) or p.name.lower() not in before:
            extracted.append(p)
    return extracted


def resolve_scn_search_paths(
    scn_path: Path,
    locations_root: Path,
    fallback_dirs: list[Path] | None = None,
) -> list[Path]:
    """Resolve SearchPath= directives in an rF2 .SCN into existing deduplicated directories."""
    text = scn_path.read_text(encoding="latin-1", errors="replace")
    raw_paths = re.findall(r"^\s*SearchPath\s*=\s*([^\r\n;]+)", text, re.I | re.M)

    track_root = scn_path.parent.parent if scn_path.parent.parent.exists() else scn_path.parent
    roots = [locations_root, track_root, scn_path.parent]

    resolved: list[Path] = []
    seen: set[str] = set()

    def _add(p: Path) -> None:
        try:
            rp = p.resolve()
        except OSError:
            return
        if not rp.is_dir():
            return
        key = str(rp).lower()
        if key not in seen:
            seen.add(key)
            resolved.append(rp)

    _add(scn_path.parent)
    for sp in raw_paths:
        cleaned = sp.strip().strip('"').replace("\\", "/")
        if not cleaned or cleaned == ".":
            continue
        sp_path = Path(cleaned)
        if sp_path.is_absolute():
            _add(sp_path)
            continue
        for base in roots:
            _add(base / sp_path)

    for fb in fallback_dirs or []:
        _add(fb)

    return resolved


def _read_gdb_display_name(gdb_path: Path | None) -> str | None:
    if gdb_path is None or not gdb_path.exists():
        return None
    text = gdb_path.read_text(encoding="latin-1", errors="replace")
    for key in ("EventName", "TrackName", "VenueName"):
        m = re.search(rf"^\s*{key}\s*=\s*(.+)$", text, re.I | re.M)
        if m:
            val = m.group(1).split("//", 1)[0].strip().strip('"')
            if val:
                return val
    return None


def _pick_case_insensitive_file(directory: Path, ext: str, stem_hint: str | None = None) -> Path | None:
    matches = [p for p in directory.iterdir() if p.is_file() and p.suffix.lower() == ext.lower()]
    if not matches:
        return None
    if stem_hint:
        for p in matches:
            if p.stem.lower() == stem_hint.lower():
                return p
    if len(matches) == 1:
        return matches[0]
    # Prefer non-backup matches sorted deterministically
    non_bak = [p for p in matches if "backup" not in p.stem.lower()]
    return sorted(non_bak or matches, key=lambda p: p.name.lower())[0]


def _pick_valid_scns(directory: Path) -> list[Path]:
    scns = [
        p
        for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() == ".scn" and p.stem.lower() != "backup"
    ]
    return sorted(scns, key=lambda p: p.name.lower())


def _is_skipped_dir(path: Path) -> bool:
    parts = {part.lower() for part in path.parts}
    return "_backups" in parts or ".git" in parts or "__pycache__" in parts


def _filter_mas_priority(mas_files: list[Path]) -> list[Path]:
    """Put layout/data .mas files first and heavy map/material/common archives last."""
    def _rank(p: Path) -> tuple[int, str]:
        nl = p.name.lower()
        if any(tok in nl for tok in ("map", "material", "common")):
            return (2, nl)
        if "gmt" in nl or "anim" in nl:
            return (1, nl)
        return (0, nl)

    return sorted(mas_files, key=_rank)


def _extract_layout_sidecars_from_mas(
    mas_files: list[Path],
    dest_dir: Path,
    modmgr_exe: Path | None,
) -> list[Path]:
    """Extract .scn/.aiw/.cam/.gdb files from relevant MAS archives."""
    extracted: list[Path] = []
    # Check non-heavy MAS first so we don't scan huge texture/GMT packs for text sidecars unnecessarily
    primary = [p for p in _filter_mas_priority(mas_files) if not any(t in p.name.lower() for t in ("map", "material"))]
    candidates = primary or mas_files
    for m in candidates:
        res = extract_from_mas(m, ("*.scn", "*.aiw", "*.cam", "*.gdb"), dest_dir, modmgr_exe=modmgr_exe)
        extracted.extend(res)
    return extracted


def _discover_loose_layout_dirs(track_path: Path) -> list[Path]:
    layout_dirs: list[Path] = []
    if _pick_valid_scns(track_path) and _pick_case_insensitive_file(track_path, ".aiw"):
        return [track_path]

    for child in sorted(track_path.iterdir(), key=lambda p: p.name.lower()):
        if not child.is_dir() or _is_skipped_dir(child):
            continue
        if _pick_valid_scns(child) and _pick_case_insensitive_file(child, ".aiw"):
            layout_dirs.append(child)
            continue
        for grand in sorted(child.iterdir(), key=lambda p: p.name.lower()):
            if not grand.is_dir() or _is_skipped_dir(grand):
                continue
            if _pick_valid_scns(grand) and _pick_case_insensitive_file(grand, ".aiw"):
                layout_dirs.append(grand)
    return layout_dirs


def _resolve_mas_folder(track_path: Path) -> list[Path]:
    direct = sorted([p for p in track_path.iterdir() if p.is_file() and p.suffix.lower() == ".mas"])
    if direct:
        return direct
    # Installed\Locations\<TrackName>\<version>\*.mas
    version_dirs = [
        d
        for d in track_path.iterdir()
        if d.is_dir() and not _is_skipped_dir(d) and any(f.suffix.lower() == ".mas" for f in d.iterdir() if f.is_file())
    ]
    if not version_dirs:
        return []
    best_ver = sorted(version_dirs, key=lambda d: d.name.lower())[-1]
    return sorted([f for f in best_ver.iterdir() if f.is_file() and f.suffix.lower() == ".mas"])


def discover_track_layouts(
    track_path: Path,
    *,
    cache_root: Path = Path("cache"),
    modmgr_exe: Path | None = None,
    layout_filter: str | None = None,
    explicit_gmt_dir: Path | None = None,
) -> list[TrackLayout]:
    """Discover layouts for either a loose track folder or a .MAS-packed track folder."""
    track_path = track_path.resolve()
    if not track_path.exists():
        raise FileNotFoundError(f"Track path does not exist: {track_path}")

    layouts: list[TrackLayout] = []
    loose_dirs = _discover_loose_layout_dirs(track_path) if track_path.is_dir() else []

    if loose_dirs:
        # Determine track root and Locations root cleanly
        if track_path in loose_dirs and len(loose_dirs) == 1 and track_path.parent != track_path:
            # Passed layout dir directly (<Locations>/<Track>/<Layout> or standalone dir)
            track_root = track_path.parent
            locations_root = track_root.parent
        else:
            track_root = track_path
            locations_root = track_path.parent

        for ldir in loose_dirs:
            for scn in _pick_valid_scns(ldir):
                aiw = _pick_case_insensitive_file(ldir, ".aiw", stem_hint=scn.stem)
                if aiw is None:
                    continue
                if layout_filter and layout_filter.lower() not in scn.stem.lower() and layout_filter.lower() not in ldir.name.lower():
                    continue
                cam = _pick_case_insensitive_file(ldir, ".cam", stem_hint=scn.stem)
                gdb = _pick_case_insensitive_file(ldir, ".gdb", stem_hint=scn.stem)
                display = _read_gdb_display_name(gdb) or scn.stem
                slug = slugify(f"{track_root.name}_{scn.stem}" if track_root.name.lower() != scn.stem.lower() else scn.stem)
                fallbacks = [explicit_gmt_dir] if explicit_gmt_dir else []
                gmt_dirs = resolve_scn_search_paths(scn, locations_root, fallback_dirs=fallbacks)
                # Also look for common sibling Assets/GMT dirs if SearchPath didn't catch them
                for sib in (
                    track_root / "Assets" / "GMT",
                    track_root / "Assets" / "GMTs",
                    ldir / "Assets" / "GMT",
                    ldir.parent / "Assets" / "GMT",
                ):
                    if sib.is_dir() and sib.resolve() not in gmt_dirs:
                        gmt_dirs.append(sib.resolve())

                cache_dir = cache_root / slug
                out_cam = cam if cam is not None else (ldir / f"{scn.stem}.cam")
                layouts.append(
                    TrackLayout(
                        slug=slug,
                        display_name=display,
                        source_kind="loose",
                        root_dir=track_root,
                        layout_dir=ldir,
                        scn_path=scn,
                        aiw_path=aiw,
                        cam_path=cam,
                        gmt_dirs=gmt_dirs,
                        mas_files=[],
                        cache_dir=cache_dir,
                        default_out_cam=out_cam,
                    )
                )
        return layouts

    # Try .MAS-packed track (dir of .mas or Installed track root with version folder)
    mas_files: list[Path] = []
    if track_path.is_file() and track_path.suffix.lower() == ".mas":
        mas_files = [track_path]
        track_root = track_path.parent
    elif track_path.is_dir():
        mas_files = _resolve_mas_folder(track_path)
        track_root = track_path
    else:
        track_root = track_path.parent

    if not mas_files:
        raise FileNotFoundError(
            f"No loose (.SCN + .AIW) layouts or .MAS archives found under: {track_path}"
        )

    track_slug = slugify(track_root.name)
    extract_dir = cache_root / track_slug / "extracted"
    has_sidecars = bool(_pick_valid_scns(extract_dir) and _pick_case_insensitive_file(extract_dir, ".aiw")) if extract_dir.exists() else False
    if not has_sidecars:
        _extract_layout_sidecars_from_mas(mas_files, extract_dir, modmgr_exe=modmgr_exe)

    scns = _pick_valid_scns(extract_dir) if extract_dir.exists() else []
    if not scns:
        raise RuntimeError(
            f"Unable to extract unencrypted .SCN/.AIW files from .MAS archives in {track_path}. "
            "Encrypted DLC .MAS archives or missing ModMgr.exe are unsupported."
        )

    gmt_extract_dir = cache_root / track_slug / "extracted_gmt"
    for scn in scns:
        aiw = _pick_case_insensitive_file(extract_dir, ".aiw", stem_hint=scn.stem)
        if aiw is None:
            continue
        if layout_filter and layout_filter.lower() not in scn.stem.lower():
            continue
        cam = _pick_case_insensitive_file(extract_dir, ".cam", stem_hint=scn.stem)
        gdb = _pick_case_insensitive_file(extract_dir, ".gdb", stem_hint=scn.stem)
        display = _read_gdb_display_name(gdb) or scn.stem
        slug = slugify(f"{track_root.name}_{scn.stem}" if track_root.name.lower() != scn.stem.lower() else scn.stem)
        cache_dir = cache_root / slug
        layouts.append(
            TrackLayout(
                slug=slug,
                display_name=display,
                source_kind="mas",
                root_dir=track_root,
                layout_dir=extract_dir,
                scn_path=scn,
                aiw_path=aiw,
                cam_path=cam,
                gmt_dirs=[extract_dir, gmt_extract_dir] + ([explicit_gmt_dir] if explicit_gmt_dir else []),
                mas_files=mas_files,
                cache_dir=cache_dir,
                default_out_cam=cache_dir / "export" / f"{scn.stem}.cam",
            )
        )

    if not layouts:
        raise RuntimeError(
            f"Found .SCN files in {track_path} MAS archives, but no matching .AIW layout (filter={layout_filter!r})."
        )
    return layouts


def ensure_mas_gmts_extracted(
    layout: TrackLayout,
    *,
    modmgr_exe: Path | None = None,
    rebuild: bool = False,
) -> list[Path]:
    """Ensure .GMT meshes from MAS archives are extracted to cache/<track>/extracted_gmt."""
    if layout.source_kind != "mas" or not layout.mas_files:
        return layout.gmt_dirs

    gmt_dir = layout.cache_dir.parent / "extracted_gmt"
    if len(layout.gmt_dirs) >= 2 and layout.gmt_dirs[1].name == "extracted_gmt":
        gmt_dir = layout.gmt_dirs[1]

    existing = list(gmt_dir.glob("*.gmt")) if gmt_dir.exists() else []
    if existing and not rebuild:
        return [d for d in layout.gmt_dirs if d.exists()]

    gmt_mas = [
        m
        for m in layout.mas_files
        if not any(tok in m.name.lower() for tok in ("map", "material", "anim"))
    ]
    # Also include anim/other non-map MAS if no GMTs found
    targets = gmt_mas or layout.mas_files
    extracted_count = 0
    for m in targets:
        res = extract_from_mas(m, ("*.gmt",), gmt_dir, modmgr_exe=modmgr_exe)
        extracted_count += len(res)

    if extracted_count == 0 and not any(d.exists() and any(d.glob("*.gmt")) for d in layout.gmt_dirs):
        raise RuntimeError(
            f"No unencrypted .GMT files could be extracted from {layout.mas_files[0].parent}. "
            "Archive may be encrypted DLC or ModMgr.exe could not be located."
        )
    return [d for d in layout.gmt_dirs if d.exists()]


def select_single_layout(
    track_path: Path,
    *,
    layout_filter: str | None = None,
    cache_root: Path = Path("cache"),
    modmgr_exe: Path | None = None,
    explicit_gmt_dir: Path | None = None,
) -> TrackLayout:
    """Resolve a single TrackLayout, raising an informative choice error if ambiguous."""
    layouts = discover_track_layouts(
        track_path,
        cache_root=cache_root,
        modmgr_exe=modmgr_exe,
        layout_filter=layout_filter,
        explicit_gmt_dir=explicit_gmt_dir,
    )
    if not layouts:
        raise FileNotFoundError(f"No matching layouts under {track_path} (filter={layout_filter!r})")
    if len(layouts) == 1:
        return layouts[0]
    if layout_filter:
        exact = [l for l in layouts if l.scn_path.stem.lower() == layout_filter.lower() or l.layout_dir.name.lower() == layout_filter.lower()]
        if len(exact) == 1:
            return exact[0]
    choices = ", ".join(f"{l.scn_path.stem} ({l.layout_dir.name})" for l in layouts)
    raise ValueError(
        f"Multiple layouts found under {track_path}: {choices}. Pass --layout <name> to select one."
    )


def is_rf2_install_root(path: Path) -> bool:
    """Return True if path looks like an rFactor 2 installation root directory."""
    try:
        rp = path.resolve()
    except OSError:
        return False
    return (rp / "ModDev" / "Locations").is_dir() or (rp / "Installed" / "Locations").is_dir()


def resolve_rf2_root_from_path(path: Path | None) -> Path | None:
    """Walk path and its parents to find the containing rFactor 2 install root, if any."""
    if path is None:
        return None
    try:
        rp = path.resolve()
    except OSError:
        return None
    for cand in (rp, *rp.parents):
        if is_rf2_install_root(cand):
            return cand
    return None


def resolve_userdata_cameras_cam_path(
    layout: TrackLayout,
    rf2_root: Path | None = None,
) -> Path | None:
    """Resolve `<rF2_root>/UserData/Cameras/<cam_filename>` for a track layout, or None if no root."""
    root = resolve_rf2_root_from_path(layout.root_dir)
    if root is None and rf2_root is not None and is_rf2_install_root(rf2_root):
        try:
            root = rf2_root.resolve()
        except OSError:
            root = None
    if root is None:
        return None
    cam_filename = layout.cam_path.name if layout.cam_path is not None else f"{layout.scn_path.stem}.cam"
    return root / "UserData" / "Cameras" / cam_filename


_BROADCAST_CUSTOM_CAMS_RE = re.compile(r'("Broadcast Custom Cameras"\s*:\s*)(true|false)', re.I)


def get_broadcast_custom_cameras_status(rf2_root: Path | None) -> dict:
    """Inspect `<rF2_root>/UserData/player/player.json` for the Broadcast Custom Cameras flag."""
    if rf2_root is None:
        return {"player_json": None, "exists": False, "enabled": None}
    pj = rf2_root / "UserData" / "player" / "player.json"
    if not pj.is_file():
        return {"player_json": str(pj), "exists": False, "enabled": None}
    try:
        text = pj.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {"player_json": str(pj), "exists": False, "enabled": None}
    m = _BROADCAST_CUSTOM_CAMS_RE.search(text)
    enabled = (m.group(2).lower() == "true") if m else None
    return {"player_json": str(pj), "exists": True, "enabled": enabled}


def set_broadcast_custom_cameras(rf2_root: Path, enabled: bool = True) -> dict:
    """Toggle `"Broadcast Custom Cameras"` in `<rF2_root>/UserData/player/player.json` in place."""
    pj = rf2_root / "UserData" / "player" / "player.json"
    if not pj.is_file():
        raise FileNotFoundError(f"player.json not found at: {pj}")
    text = pj.read_text(encoding="utf-8", errors="replace")
    val_str = "true" if enabled else "false"
    new_text, count = _BROADCAST_CUSTOM_CAMS_RE.subn(rf"\g<1>{val_str}", text, count=1)
    if count == 0:
        raise ValueError(f'"Broadcast Custom Cameras" key not found in {pj}')
    pj.write_text(new_text, encoding="utf-8")
    status = get_broadcast_custom_cameras_status(rf2_root)
    status["ok"] = True
    return status


def find_rf2_install_roots(explicit_root: Path | None = None) -> list[Path]:
    """Discover rFactor 2 installation folders containing ModDev/Locations or Installed/Locations."""
    candidates: list[Path] = []
    if explicit_root is not None:
        candidates.append(explicit_root)
    env_root = os.environ.get("RF2_ROOT")
    if env_root:
        candidates.append(Path(env_root))

    for drive in string.ascii_uppercase:
        root_drv = Path(f"{drive}:\\")
        try:
            if not root_drv.exists():
                continue
        except OSError:
            continue
        candidates.extend(
            [
                root_drv / "SteamLibrary" / "steamapps" / "common" / "rFactor 2",
                root_drv / "Program Files (x86)" / "Steam" / "steamapps" / "common" / "rFactor 2",
                root_drv / "Steam" / "steamapps" / "common" / "rFactor 2",
                root_drv / "Games" / "rFactor 2",
            ]
        )

    found: list[Path] = []
    seen: set[str] = set()
    for p in candidates:
        try:
            rp = p.resolve()
        except OSError:
            continue
        if not rp.is_dir():
            continue
        if not ((rp / "ModDev" / "Locations").is_dir() or (rp / "Installed" / "Locations").is_dir()):
            continue
        key = str(rp).lower()
        if key not in seen:
            seen.add(key)
            found.append(rp)
    return found


def scan_rf2_tracks(rf2_roots: list[Path]) -> list[dict]:
    """List loose ModDev and .MAS-packed Installed track folders across detected rF2 roots."""
    tracks_out: list[dict] = []
    seen: set[str] = set()
    for root in rf2_roots:
        for rel, kind in ((Path("ModDev") / "Locations", "loose"), (Path("Installed") / "Locations", "mas")):
            loc_dir = root / rel
            if not loc_dir.is_dir():
                continue
            for child in sorted(loc_dir.iterdir(), key=lambda p: p.name.lower()):
                if not child.is_dir() or _is_skipped_dir(child):
                    continue
                key = str(child.resolve()).lower()
                if key in seen:
                    continue
                seen.add(key)
                tracks_out.append(
                    {
                        "name": child.name,
                        "path": str(child),
                        "kind": kind,
                        "root": str(root),
                    }
                )
    return tracks_out


def list_track_layouts_summary(
    track_path: Path,
    *,
    cache_root: Path = Path("cache"),
    modmgr_exe: Path | None = None,
) -> list[dict]:
    """Return lightweight JSON-safe layout summaries for a loose or .MAS track folder."""
    layouts = discover_track_layouts(
        track_path,
        cache_root=cache_root,
        modmgr_exe=modmgr_exe,
    )
    return [
        {
            "slug": l.slug,
            "display_name": l.display_name,
            "layout_name": l.scn_path.stem,
            "source_kind": l.source_kind,
            "has_cam": l.cam_path is not None,
        }
        for l in layouts
    ]


def load_studio_prefs(cache_root: Path = Path("cache")) -> dict:
    """Load persisted studio preferences (recent tracks and optional rF2 root) from cache/."""
    pref_path = cache_root / "studio_prefs.json"
    if not pref_path.exists():
        return {"recent_tracks": [], "rf2_root": None}
    try:
        data = json.loads(pref_path.read_text(encoding="utf-8"))
        recent = [str(p) for p in data.get("recent_tracks", []) if Path(p).exists()]
        return {"recent_tracks": recent[:10], "rf2_root": data.get("rf2_root")}
    except (OSError, ValueError):
        return {"recent_tracks": [], "rf2_root": None}


def save_rf2_root(
    rf2_root: Path,
    *,
    cache_root: Path = Path("cache"),
) -> dict:
    """Persist an rFactor 2 installation root path in cache/studio_prefs.json without dropping recent_tracks."""
    prefs = load_studio_prefs(cache_root)
    prefs["rf2_root"] = str(rf2_root.resolve())
    pref_path = cache_root / "studio_prefs.json"
    pref_path.parent.mkdir(parents=True, exist_ok=True)
    pref_path.write_text(json.dumps(prefs, indent=2), encoding="utf-8")
    return prefs


def save_recent_track(
    track_path: Path,
    *,
    cache_root: Path = Path("cache"),
    rf2_root: Path | None = None,
) -> dict:
    """Record a track folder at the top of cache/studio_prefs.json."""
    prefs = load_studio_prefs(cache_root)
    p_str = str(track_path.resolve())
    recent = [p for p in prefs.get("recent_tracks", []) if p.lower() != p_str.lower()]
    recent.insert(0, p_str)
    prefs["recent_tracks"] = recent[:10]
    if rf2_root is not None:
        prefs["rf2_root"] = str(rf2_root)
    pref_path = cache_root / "studio_prefs.json"
    pref_path.parent.mkdir(parents=True, exist_ok=True)
    pref_path.write_text(json.dumps(prefs, indent=2), encoding="utf-8")
    return prefs


def save_cached_track_meta(layout: TrackLayout, track_path: Path) -> Path:
    """Persist lightweight metadata alongside geom_cache.npz for instant cached-track listing."""
    meta_path = layout.cache_dir / "track_meta.json"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "slug": layout.slug,
        "display_name": layout.display_name,
        "track_path": str(track_path.resolve()),
        "layout_name": layout.scn_path.stem,
        "source_kind": layout.source_kind,
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta_path


def list_cached_tracks(cache_root: Path = Path("cache")) -> list[dict]:
    """List tracks with a prebuilt geom_cache.npz under cache_root without scanning game drives."""
    if not cache_root.exists() or not cache_root.is_dir():
        return []
    prefs = load_studio_prefs(cache_root)
    recent_paths = [Path(p) for p in prefs.get("recent_tracks", []) if Path(p).exists()]

    items: list[tuple[float, dict]] = []
    for child in cache_root.iterdir():
        if not child.is_dir():
            continue
        geom_path = child / "geom_cache.npz"
        if not geom_path.is_file():
            continue
        try:
            mtime = geom_path.stat().st_mtime
        except OSError:
            mtime = 0.0

        meta_path = child / "track_meta.json"
        meta: dict | None = None
        if meta_path.is_file():
            try:
                raw = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    meta = raw
            except (OSError, ValueError):
                meta = None

        track_path_str = ""
        display_name = child.name
        layout_name = ""
        source_kind = "loose"
        updated_at = ""
        if meta is not None:
            cand_path = str(meta.get("track_path") or "").strip()
            if not cand_path or not Path(cand_path).exists():
                continue
            track_path_str = cand_path
            display_name = str(meta.get("display_name") or child.name)
            layout_name = str(meta.get("layout_name") or "")
            source_kind = str(meta.get("source_kind") or "loose")
            updated_at = str(meta.get("updated_at") or "")
        else:
            # Legacy cache dir without track_meta.json: match against recent_tracks by slug prefix
            matched_p: Path | None = None
            for rp in recent_paths:
                rp_slug = slugify(rp.name)
                if child.name == rp_slug or child.name.startswith(rp_slug + "_"):
                    matched_p = rp
                    break
            if matched_p is None:
                continue
            track_path_str = str(matched_p.resolve())
            display_name = matched_p.name
            if child.name.startswith(slugify(matched_p.name) + "_"):
                layout_name = child.name[len(slugify(matched_p.name)) + 1 :]
            if not updated_at and mtime > 0:
                updated_at = datetime.fromtimestamp(mtime, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        has_draft = (child / "studio_edits.json").is_file()
        items.append(
            (
                mtime,
                {
                    "slug": child.name,
                    "display_name": display_name,
                    "track_path": track_path_str,
                    "layout_name": layout_name,
                    "source_kind": source_kind,
                    "has_geom_cache": True,
                    "has_draft": has_draft,
                    "updated_at": updated_at,
                },
            )
        )

    items.sort(key=lambda pair: (pair[1]["updated_at"], pair[0]), reverse=True)
    return [entry for _, entry in items]
