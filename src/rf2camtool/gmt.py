"""Binary rFactor 2 GMT3 mesh reader, track-agnostic SCN classifier, spatial ground/LOS engine, and foliage hints."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import re
import struct
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np

CELL_SIZE = 25.0
KEY_BIAS = 100_000
GEOM_CACHE_VERSION = 6

DEFAULT_GROUND_RE = re.compile(
    r"^(?:racesurface|terrain|vis[-_]?terrain|ground|track_?surface|road|asphalt|gravel|infield|grass|kerb|curb)",
    re.I,
)
DEFAULT_OCCLUDER_RE = re.compile(
    r"(?:^|[_\-\s])(?:bldg|build\w*|house\w*|wall\w*|barrier\w*|armco\w*|guardrail\w*|tirewall\w*|tyrewall\w*|"
    r"pit\w*|garage\w*|grandstand\w*|tribun\w*|bridge\w*|tower\w*|tent\w*|booth\w*|stand\w*|paddock\w*|"
    r"shed\w*|barn\w*|church\w*|castle\w*|tunnel\w*|gantry\w*|cmwall\w*)",
    re.I,
)
DEFAULT_FENCE_RE = re.compile(
    r"(?:^|[_\-\s])(?:fence\w*|safetyfence\w*|catchfence\w*|wirefence\w*|chainlink\w*|"
    r"mesh_?barrier\w*|netting\w*|railing\w*|handrail\w*|grate\w*|guard_?fence\w*|debris_?fence\w*)",
    re.I,
)
DEFAULT_TREE_RE = re.compile(
    r"(?:^|[_\-\s])(?:trees?|treewall\w*|treeline\w*|bush(?:es)?|hedge\w*|foliage\w*|shrub\w*|forest\w*|"
    r"pine\w*|oak\w*|palm\w*|olive\w*|cypress\w*|veg(?:etation)?|flora\w*|bb_?tree\w*)",
    re.I,
)
DEFAULT_CROWD_RE = re.compile(
    r"(?:^|[_\-\s])(?:crowd\w*|spectator\w*|marshal\w*|flagman\w*|flagger\w*|"
    r"starterworker\w*|cornerworker\w*|pitworker\w*|pitofficial\w*|pitcrew\w*|"
    r"teammember\w*|pit_?man\w*|pit_?men\w*|crew\w*|camman\w*|cameraman\w*|"
    r"camfotomen\w*|fotograf\w*|photographer\w*|people\w*|person\w*|mechanic\w*|official\w*)",
    re.I,
)
ANIM_PEOPLE_RE = re.compile(r"\bAnimFile\s*=\s*[^\s]*(?:cw_|sw_|flag|crowd|crew|marshal|worker)", re.I)

SURF_GRASS = 0
SURF_ASPHALT = 1
SURF_KERB = 2
SURF_GRAVEL = 3
SURF_PAINT = 4
SURF_WATER = 5
SURF_CONCRETE = 6

_SURF_WATER_RE = re.compile(r"(?:water|lake|river|pond|sea|ocean)", re.I)
_SURF_PAINT_RE = re.compile(r"(?:whiteline|paint|stripe|roadmark|marking|gridline)", re.I)
_SURF_KERB_RE = re.compile(r"(?:rmbl|rumbl|kerb|curb)", re.I)
_SURF_GRAVEL_RE = re.compile(r"(?:grvl|gravel|sand|dirt|soil|mud|bunker|trap)", re.I)
_SURF_CONCRETE_RE = re.compile(r"(?:pit|cnc|conc|safe|runoff|paddock|side\d*|verge|walk|apron)", re.I)
_SURF_ASPHALT_RE = re.compile(r"(?:road|asph|tarmac|racesurface|track_?surface|pave|street)", re.I)


def classify_surface_material(mat_name: str, fallback_name: str = "") -> int:
    """Map a GMT3 material name (or mesh filename fallback) to a surface ID."""
    for cand in (mat_name, fallback_name):
        s = (cand or "").strip()
        if not s:
            continue
        if _SURF_WATER_RE.search(s):
            return SURF_WATER
        if _SURF_PAINT_RE.search(s):
            return SURF_PAINT
        if _SURF_KERB_RE.search(s):
            return SURF_KERB
        if _SURF_GRAVEL_RE.search(s):
            return SURF_GRAVEL
        if _SURF_CONCRETE_RE.search(s):
            return SURF_CONCRETE
        if _SURF_ASPHALT_RE.search(s):
            return SURF_ASPHALT
    return SURF_GRASS

SKIP_INSTANCE_RE = re.compile(
    r"^(?:invisible|xpit|xsector|xfinish|sky|horizon|trackmain_al)",
    re.I,
)
SKIP_OCCLUDER_PART_RE = re.compile(r"(?:pedestrian|window|downpipe|lamp|post|pole|cone|pylon)", re.I)


def _pack_cell(cx: np.ndarray | int, cz: np.ndarray | int) -> np.ndarray | int:
    return ((np.asarray(cx, dtype=np.int64) + KEY_BIAS) << 20) | (np.asarray(cz, dtype=np.int64) + KEY_BIAS)


def read_gmt_bbox(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read world-space AABB (bmin, bmax) from a GMT3 header (bytes 200..224)."""
    with path.open("rb") as fh:
        fh.seek(200)
        raw = fh.read(24)
    if len(raw) < 24:
        raise ValueError(f"GMT header too short: {path}")
    vals = struct.unpack("<6f", raw)
    return np.array(vals[:3], dtype=np.float32), np.array(vals[3:], dtype=np.float32)


def _parse_gmt_submeshes_with_mats(data: bytes, nv: int, ni: int) -> list[tuple[int, int, int, int, int]]:
    """Parse GMT3 submesh table (if valid) into (s_nv, s_ni, base_v, base_i, mat_idx) records."""
    nsub = struct.unpack_from("<I", data, 332)[0]
    table_off = 888
    rec_stride = 156
    if nsub < 1 or table_off + nsub * rec_stride > len(data):
        return []

    submeshes: list[tuple[int, int, int, int, int]] = []
    sum_nv = 0
    sum_ni = 0
    for s in range(nsub):
        w = struct.unpack_from("<10I", data, table_off + s * rec_stride)
        s_nv, s_ni, base_v, base_i, mat_idx = w[1], w[3], w[6], w[8], w[9]
        if base_v + s_nv > nv or base_i + s_ni > ni or (s_ni % 3) != 0:
            return []
        submeshes.append((s_nv, s_ni, base_v, base_i, mat_idx))
        sum_nv += s_nv
        sum_ni += s_ni

    if sum_nv != nv or sum_ni != ni:
        return []
    return submeshes


def _parse_gmt_submeshes(data: bytes, nv: int, ni: int) -> list[tuple[int, int, int, int]]:
    """Parse GMT3 submesh table (if valid) into (s_nv, s_ni, base_v, base_i) records."""
    return [(a, b, c, d) for a, b, c, d, _m in _parse_gmt_submeshes_with_mats(data, nv, ni)]


def _parse_gmt_material_names(data: bytes, end_off: int) -> list[str]:
    """Read GMT3 material names from the trailing material table after `end_off`."""
    if end_off <= 0 or end_off + 4 > len(data):
        return []
    tail = data[end_off:]
    nmat = struct.unpack_from("<I", tail, 0)[0]
    if nmat == 0 or nmat > 512:
        return []
    names: list[str] = []
    off = 4
    for _ in range(nmat):
        if off + 260 > len(tail):
            break
        name = tail[off : off + 64].split(b"\x00", 1)[0].decode("latin-1", "replace").strip()
        ntex = struct.unpack_from("<I", tail, off + 256)[0]
        if ntex > 64:
            break
        names.append(name)
        off += 260 + ntex * 180
    return names


def _read_gmt_raw_buffers_with_layout(
    path: Path,
) -> tuple[bytes, np.ndarray, np.ndarray, int, int, int, int, int, int, int, list[tuple[int, int, int, int]]]:
    """Read raw GMT3 bytes plus decoded vertex/index buffers and binary layout offsets."""
    empty = (
        b"",
        np.empty((0, 0), dtype=np.float32),
        np.empty((0, 3), dtype=np.int32),
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        [],
    )
    data = path.read_bytes()
    if len(data) < 368:
        return empty

    u0, u1 = struct.unpack_from("<2I", data, 0)
    end_off = 4 + u0
    if end_off > len(data) or end_off < 368:
        return empty

    nv, voff, ni, ioff = struct.unpack_from("<4I", data, 316)
    if nv == 0 or ni < 3 or (ni % 3) != 0 or ioff <= voff:
        return empty

    vert_bytes = ioff - voff
    if vert_bytes % nv != 0:
        return empty
    stride = vert_bytes // nv
    if stride < 12 or (stride % 4) != 0:
        return empty

    b_vals = struct.unpack_from("<6f", data, 200)
    bmin = np.array(b_vals[:3], dtype=np.float32)
    bmax = np.array(b_vals[3:], dtype=np.float32)
    has_bbox = bool(
        np.all(np.isfinite(bmin)) and np.all(np.isfinite(bmax)) and (np.any(bmin != 0) or np.any(bmax != 0))
    )

    submeshes = _parse_gmt_submeshes(data, nv, ni)
    idx_size = 4 if (u1 & 0x100) else (4 if (nv > 65535 and len(submeshes) <= 1) else 2)
    alt_sz = 2 if idx_size == 4 else 4

    raw_cands: list[tuple[int, int, int]] = []
    for isz in (idx_size, alt_sz):
        d_vs, d_is = 4 + voff, 4 + ioff
        if 368 <= d_vs and d_is > d_vs and d_is + ni * isz <= end_off:
            raw_cands.append((d_vs, d_is, isz))
        e_is = end_off - ni * isz
        e_vs = e_is - nv * stride
        if e_vs >= 368 and e_is > e_vs:
            raw_cands.append((e_vs, e_is, isz))

    cands: list[tuple[int, int, int]] = []
    seen_cands: set[tuple[int, int, int]] = set()
    for c in raw_cands:
        if c not in seen_cands:
            seen_cands.add(c)
            cands.append(c)

    best: tuple[float, np.ndarray, np.ndarray, int, int, int] | None = None
    n_floats = stride // 4
    for vert_start, idx_start, isz in cands:
        v_raw = np.frombuffer(data, dtype="<f4", count=nv * n_floats, offset=vert_start).reshape(nv, n_floats)
        xyz = v_raw[:, :3]
        if not np.all(np.isfinite(xyz)) or float(np.max(np.abs(xyz))) > 1e6:
            continue

        i_dtype = "<u4" if isz == 4 else "<u2"
        idx = np.frombuffer(data, dtype=i_dtype, count=ni, offset=idx_start).astype(np.int32, copy=True)

        if len(submeshes) > 1:
            is_local = True
            for s_nv, s_ni, _base_v, base_i in submeshes:
                if s_ni == 0:
                    continue
                if int(idx[base_i : base_i + s_ni].max()) >= s_nv:
                    is_local = False
                    break
            if is_local:
                for _s_nv, s_ni, base_v, base_i in submeshes:
                    if s_ni > 0 and base_v > 0:
                        idx[base_i : base_i + s_ni] += base_v

        if idx.size == 0 or int(idx.max()) >= nv:
            continue

        if has_bbox:
            bbox_err = float(max(np.max(np.abs(xyz.min(axis=0) - bmin)), np.max(np.abs(xyz.max(axis=0) - bmax))))
        else:
            bbox_err = 0.0

        tris = np.ascontiguousarray(idx.reshape(-1, 3), dtype=np.int32)
        if best is None or bbox_err < best[0]:
            best = (bbox_err, v_raw, tris, vert_start, idx_start, isz)
        if bbox_err < 0.05:
            break

    if best is None:
        return empty
    return data, best[1], best[2], stride, best[3], best[4], best[5], end_off, nv, ni, submeshes


def _read_gmt_raw_buffers(path: Path) -> tuple[np.ndarray, np.ndarray, int]:
    """Return full float vertex buffer (nv, stride//4), triangle indices (M, 3), and byte stride."""
    _data, v_raw, tris, stride, *_rest = _read_gmt_raw_buffers_with_layout(path)
    return v_raw, tris, stride


def read_gmt_mesh(path: Path, pos_offset: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Decode vertices (N, 3) float32 and triangle indices (M, 3) int32 from unencrypted GMT3."""
    v_raw, tris, _stride = _read_gmt_raw_buffers(path)
    if v_raw.size == 0 or tris.size == 0:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.int32)
    verts = np.ascontiguousarray(v_raw[:, :3], dtype=np.float32)
    if pos_offset is not None and np.any(pos_offset != 0):
        verts = verts + pos_offset.astype(np.float32)[None, :]
    return verts, tris


def read_gmt_mesh_with_surfaces(
    path: Path, pos_offset: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode GMT3 mesh plus per-triangle surface material IDs from submesh/material tables."""
    data, v_raw, tris, _stride, _vs, _is, _isz, end_off, nv, ni, _subs = _read_gmt_raw_buffers_with_layout(path)
    if v_raw.size == 0 or tris.size == 0:
        return (
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.int32),
            np.empty(0, dtype=np.uint8),
        )
    verts = np.ascontiguousarray(v_raw[:, :3], dtype=np.float32)
    if pos_offset is not None and np.any(pos_offset != 0):
        verts = verts + pos_offset.astype(np.float32)[None, :]

    fallback_surf = classify_surface_material(path.stem)
    surf_ids = np.full(len(tris), fallback_surf, dtype=np.uint8)
    mat_names = _parse_gmt_material_names(data, end_off)
    if mat_names:
        sub_mats = _parse_gmt_submeshes_with_mats(data, nv, ni)
        if sub_mats:
            for _snv, s_ni, _bv, base_i, mat_idx in sub_mats:
                if s_ni <= 0:
                    continue
                t0 = base_i // 3
                t1 = min(len(tris), (base_i + s_ni) // 3)
                if t1 > t0 and 0 <= mat_idx < len(mat_names):
                    surf_ids[t0:t1] = classify_surface_material(mat_names[mat_idx], path.stem)
        else:
            surf_ids.fill(classify_surface_material(mat_names[0], path.stem))
    return verts, tris, surf_ids


def _cluster_decimate_mesh(
    verts: np.ndarray,
    tris: np.ndarray,
    max_tris: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Reduce triangle count via 3D vertex-grid clustering so connected meshes stay intact."""
    if len(tris) <= max_tris or len(verts) == 0:
        return verts, tris

    bmin = verts.min(axis=0)
    bmax = verts.max(axis=0)
    diag = float(np.linalg.norm(bmax - bmin))
    if diag <= 1e-4:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.int32)

    n_cells = max(4, int(round(math.sqrt(max(1, max_tris)) * 1.4)))
    cur_verts, cur_tris = verts, tris
    for _ in range(6):
        cell_sz = max(diag / max(4, n_cells), 1e-4)
        q = np.floor((verts - bmin[None, :]) / cell_sz).astype(np.int64)
        _, inv = np.unique(q, axis=0, return_inverse=True)
        n_clust = int(inv.max()) + 1
        counts = np.bincount(inv, minlength=n_clust).astype(np.float32)
        wx = np.bincount(inv, weights=verts[:, 0], minlength=n_clust) / np.maximum(counts, 1.0)
        wy = np.bincount(inv, weights=verts[:, 1], minlength=n_clust) / np.maximum(counts, 1.0)
        wz = np.bincount(inv, weights=verts[:, 2], minlength=n_clust) / np.maximum(counts, 1.0)
        w_verts = np.column_stack([wx, wy, wz]).astype(np.float32)

        remapped = inv[tris]
        non_deg = (
            (remapped[:, 0] != remapped[:, 1])
            & (remapped[:, 1] != remapped[:, 2])
            & (remapped[:, 0] != remapped[:, 2])
        )
        remapped = remapped[non_deg]
        if len(remapped) == 0:
            break

        tri_keys = np.sort(remapped, axis=1)
        _, uniq_idx = np.unique(tri_keys, axis=0, return_index=True)
        remapped = np.ascontiguousarray(remapped[np.sort(uniq_idx)], dtype=np.int32)

        cur_verts, cur_tris = w_verts, remapped
        if len(cur_tris) <= max_tris or n_cells <= 4:
            break
        n_cells = max(4, int(n_cells * 0.72))

    if len(cur_tris) > 0:
        uniq_v, v_inv = np.unique(cur_tris, return_inverse=True)
        cur_verts = np.ascontiguousarray(cur_verts[uniq_v], dtype=np.float32)
        cur_tris = np.ascontiguousarray(v_inv.reshape(-1, 3), dtype=np.int32)
    return cur_verts, cur_tris


def read_gmt_simplified_mesh(
    path: Path,
    pos_offset: np.ndarray | None = None,
    *,
    max_tris: int = 1200,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode and vertex-cluster-decimate a GMT3 mesh into a compact non-degenerate mesh."""
    verts, tris = read_gmt_mesh(path, pos_offset=pos_offset)
    if len(verts) == 0 or len(tris) == 0:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.int32)

    orig_tri_count = len(tris)
    v0, v1, v2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    keep = areas >= 1e-4
    if not np.any(keep):
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.int32)
    tris = tris[keep]

    if len(tris) > max_tris:
        verts, tris = _cluster_decimate_mesh(verts, tris, max_tris)
    elif len(tris) < orig_tri_count:
        uniq_v, inv = np.unique(tris, return_inverse=True)
        verts = np.ascontiguousarray(verts[uniq_v], dtype=np.float32)
        tris = np.ascontiguousarray(inv.reshape(-1, 3), dtype=np.int32)
    return verts, tris


def read_gmt_tree_data(
    path: Path,
    pos_offset: np.ndarray | None = None,
    *,
    max_tris: int = 4000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode a tree GMT into either decimated 3D triangles or billboard descriptors (B, 5)."""
    v_raw, tris, stride = _read_gmt_raw_buffers(path)
    empty_v = np.empty((0, 3), dtype=np.float32)
    empty_t = np.empty((0, 3), dtype=np.int32)
    empty_b = np.empty((0, 5), dtype=np.float32)
    if v_raw.size == 0 or tris.size == 0:
        return empty_v, empty_t, empty_b

    verts = np.ascontiguousarray(v_raw[:, :3], dtype=np.float32)
    if pos_offset is not None and np.any(pos_offset != 0):
        verts = verts + pos_offset.astype(np.float32)[None, :]

    v0, v1, v2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    is_billboard = len(areas) > 0 and float(np.mean(areas < 1e-4)) > 0.70

    if not is_billboard:
        if len(tris) > max_tris:
            verts, tris = _cluster_decimate_mesh(verts, tris, max_tris)
        return verts, tris, empty_b

    # Collapsed camera-facing quads: group by rounded XYZ anchor and extract real (half_w, height)
    rounded = np.round(verts, 2)
    _, inv = np.unique(rounded, axis=0, return_inverse=True)
    n_groups = int(inv.max()) + 1 if len(inv) else 0
    order = np.argsort(inv, kind="mergesort")
    sorted_inv = inv[order]
    sorted_vraw = v_raw[order]
    sorted_xyz = verts[order]

    _, starts, counts = np.unique(sorted_inv, return_index=True, return_counts=True)
    billboards = np.empty((n_groups, 5), dtype=np.float32)
    has_extents = stride >= 24 and v_raw.shape[1] >= 6

    for gi in range(len(starts)):
        s = int(starts[gi])
        c = int(counts[gi])
        anchor = sorted_xyz[s]
        hw = 3.5
        hh = 9.0
        if has_extents:
            chan_w = np.abs(sorted_vraw[s : s + c, -2])
            chan_h = sorted_vraw[s : s + c, -1]
            raw_hw = float(np.max(chan_w)) if len(chan_w) else 0.0
            raw_hh = float(np.max(chan_h)) if len(chan_h) else 0.0
            if 1.0 <= raw_hw <= 25.0 and 2.0 <= raw_hh <= 45.0:
                hw = float(np.clip(raw_hw, 1.2, 16.0))
                hh = float(np.clip(raw_hh, 2.5, 32.0))
        billboards[gi] = [anchor[0], anchor[1], anchor[2], hw, hh]

    return empty_v, empty_t, billboards


def _dedup_billboards(raw_bb: np.ndarray, dedup_cell: float = 2.0) -> np.ndarray:
    """Deduplicate billboard tree entries on an XZ grid, keeping the tallest per cell."""
    if len(raw_bb) == 0:
        return np.empty((0, 5), dtype=np.float32)
    cells = np.floor(raw_bb[:, [0, 2]] / dedup_cell).astype(np.int64)
    keys = _pack_cell(cells[:, 0], cells[:, 1])
    # Sort descending by height so unique(return_index) keeps tallest tree per cell
    order = np.argsort(-raw_bb[:, 4], kind="mergesort")
    s_bb = raw_bb[order]
    s_keys = keys[order]
    _, uniq_idx = np.unique(s_keys, return_index=True)
    return np.ascontiguousarray(s_bb[np.sort(uniq_idx)], dtype=np.float32)


def _build_gmt_lookup(gmt_dirs: Iterable[Path]) -> dict[str, Path]:
    lookup: dict[str, Path] = {}
    for d in gmt_dirs:
        if not d.exists() or not d.is_dir():
            continue
        for p in d.iterdir():
            if p.is_file() and p.suffix.lower() == ".gmt":
                key = p.name.lower()
                if key not in lookup:
                    lookup[key] = p
    return lookup


def _parse_lod_out(line: str) -> float:
    m = re.search(r"\bLODOut\s*=\s*\(\s*([-+0-9.eE]+)", line, re.I)
    return float(m.group(1)) if m else 0.0


def _parse_lod_in(line: str) -> float:
    m = re.search(r"\bLODIn\s*=\s*\(\s*([-+0-9.eE]+)", line, re.I)
    return float(m.group(1)) if m else 0.0


def _parse_pos_offset(body: str) -> np.ndarray:
    m = re.search(r"^\s*Pos\s*=\s*\(\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*\)", body, re.I | re.M)
    if not m:
        return np.zeros(3, dtype=np.float32)
    return np.array([float(m.group(1)), float(m.group(2)), float(m.group(3))], dtype=np.float32)


def classify_scn_meshes(
    scn_path: Path,
    gmt_dirs: Path | list[Path],
    *,
    ground_re: re.Pattern[str] = DEFAULT_GROUND_RE,
    occluder_re: re.Pattern[str] = DEFAULT_OCCLUDER_RE,
    fence_re: re.Pattern[str] = DEFAULT_FENCE_RE,
    tree_re: re.Pattern[str] = DEFAULT_TREE_RE,
    crowd_re: re.Pattern[str] = DEFAULT_CROWD_RE,
) -> dict[str, list[tuple[Path, np.ndarray]]]:
    """Parse an rF2 .SCN and classify GMTs into ground, buildings, fences, crowds, trees, and props."""
    dirs = [gmt_dirs] if isinstance(gmt_dirs, Path) else list(gmt_dirs)
    gmt_lookup = _build_gmt_lookup(dirs)

    text = scn_path.read_text(encoding="latin-1", errors="replace")
    instances = re.findall(r"Instance=([^\s{]+)\s*\{([^}]*)\}", text, re.S)

    ground: list[tuple[Path, np.ndarray]] = []
    buildings: list[tuple[Path, np.ndarray]] = []
    fences: list[tuple[Path, np.ndarray]] = []
    crowds: list[tuple[Path, np.ndarray]] = []
    trees: list[tuple[Path, np.ndarray]] = []
    props: list[tuple[Path, np.ndarray]] = []
    seen: set[tuple[str, tuple[float, float, float]]] = set()

    def _lowest_lod_key(item: tuple[Path, str]) -> tuple[float, int, float]:
        p, line = item
        pnl = p.name.lower()
        is_low_name = 1 if any(tok in pnl for tok in ("2d", "bb", "billboard", "low", "lod")) else 0
        lod_out = _parse_lod_out(line)
        lod_in = _parse_lod_in(line)
        try:
            fsize = -float(p.stat().st_size)
        except OSError:
            fsize = 0.0
        return (lod_out + lod_in * 0.1, is_low_name, fsize)

    for name, body in instances:
        if re.search(r"\bRender\s*=\s*False\b", body, re.I):
            continue
        nl = name.lower()
        if SKIP_INSTANCE_RE.search(nl):
            continue

        pos_off = _parse_pos_offset(body)
        pos_key = (round(float(pos_off[0]), 2), round(float(pos_off[1]), 2), round(float(pos_off[2]), 2))

        mesh_lines: list[tuple[Path, str]] = []
        for line in body.splitlines():
            if "MeshFile=" not in line:
                continue
            m = re.search(r"MeshFile=([^\s]+)", line)
            if not m:
                continue
            fn = Path(m.group(1).replace("\\", "/")).name.lower()
            p = gmt_lookup.get(fn)
            if p is not None and p.exists():
                mesh_lines.append((p, line))

        if not mesh_lines:
            continue

        is_tree = bool(tree_re.search(nl))
        is_anim_person = bool(ANIM_PEOPLE_RE.search(body))
        is_crowd = (bool(crowd_re.search(nl)) or is_anim_person) and not is_tree
        is_ground_name = bool(ground_re.search(nl))
        is_fence_name = bool(fence_re.search(nl))
        is_bldg_name = bool(occluder_re.search(nl))
        is_hat_any = any(re.search(r"\bHATTarget\s*=\s*True\b", ln, re.I) for _, ln in mesh_lines)
        is_coll_any = any(re.search(r"\bCollTarget\s*=\s*True\b", ln, re.I) for _, ln in mesh_lines)
        skip_occl = bool(SKIP_OCCLUDER_PART_RE.search(nl))

        # Multi-MeshFile LOD selection per Instance
        if is_tree and len(mesh_lines) > 1:
            selected = [max(mesh_lines, key=_lowest_lod_key)]
        elif not is_crowd and len(mesh_lines) > 1 and (
            is_hat_any or is_ground_name or (is_coll_any and not skip_occl) or (is_bldg_name and not skip_occl) or is_fence_name
        ):
            # Prefer highest detail HAT/CollTarget or lowest LODIn
            selected = sorted(
                mesh_lines,
                key=lambda it: (
                    0 if re.search(r"\b(?:HATTarget|CollTarget)\s*=\s*True\b", it[1], re.I) else 1,
                    _parse_lod_in(it[1]),
                ),
            )[:1]
        elif not is_crowd and len(mesh_lines) > 1:
            selected = [max(mesh_lines, key=_lowest_lod_key)]
        else:
            selected = mesh_lines

        for p, line in selected:
            sk = (p.name.lower(), pos_key)
            if sk in seen:
                continue

            is_hat = bool(re.search(r"\bHATTarget\s*=\s*True\b", line, re.I))
            is_coll = bool(re.search(r"\bCollTarget\s*=\s*True\b", line, re.I))

            if nl.startswith("racesurface") and not is_hat:
                continue

            is_ground = is_hat or (bool(ground_re.search(nl)) and not nl.startswith("racesurface"))
            is_crowd_item = is_crowd or (not is_ground and not is_tree and bool(crowd_re.search(p.stem.lower())))
            is_fence = (not is_ground and not is_tree and not is_crowd_item) and (
                is_fence_name or bool(fence_re.search(p.stem.lower()))
            )
            is_bldg = (not is_ground and not is_tree and not is_crowd_item and not is_fence) and (
                (is_coll and not skip_occl)
                or (bool(occluder_re.search(nl)) and not skip_occl)
            )

            if is_ground:
                seen.add(sk)
                ground.append((p, pos_off))
            elif is_tree:
                seen.add(sk)
                trees.append((p, pos_off))
            elif is_crowd_item:
                seen.add(sk)
                crowds.append((p, pos_off))
            elif is_fence:
                seen.add(sk)
                fences.append((p, pos_off))
            elif is_bldg:
                seen.add(sk)
                buildings.append((p, pos_off))
            else:
                seen.add(sk)
                props.append((p, pos_off))

    return {"ground": ground, "buildings": buildings, "fences": fences, "crowds": crowds, "trees": trees, "props": props}


def extract_crowd_anchors(crowd_entries: list[tuple[Path, np.ndarray]], dedup_cell: float = 1.5) -> np.ndarray:
    """Extract deduplicated world-space (x, y, z) spectator anchor points from crowd meshes."""
    raw_pts: list[np.ndarray] = []
    for p, pos_off in crowd_entries:
        verts, _ = read_gmt_mesh(p, pos_offset=pos_off)
        if len(verts) == 0:
            continue
        rounded = np.round(verts, 2)
        _, uniq_idx = np.unique(rounded, axis=0, return_index=True)
        raw_pts.append(verts[uniq_idx])

    if not raw_pts:
        return np.empty((0, 3), dtype=np.float32)

    all_pts = np.vstack(raw_pts).astype(np.float32, copy=False)
    cells = np.floor(all_pts[:, [0, 2]] / dedup_cell).astype(np.int64)
    cell_keys = _pack_cell(cells[:, 0], cells[:, 1])
    order = np.argsort(all_pts[:, 1])
    sorted_pts = all_pts[order]
    sorted_keys = cell_keys[order]
    _, first_idx = np.unique(sorted_keys, return_index=True)
    return np.ascontiguousarray(sorted_pts[np.sort(first_idx)], dtype=np.float32)


def _build_point_grid(pts_xz: np.ndarray, cell_size: float = CELL_SIZE) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build 2D CSR spatial index over XZ points (e.g., tree billboards)."""
    if len(pts_xz) == 0:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
        )
    cells = np.floor(pts_xz / cell_size).astype(np.int64)
    keys = _pack_cell(cells[:, 0], cells[:, 1])
    order = np.argsort(keys, kind="mergesort")
    sorted_keys = keys[order]
    uniq_keys, starts, counts = np.unique(sorted_keys, return_index=True, return_counts=True)
    return (
        uniq_keys.astype(np.int64),
        starts.astype(np.int64),
        counts.astype(np.int32),
        order.astype(np.int32),
    )


def _build_spatial_grid(
    verts: np.ndarray,
    tris: np.ndarray,
    cell_size: float = CELL_SIZE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if len(tris) == 0 or len(verts) == 0:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
        )

    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    min_xz = np.minimum(np.minimum(v0[:, [0, 2]], v1[:, [0, 2]]), v2[:, [0, 2]])
    max_xz = np.maximum(np.maximum(v0[:, [0, 2]], v1[:, [0, 2]]), v2[:, [0, 2]])

    c0 = np.floor(min_xz / cell_size).astype(np.int64)
    c1 = np.floor(max_xz / cell_size).astype(np.int64)
    span = (c1[:, 0] - c0[:, 0] + 1) * (c1[:, 1] - c0[:, 1] + 1)

    single_mask = span == 1
    single_ids = np.nonzero(single_mask)[0].astype(np.int32)
    single_keys = _pack_cell(c0[single_mask, 0], c0[single_mask, 1])

    key_chunks: list[np.ndarray] = [single_keys]
    id_chunks: list[np.ndarray] = [single_ids]

    dx1 = (c1[:, 0] - c0[:, 0])
    dz1 = (c1[:, 1] - c0[:, 1])
    small_2x1 = (dx1 == 1) & (dz1 == 0)
    if np.any(small_2x1):
        ids_21 = np.nonzero(small_2x1)[0].astype(np.int32)
        cx_a, cz_a = c0[small_2x1, 0], c0[small_2x1, 1]
        key_chunks.extend([_pack_cell(cx_a, cz_a), _pack_cell(cx_a + 1, cz_a)])
        id_chunks.extend([ids_21, ids_21])

    small_1x2 = (dx1 == 0) & (dz1 == 1)
    if np.any(small_1x2):
        ids_12 = np.nonzero(small_1x2)[0].astype(np.int32)
        cx_a, cz_a = c0[small_1x2, 0], c0[small_1x2, 1]
        key_chunks.extend([_pack_cell(cx_a, cz_a), _pack_cell(cx_a, cz_a + 1)])
        id_chunks.extend([ids_12, ids_12])

    small_2x2 = (dx1 == 1) & (dz1 == 1)
    if np.any(small_2x2):
        ids_22 = np.nonzero(small_2x2)[0].astype(np.int32)
        cx_a, cz_a = c0[small_2x2, 0], c0[small_2x2, 1]
        key_chunks.extend([
            _pack_cell(cx_a, cz_a),
            _pack_cell(cx_a + 1, cz_a),
            _pack_cell(cx_a, cz_a + 1),
            _pack_cell(cx_a + 1, cz_a + 1),
        ])
        id_chunks.extend([ids_22, ids_22, ids_22, ids_22])

    multi_mask = (span > 1) & (span <= 400) & ~(small_2x1 | small_1x2 | small_2x2)
    multi_idxs = np.nonzero(multi_mask)[0]

    for tid in multi_idxs:
        cx0, cz0 = int(c0[tid, 0]), int(c0[tid, 1])
        cx1, cz1 = int(c1[tid, 0]), int(c1[tid, 1])
        cxs = np.arange(cx0, cx1 + 1, dtype=np.int64)
        czs = np.arange(cz0, cz1 + 1, dtype=np.int64)
        gx, gz = np.meshgrid(cxs, czs, indexing="ij")
        ks = _pack_cell(gx.ravel(), gz.ravel())
        key_chunks.append(ks)
        id_chunks.append(np.full(len(ks), tid, dtype=np.int32))

    all_keys = np.concatenate(key_chunks)
    all_ids = np.concatenate(id_chunks)

    order = np.argsort(all_keys, kind="mergesort")
    sorted_keys = all_keys[order]
    sorted_ids = all_ids[order]

    uniq_keys, starts, counts = np.unique(sorted_keys, return_index=True, return_counts=True)
    return (
        uniq_keys.astype(np.int64),
        starts.astype(np.int64),
        counts.astype(np.int32),
        sorted_ids.astype(np.int32),
    )


def _lookup_csr_cell(
    keys: np.ndarray,
    starts: np.ndarray,
    counts: np.ndarray,
    ids: np.ndarray,
    cx: int,
    cz: int,
) -> np.ndarray:
    if len(keys) == 0:
        return np.empty(0, dtype=np.int32)
    key = ((int(cx) + KEY_BIAS) << 20) | (int(cz) + KEY_BIAS)
    idx = int(np.searchsorted(keys, key))
    if idx < len(keys) and keys[idx] == key:
        s = int(starts[idx])
        c = int(counts[idx])
        return ids[s : s + c]
    return np.empty(0, dtype=np.int32)


def _lookup_csr_box(
    keys: np.ndarray,
    starts: np.ndarray,
    counts: np.ndarray,
    ids: np.ndarray,
    cell_size: float,
    x0: float,
    x1: float,
    z0: float,
    z1: float,
) -> np.ndarray:
    if len(keys) == 0:
        return np.empty(0, dtype=np.int32)
    cx0 = int(math.floor(x0 / cell_size))
    cx1 = int(math.floor(x1 / cell_size))
    cz0 = int(math.floor(z0 / cell_size))
    cz1 = int(math.floor(z1 / cell_size))
    cxs = np.arange(cx0, cx1 + 1, dtype=np.int64)
    czs = np.arange(cz0, cz1 + 1, dtype=np.int64)
    gx, gz = np.meshgrid(cxs, czs, indexing="ij")
    qkeys = _pack_cell(gx.ravel(), gz.ravel())
    idxs = np.searchsorted(keys, qkeys)
    valid = (idxs < len(keys)) & (keys[np.minimum(idxs, len(keys) - 1)] == qkeys)
    if not np.any(valid):
        return np.empty(0, dtype=np.int32)
    chunks = [ids[int(starts[i]) : int(starts[i] + counts[i])] for i in idxs[valid]]
    if len(chunks) == 1:
        return chunks[0]
    return np.unique(np.concatenate(chunks))


class SpatialTrackGeometry:
    """2D CSR spatial grid over ground, building, and lowest-LOD foliage meshes."""

    def __init__(
        self,
        verts: np.ndarray,
        tris: np.ndarray,
        n_ground_tris: int,
        crowd_pts: np.ndarray,
        grid_keys: np.ndarray,
        grid_starts: np.ndarray,
        grid_counts: np.ndarray,
        grid_tri_ids: np.ndarray,
        cell_size: float = CELL_SIZE,
        tree_verts: np.ndarray | None = None,
        tree_tris: np.ndarray | None = None,
        tree_billboards: np.ndarray | None = None,
        tree_tri_grid: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
        tree_bb_grid: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
        prop_verts: np.ndarray | None = None,
        prop_tris: np.ndarray | None = None,
        prop_tri_grid: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
        n_solid_tris: int | None = None,
        ground_surf: np.ndarray | None = None,
    ) -> None:
        self.verts = verts
        self.tris = tris
        self.n_ground_tris = int(n_ground_tris)
        self.n_solid_tris = len(tris) if n_solid_tris is None else int(n_solid_tris)
        if ground_surf is not None and len(ground_surf) == self.n_ground_tris:
            self.ground_surf = np.ascontiguousarray(ground_surf, dtype=np.uint8)
        else:
            self.ground_surf = np.full(self.n_ground_tris, SURF_GRASS, dtype=np.uint8)
        self.crowd_pts = crowd_pts
        self.grid_keys = grid_keys
        self.grid_starts = grid_starts
        self.grid_counts = grid_counts
        self.grid_tri_ids = grid_tri_ids
        self.cell_size = float(cell_size)

        if len(tris) > 0 and len(verts) > 0:
            v0 = verts[tris[:, 0]]
            v1 = verts[tris[:, 1]]
            v2 = verts[tris[:, 2]]
            self.tri_min = np.minimum(np.minimum(v0, v1), v2)
            self.tri_max = np.maximum(np.maximum(v0, v1), v2)
            self.tri_v0 = np.ascontiguousarray(v0, dtype=np.float32)
            self.tri_e1 = np.ascontiguousarray(v1 - v0, dtype=np.float32)
            self.tri_e2 = np.ascontiguousarray(v2 - v0, dtype=np.float32)
        else:
            self.tri_min = np.empty((0, 3), dtype=np.float32)
            self.tri_max = np.empty((0, 3), dtype=np.float32)
            self.tri_v0 = np.empty((0, 3), dtype=np.float32)
            self.tri_e1 = np.empty((0, 3), dtype=np.float32)
            self.tri_e2 = np.empty((0, 3), dtype=np.float32)

        self.tree_verts = (
            tree_verts.astype(np.float32, copy=False)
            if tree_verts is not None and len(tree_verts)
            else np.empty((0, 3), dtype=np.float32)
        )
        self.tree_tris = (
            tree_tris.astype(np.int32, copy=False)
            if tree_tris is not None and len(tree_tris)
            else np.empty((0, 3), dtype=np.int32)
        )
        self.tree_billboards = (
            tree_billboards.astype(np.float32, copy=False)
            if tree_billboards is not None and len(tree_billboards)
            else np.empty((0, 5), dtype=np.float32)
        )

        if len(self.tree_tris) > 0 and len(self.tree_verts) > 0:
            tv0 = self.tree_verts[self.tree_tris[:, 0]]
            tv1 = self.tree_verts[self.tree_tris[:, 1]]
            tv2 = self.tree_verts[self.tree_tris[:, 2]]
            self.tree_tri_min = np.minimum(np.minimum(tv0, tv1), tv2)
            self.tree_tri_max = np.maximum(np.maximum(tv0, tv1), tv2)
            self.tree_tri_mids = 0.5 * (self.tree_tri_min + self.tree_tri_max)
        else:
            self.tree_tri_min = np.empty((0, 3), dtype=np.float32)
            self.tree_tri_max = np.empty((0, 3), dtype=np.float32)
            self.tree_tri_mids = np.empty((0, 3), dtype=np.float32)

        if tree_tri_grid is not None:
            self.tgrid_keys, self.tgrid_starts, self.tgrid_counts, self.tgrid_ids = tree_tri_grid
        else:
            tt_xz = self.tree_tri_mids[:, [0, 2]] if len(self.tree_tri_mids) else np.empty((0, 2), dtype=np.float32)
            self.tgrid_keys, self.tgrid_starts, self.tgrid_counts, self.tgrid_ids = _build_point_grid(
                tt_xz, self.cell_size
            )

        if tree_bb_grid is not None:
            self.bgrid_keys, self.bgrid_starts, self.bgrid_counts, self.bgrid_ids = tree_bb_grid
        else:
            bb_xz = self.tree_billboards[:, [0, 2]] if len(self.tree_billboards) else np.empty((0, 2), dtype=np.float32)
            self.bgrid_keys, self.bgrid_starts, self.bgrid_counts, self.bgrid_ids = _build_point_grid(
                bb_xz, self.cell_size
            )

        crowd_xz = self.crowd_pts[:, [0, 2]] if len(self.crowd_pts) else np.empty((0, 2), dtype=np.float32)
        self.cgrid_keys, self.cgrid_starts, self.cgrid_counts, self.cgrid_ids = _build_point_grid(
            crowd_xz, self.cell_size
        )

        self.prop_verts = (
            prop_verts.astype(np.float32, copy=False)
            if prop_verts is not None and len(prop_verts)
            else np.empty((0, 3), dtype=np.float32)
        )
        self.prop_tris = (
            prop_tris.astype(np.int32, copy=False)
            if prop_tris is not None and len(prop_tris)
            else np.empty((0, 3), dtype=np.int32)
        )
        if len(self.prop_tris) > 0 and len(self.prop_verts) > 0:
            pv0 = self.prop_verts[self.prop_tris[:, 0]]
            pv1 = self.prop_verts[self.prop_tris[:, 1]]
            pv2 = self.prop_verts[self.prop_tris[:, 2]]
            self.prop_tri_min = np.minimum(np.minimum(pv0, pv1), pv2)
            self.prop_tri_max = np.maximum(np.maximum(pv0, pv1), pv2)
            self.prop_tri_mids = 0.5 * (self.prop_tri_min + self.prop_tri_max)
        else:
            self.prop_tri_min = np.empty((0, 3), dtype=np.float32)
            self.prop_tri_max = np.empty((0, 3), dtype=np.float32)
            self.prop_tri_mids = np.empty((0, 3), dtype=np.float32)

        if prop_tri_grid is not None:
            self.pgrid_keys, self.pgrid_starts, self.pgrid_counts, self.pgrid_ids = prop_tri_grid
        else:
            pt_xz = self.prop_tri_mids[:, [0, 2]] if len(self.prop_tri_mids) else np.empty((0, 2), dtype=np.float32)
            self.pgrid_keys, self.pgrid_starts, self.pgrid_counts, self.pgrid_ids = _build_point_grid(
                pt_xz, self.cell_size
            )

    def save_cache(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            cache_version=np.int32(GEOM_CACHE_VERSION),
            verts=self.verts,
            tris=self.tris,
            n_ground_tris=np.int64(self.n_ground_tris),
            n_solid_tris=np.int64(self.n_solid_tris),
            ground_surf=self.ground_surf,
            crowd_pts=self.crowd_pts,
            grid_keys=self.grid_keys,
            grid_starts=self.grid_starts,
            grid_counts=self.grid_counts,
            grid_tri_ids=self.grid_tri_ids,
            cell_size=np.float64(self.cell_size),
            tree_verts=self.tree_verts,
            tree_tris=self.tree_tris,
            tree_billboards=self.tree_billboards,
            tgrid_keys=self.tgrid_keys,
            tgrid_starts=self.tgrid_starts,
            tgrid_counts=self.tgrid_counts,
            tgrid_ids=self.tgrid_ids,
            bgrid_keys=self.bgrid_keys,
            bgrid_starts=self.bgrid_starts,
            bgrid_counts=self.bgrid_counts,
            bgrid_ids=self.bgrid_ids,
            prop_verts=self.prop_verts,
            prop_tris=self.prop_tris,
            pgrid_keys=self.pgrid_keys,
            pgrid_starts=self.pgrid_starts,
            pgrid_counts=self.pgrid_counts,
            pgrid_ids=self.pgrid_ids,
        )

    @classmethod
    def load_cache(cls, path: Path) -> SpatialTrackGeometry:
        data = np.load(path, allow_pickle=False)
        tree_tri_grid = (
            (data["tgrid_keys"], data["tgrid_starts"], data["tgrid_counts"], data["tgrid_ids"])
            if "tgrid_keys" in data
            else None
        )
        tree_bb_grid = (
            (data["bgrid_keys"], data["bgrid_starts"], data["bgrid_counts"], data["bgrid_ids"])
            if "bgrid_keys" in data
            else None
        )
        prop_tri_grid = (
            (data["pgrid_keys"], data["pgrid_starts"], data["pgrid_counts"], data["pgrid_ids"])
            if "pgrid_keys" in data
            else None
        )
        return cls(
            verts=data["verts"],
            tris=data["tris"],
            n_ground_tris=int(data["n_ground_tris"]),
            crowd_pts=data["crowd_pts"],
            grid_keys=data["grid_keys"],
            grid_starts=data["grid_starts"],
            grid_counts=data["grid_counts"],
            grid_tri_ids=data["grid_tri_ids"],
            cell_size=float(data["cell_size"]),
            tree_verts=data["tree_verts"] if "tree_verts" in data else None,
            tree_tris=data["tree_tris"] if "tree_tris" in data else None,
            tree_billboards=data["tree_billboards"] if "tree_billboards" in data else None,
            tree_tri_grid=tree_tri_grid,
            tree_bb_grid=tree_bb_grid,
            prop_verts=data["prop_verts"] if "prop_verts" in data else None,
            prop_tris=data["prop_tris"] if "prop_tris" in data else None,
            prop_tri_grid=prop_tri_grid,
            n_solid_tris=int(data["n_solid_tris"]) if "n_solid_tris" in data else None,
            ground_surf=data["ground_surf"] if "ground_surf" in data else None,
        )

    def _query_cell_tris(self, cx: int, cz: int) -> np.ndarray:
        return _lookup_csr_cell(self.grid_keys, self.grid_starts, self.grid_counts, self.grid_tri_ids, cx, cz)

    def _query_box_tris(self, x0: float, x1: float, z0: float, z1: float) -> np.ndarray:
        return _lookup_csr_box(
            self.grid_keys, self.grid_starts, self.grid_counts, self.grid_tri_ids, self.cell_size, x0, x1, z0, z1
        )

    def _query_box_tree_tris(self, x0: float, x1: float, z0: float, z1: float) -> np.ndarray:
        return _lookup_csr_box(
            self.tgrid_keys, self.tgrid_starts, self.tgrid_counts, self.tgrid_ids, self.cell_size, x0, x1, z0, z1
        )

    def _query_box_billboards(self, x0: float, x1: float, z0: float, z1: float) -> np.ndarray:
        return _lookup_csr_box(
            self.bgrid_keys, self.bgrid_starts, self.bgrid_counts, self.bgrid_ids, self.cell_size, x0, x1, z0, z1
        )

    def _query_box_prop_tris(self, x0: float, x1: float, z0: float, z1: float) -> np.ndarray:
        return _lookup_csr_box(
            self.pgrid_keys, self.pgrid_starts, self.pgrid_counts, self.pgrid_ids, self.cell_size, x0, x1, z0, z1
        )

    def sample_ground_y(self, x: float, z: float, ref_y: float, max_delta: float = 12.0) -> float | None:
        """Vertical ray-triangle hit on ground meshes returning Y closest to ref_y within max_delta."""
        cx = int(math.floor(x / self.cell_size))
        cz = int(math.floor(z / self.cell_size))
        tri_ids = self._query_cell_tris(cx, cz)
        if len(tri_ids) == 0:
            return None
        tri_ids = tri_ids[tri_ids < self.n_ground_tris]
        if len(tri_ids) == 0:
            return None

        mask = (
            (self.tri_min[tri_ids, 0] <= x)
            & (self.tri_max[tri_ids, 0] >= x)
            & (self.tri_min[tri_ids, 2] <= z)
            & (self.tri_max[tri_ids, 2] >= z)
            & (self.tri_min[tri_ids, 1] <= ref_y + max_delta)
            & (self.tri_max[tri_ids, 1] >= ref_y - max_delta)
        )
        cand = tri_ids[mask]
        if len(cand) == 0:
            return None

        t_idx = self.tris[cand]
        v0 = self.verts[t_idx[:, 0]]
        v1 = self.verts[t_idx[:, 1]]
        v2 = self.verts[t_idx[:, 2]]

        x0, z0 = v0[:, 0], v0[:, 2]
        dx1, dz1 = v1[:, 0] - x0, v1[:, 2] - z0
        dx2, dz2 = v2[:, 0] - x0, v2[:, 2] - z0
        det = dx1 * dz2 - dx2 * dz1
        good = np.abs(det) > 1e-6
        if not np.any(good):
            return None

        inv_det = np.where(good, 1.0 / np.where(good, det, 1.0), 0.0)
        px = x - x0
        pz = z - z0
        u = (px * dz2 - pz * dx2) * inv_det
        v = (dx1 * pz - dz1 * px) * inv_det
        hit = good & (u >= -1e-4) & (v >= -1e-4) & (u + v <= 1.0002)
        if not np.any(hit):
            return None

        y_hits = v0[hit, 1] + u[hit] * (v1[hit, 1] - v0[hit, 1]) + v[hit] * (v2[hit, 1] - v0[hit, 1])
        valid_y = y_hits[np.abs(y_hits - ref_y) <= max_delta]
        if len(valid_y) == 0:
            return None
        best = valid_y[int(np.argmin(np.abs(valid_y - ref_y)))]
        return float(best)

    def check_point_inside_building(self, p: np.ndarray) -> bool:
        """Return True if point p lies horizontally inside a building/wall AABB and under its roof."""
        cx = int(math.floor(p[0] / self.cell_size))
        cz = int(math.floor(p[2] / self.cell_size))
        tri_ids = self._query_cell_tris(cx, cz)
        if len(tri_ids) == 0:
            return False
        b_ids = tri_ids[tri_ids >= self.n_ground_tris]
        if len(b_ids) == 0:
            return False
        mask = (
            (self.tri_min[b_ids, 0] <= p[0])
            & (self.tri_max[b_ids, 0] >= p[0])
            & (self.tri_min[b_ids, 2] <= p[2])
            & (self.tri_max[b_ids, 2] >= p[2])
            & (self.tri_max[b_ids, 1] >= p[1] - 0.5)
            & (self.tri_min[b_ids, 1] <= p[1] + 10.0)
        )
        cand = b_ids[mask]
        if len(cand) == 0:
            return False
        t_idx = self.tris[cand]
        v0 = self.verts[t_idx[:, 0]]
        v1 = self.verts[t_idx[:, 1]]
        v2 = self.verts[t_idx[:, 2]]
        dx1, dz1 = v1[:, 0] - v0[:, 0], v1[:, 2] - v0[:, 2]
        dx2, dz2 = v2[:, 0] - v0[:, 0], v2[:, 2] - v0[:, 2]
        det = dx1 * dz2 - dx2 * dz1
        good = np.abs(det) > 1e-6
        if not np.any(good):
            return False
        inv_det = np.where(good, 1.0 / np.where(good, det, 1.0), 0.0)
        px, pz = p[0] - v0[:, 0], p[2] - v0[:, 2]
        u = (px * dz2 - pz * dx2) * inv_det
        v = (dx1 * pz - dz1 * px) * inv_det
        hit = good & (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0)
        if not np.any(hit):
            return False
        y_hits = v0[hit, 1] + u[hit] * (v1[hit, 1] - v0[hit, 1]) + v[hit] * (v2[hit, 1] - v0[hit, 1])
        return bool(np.any((y_hits >= p[1] - 0.2) & (y_hits <= p[1] + 10.0)))

    def check_point_in_crowd(self, p: np.ndarray, min_dist: float = 2.2) -> bool:
        """Hard spawn-exclusion check: True if p sits within min_dist horizontally of any crowd/spectator mesh."""
        if len(self.crowd_pts) == 0:
            return False
        x, y, z = float(p[0]), float(p[1]), float(p[2])
        pad = max(1.0, float(min_dist))
        c_ids = _lookup_csr_box(
            self.cgrid_keys,
            self.cgrid_starts,
            self.cgrid_counts,
            self.cgrid_ids,
            self.cell_size,
            x - pad,
            x + pad,
            z - pad,
            z + pad,
        )
        if len(c_ids) == 0:
            return False
        cpts = self.crowd_pts[c_ids]
        dxz = np.hypot(cpts[:, 0] - x, cpts[:, 2] - z)
        in_y = (y >= cpts[:, 1] - 0.5) & (y <= cpts[:, 1] + 3.2)
        return bool(np.any((dxz < pad) & in_y))

    def check_point_in_foliage(self, p: np.ndarray, trunk_margin: float = 1.5, full_canopy: bool = True) -> bool:
        """Hard spawn-exclusion check: True if p sits inside a tree/bush trunk or canopy volume."""
        x, y, z = float(p[0]), float(p[1]), float(p[2])
        if len(self.tree_billboards) > 0:
            bb_ids = self._query_box_billboards(x - 18.0, x + 18.0, z - 18.0, z + 18.0)
            if len(bb_ids) > 0:
                bbs = self.tree_billboards[bb_ids]
                if full_canopy:
                    radii = np.maximum(2.2, bbs[:, 3] * 1.05 + 0.8)
                    in_y = (y >= bbs[:, 1] - 0.5) & (y <= bbs[:, 1] + bbs[:, 4] + 1.0)
                else:
                    radii = np.minimum(np.maximum(1.5, bbs[:, 3] * 0.45), 3.0)
                    in_y = (y >= bbs[:, 1] - 0.5) & (y <= bbs[:, 1] + bbs[:, 4] + 0.5)
                dxz = np.hypot(bbs[:, 0] - x, bbs[:, 2] - z)
                if bool(np.any((dxz <= radii) & in_y)):
                    return True

        if len(self.tree_tris) > 0:
            pad = max(1.0, float(trunk_margin))
            tt_ids = self._query_box_tree_tris(x - pad, x + pad, z - pad, z + pad)
            if len(tt_ids) > 0:
                t_min = self.tree_tri_min[tt_ids]
                t_max = self.tree_tri_max[tt_ids]
                hit_box = (
                    (x >= t_min[:, 0] - pad)
                    & (x <= t_max[:, 0] + pad)
                    & (z >= t_min[:, 2] - pad)
                    & (z <= t_max[:, 2] + pad)
                    & (y >= t_min[:, 1] - 0.5)
                    & (y <= t_max[:, 1] + 1.0)
                )
                if bool(np.any(hit_box)):
                    return True

        return False

    def _dda_cells(self, p0: np.ndarray, p1: np.ndarray) -> list[tuple[int, int]]:
        cs = self.cell_size
        x0, z0 = float(p0[0]) / cs, float(p0[2]) / cs
        x1, z1 = float(p1[0]) / cs, float(p1[2]) / cs

        cx, cz = int(math.floor(x0)), int(math.floor(z0))
        cx_end, cz_end = int(math.floor(x1)), int(math.floor(z1))
        if cx == cx_end and cz == cz_end:
            return [(cx, cz)]

        dx = x1 - x0
        dz = z1 - z0
        step_x = 1 if dx > 0 else (-1 if dx < 0 else 0)
        step_z = 1 if dz > 0 else (-1 if dz < 0 else 0)
        t_delta_x = abs(1.0 / dx) if dx != 0.0 else 1e30
        t_delta_z = abs(1.0 / dz) if dz != 0.0 else 1e30
        t_max_x = ((cx + 1.0 - x0) * t_delta_x) if step_x > 0 else (((x0 - cx) * t_delta_x) if step_x < 0 else 1e30)
        t_max_z = ((cz + 1.0 - z0) * t_delta_z) if step_z > 0 else (((z0 - cz) * t_delta_z) if step_z < 0 else 1e30)

        cells: list[tuple[int, int]] = []
        max_steps = abs(cx_end - cx) + abs(cz_end - cz) + 4
        for _ in range(max_steps):
            cells.append((cx, cz))
            if cx == cx_end and cz == cz_end:
                break
            if t_max_x < t_max_z:
                t_max_x += t_delta_x
                cx += step_x
            else:
                t_max_z += t_delta_z
                cz += step_z
        return cells

    def _query_ray_cells_tris(self, p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
        """Return unique triangle IDs along the 2D grid cells crossed by segment p0 -> p1."""
        chunks: list[np.ndarray] = []
        for cx, cz in self._dda_cells(p0, p1):
            t_ids = self._query_cell_tris(cx, cz)
            if len(t_ids):
                chunks.append(t_ids)
        if not chunks:
            return np.empty(0, dtype=np.int32)
        if len(chunks) == 1:
            return chunks[0]
        return np.unique(np.concatenate(chunks))

    def count_foliage_hits(self, p0: np.ndarray, p1: np.ndarray, max_hits: int = 8) -> int:
        """Count soft foliage intersections along segment p0 -> p1 (capped at max_hits)."""
        if len(self.tree_billboards) == 0 and len(self.tree_tris) == 0:
            return 0

        cells = self._dda_cells(p0, p1)
        hits = 0
        dx = float(p1[0] - p0[0])
        dy = float(p1[1] - p0[1])
        dz = float(p1[2] - p0[2])
        seg_xz2 = dx * dx + dz * dz

        if len(self.tree_billboards) > 0 and seg_xz2 > 1e-4:
            bb_chunks = [
                _lookup_csr_cell(self.bgrid_keys, self.bgrid_starts, self.bgrid_counts, self.bgrid_ids, cx, cz)
                for cx, cz in cells
            ]
            bb_chunks = [c for c in bb_chunks if len(c)]
            if bb_chunks:
                bb_ids = bb_chunks[0] if len(bb_chunks) == 1 else np.unique(np.concatenate(bb_chunks))
                bbs = self.tree_billboards[bb_ids]
                t = ((bbs[:, 0] - p0[0]) * dx + (bbs[:, 2] - p0[2]) * dz) / seg_xz2
                in_t = (t > 0.04) & (t < 0.96)
                if np.any(in_t):
                    t_c = t[in_t]
                    b_c = bbs[in_t]
                    px = p0[0] + t_c * dx
                    py = p0[1] + t_c * dy
                    pz = p0[2] + t_c * dz
                    dxz = np.hypot(px - b_c[:, 0], pz - b_c[:, 2])
                    rad = np.maximum(1.2, b_c[:, 3] * 0.65)
                    in_y = (py >= b_c[:, 1] + 0.5) & (py <= b_c[:, 1] + b_c[:, 4])
                    hits += int(np.sum((dxz < rad) & in_y))
                    if hits >= max_hits:
                        return max_hits

        if len(self.tree_tris) > 0:
            tt_chunks = [
                _lookup_csr_cell(self.tgrid_keys, self.tgrid_starts, self.tgrid_counts, self.tgrid_ids, cx, cz)
                for cx, cz in cells
            ]
            tt_chunks = [c for c in tt_chunks if len(c)]
            if tt_chunks:
                tt_ids = tt_chunks[0] if len(tt_chunks) == 1 else np.unique(np.concatenate(tt_chunks))
                seg_min = np.minimum(p0, p1)
                seg_max = np.maximum(p0, p1)
                sub = (
                    (self.tree_tri_max[tt_ids, 0] >= seg_min[0])
                    & (self.tree_tri_min[tt_ids, 0] <= seg_max[0])
                    & (self.tree_tri_max[tt_ids, 2] >= seg_min[2])
                    & (self.tree_tri_min[tt_ids, 2] <= seg_max[2])
                    & (self.tree_tri_max[tt_ids, 1] >= seg_min[1])
                    & (self.tree_tri_min[tt_ids, 1] <= seg_max[1])
                )
                cand = tt_ids[sub]
                if len(cand) > 0:
                    ti = self.tree_tris[cand]
                    v0 = self.tree_verts[ti[:, 0]]
                    v1 = self.tree_verts[ti[:, 1]]
                    v2 = self.tree_verts[ti[:, 2]]
                    e1 = v1 - v0
                    e2 = v2 - v0
                    d = p1 - p0
                    pvec = np.cross(d, e2)
                    det = np.einsum("ij,ij->i", e1, pvec)
                    ok = np.abs(det) > 1e-6
                    if np.any(ok):
                        inv_det = 1.0 / det[ok]
                        tvec = p0 - v0[ok]
                        u = np.einsum("ij,ij->i", tvec, pvec[ok]) * inv_det
                        ok_u = (u >= 0.0) & (u <= 1.0)
                        if np.any(ok_u):
                            qvec = np.cross(tvec[ok_u], e1[ok][ok_u])
                            v = np.einsum("j,ij->i", d, qvec) * inv_det[ok_u]
                            ok_uv = (v >= 0.0) & (u[ok_u] + v <= 1.0)
                            if np.any(ok_uv):
                                t_hit = np.einsum("ij,ij->i", e2[ok][ok_u][ok_uv], qvec[ok_uv]) * inv_det[ok_u][ok_uv]
                                hits += int(np.sum((t_hit > 0.04) & (t_hit < 0.96)))

        return min(max_hits, hits)

    def count_crowd_hits(self, p0: np.ndarray, p1: np.ndarray, radius: float = 1.6, max_hits: int = 4) -> int:
        """Count crowd/spectator cutout hits intersecting segment p0 -> p1."""
        if len(self.crowd_pts) == 0:
            return 0
        dx = float(p1[0] - p0[0])
        dy = float(p1[1] - p0[1])
        dz = float(p1[2] - p0[2])
        seg_xz2 = dx * dx + dz * dz
        if seg_xz2 <= 1e-4:
            return 0

        cells = self._dda_cells(p0, p1)
        c_chunks = [
            _lookup_csr_cell(self.cgrid_keys, self.cgrid_starts, self.cgrid_counts, self.cgrid_ids, cx, cz)
            for cx, cz in cells
        ]
        c_chunks = [c for c in c_chunks if len(c)]
        if not c_chunks:
            return 0
        c_ids = c_chunks[0] if len(c_chunks) == 1 else np.unique(np.concatenate(c_chunks))
        cpts = self.crowd_pts[c_ids]
        t = ((cpts[:, 0] - p0[0]) * dx + (cpts[:, 2] - p0[2]) * dz) / seg_xz2
        in_t = (t >= 0.02) & (t <= 0.98)
        if not np.any(in_t):
            return 0
        t_c = t[in_t]
        c_sub = cpts[in_t]
        px = p0[0] + t_c * dx
        py = p0[1] + t_c * dy
        pz = p0[2] + t_c * dz
        dxz = np.hypot(px - c_sub[:, 0], pz - c_sub[:, 2])
        in_y = (py >= c_sub[:, 1] - 0.3) & (py <= c_sub[:, 1] + 2.4)
        return min(max_hits, int(np.sum((dxz <= float(radius)) & in_y)))

    def count_near_foliage_hits(self, p0: np.ndarray, p1: np.ndarray, max_dist_m: float = 10.0) -> int:
        """Count foliage hits within the first max_dist_m along segment p0 -> p1 (immediate lens obstruction)."""
        if len(self.tree_billboards) == 0 and len(self.tree_tris) == 0:
            return 0
        d = p1 - p0
        seg_len = float(np.linalg.norm(d))
        if seg_len <= 1e-4:
            return 0
        frac = min(1.0, float(max_dist_m) / seg_len)
        p_near = (p0 + d * frac).astype(np.float32)
        return self.count_foliage_hits(p0, p_near)

    def nearest_crowd_or_foliage_edge(
        self,
        p_road: np.ndarray,
        side_vec: np.ndarray,
        tang_vec: np.ndarray,
        road_w: float,
        max_extra: float = 12.0,
    ) -> float | None:
        """Return distance beyond road_w to the front edge of the nearest crowd/foliage obstacle on that side."""
        if len(self.crowd_pts) == 0 and len(self.tree_billboards) == 0 and len(self.tree_tris) == 0:
            return None
        sx, sz = float(side_vec[0]), float(side_vec[2])
        sn = math.hypot(sx, sz)
        tx, tz = float(tang_vec[0]), float(tang_vec[2])
        tn = math.hypot(tx, tz)
        if sn < 1e-4 or tn < 1e-4:
            return None
        sx, sz = sx / sn, sz / sn
        tx, tz = tx / tn, tz / tn

        qx = float(p_road[0]) + sx * (float(road_w) + max_extra * 0.5)
        qz = float(p_road[2]) + sz * (float(road_w) + max_extra * 0.5)
        qy = float(p_road[1])
        box_r = max_extra * 0.65 + 5.0
        best_front: float | None = None

        if len(self.crowd_pts) > 0:
            c_ids = _lookup_csr_box(
                self.cgrid_keys,
                self.cgrid_starts,
                self.cgrid_counts,
                self.cgrid_ids,
                self.cell_size,
                qx - box_r,
                qx + box_r,
                qz - box_r,
                qz + box_r,
            )
            if len(c_ids) > 0:
                cpts = self.crowd_pts[c_ids]
                rx = cpts[:, 0] - float(p_road[0])
                rz = cpts[:, 2] - float(p_road[2])
                along = rx * tx + rz * tz
                side_d = rx * sx + rz * sz
                ok = (
                    (np.abs(along) <= 3.5)
                    & (side_d > road_w - 0.5)
                    & (side_d <= road_w + max_extra)
                    & (cpts[:, 1] >= qy - 2.0)
                    & (cpts[:, 1] <= qy + 5.5)
                )
                if np.any(ok):
                    front = float(np.min(side_d[ok] - 1.4))
                    best_front = front if best_front is None else min(best_front, front)

        if len(self.tree_billboards) > 0:
            bb_ids = self._query_box_billboards(qx - box_r, qx + box_r, qz - box_r, qz + box_r)
            if len(bb_ids) > 0:
                bbs = self.tree_billboards[bb_ids]
                rx = bbs[:, 0] - float(p_road[0])
                rz = bbs[:, 2] - float(p_road[2])
                along = rx * tx + rz * tz
                side_d = rx * sx + rz * sz
                r_bb = np.maximum(1.8, bbs[:, 3] * 1.0 + 0.4)
                ok = (
                    (np.abs(along) <= 3.5)
                    & (side_d > road_w - 0.5)
                    & (side_d <= road_w + max_extra)
                    & (bbs[:, 1] <= qy + 3.0)
                    & (bbs[:, 1] + bbs[:, 4] >= qy + 0.3)
                )
                if np.any(ok):
                    front = float(np.min(side_d[ok] - r_bb[ok]))
                    best_front = front if best_front is None else min(best_front, front)

        if len(self.tree_tris) > 0:
            tt_ids = self._query_box_tree_tris(qx - box_r, qx + box_r, qz - box_r, qz + box_r)
            if len(tt_ids) > 0:
                t_min = self.tree_tri_min[tt_ids]
                t_max = self.tree_tri_max[tt_ids]
                tc = 0.5 * (t_min + t_max)
                half_ext = 0.5 * np.hypot(t_max[:, 0] - t_min[:, 0], t_max[:, 2] - t_min[:, 2])
                rx = tc[:, 0] - float(p_road[0])
                rz = tc[:, 2] - float(p_road[2])
                along = rx * tx + rz * tz
                side_d = rx * sx + rz * sz
                ok = (
                    (np.abs(along) <= 3.5)
                    & (side_d > road_w - 0.5)
                    & (side_d <= road_w + max_extra)
                    & (t_min[:, 1] <= qy + 3.2)
                    & (t_max[:, 1] >= qy + 0.2)
                )
                if np.any(ok):
                    front = float(np.min(side_d[ok] - np.maximum(0.8, half_ext[ok])))
                    best_front = front if best_front is None else min(best_front, front)

        if best_front is None:
            return None
        return max(0.0, best_front - float(road_w))

    def is_segment_visible(
        self,
        p0: np.ndarray,
        p1: np.ndarray,
        t_min: float = 0.02,
        t_max: float = 0.985,
    ) -> bool:
        """Fast single-segment Moller-Trumbore visibility check using 2D DDA cell traversal with early exit."""
        if len(self.tris) == 0:
            return True

        p0x, p0y, p0z = float(p0[0]), float(p0[1]), float(p0[2])
        p1x, p1y, p1z = float(p1[0]), float(p1[1]), float(p1[2])
        dx, dy, dz = p1x - p0x, p1y - p0y, p1z - p0z
        seg_min_x, seg_max_x = (p0x, p1x) if p0x <= p1x else (p1x, p0x)
        seg_min_y, seg_max_y = (p0y, p1y) if p0y <= p1y else (p1y, p0y)
        seg_min_z, seg_max_z = (p0z, p1z) if p0z <= p1z else (p1z, p0z)

        tri_min = self.tri_min
        tri_max = self.tri_max
        tri_v0 = self.tri_v0
        tri_e1 = self.tri_e1
        tri_e2 = self.tri_e2

        for cx, cz in self._dda_cells(p0, p1):
            tri_ids = self._query_cell_tris(cx, cz)
            if len(tri_ids) == 0:
                continue

            sub = (
                (tri_max[tri_ids, 0] >= seg_min_x)
                & (tri_min[tri_ids, 0] <= seg_max_x)
                & (tri_max[tri_ids, 2] >= seg_min_z)
                & (tri_min[tri_ids, 2] <= seg_max_z)
                & (tri_max[tri_ids, 1] >= seg_min_y)
                & (tri_min[tri_ids, 1] <= seg_max_y)
            )
            cand = tri_ids[sub]
            if len(cand) == 0:
                continue

            v0 = tri_v0[cand]
            e1 = tri_e1[cand]
            e2 = tri_e2[cand]

            px = dy * e2[:, 2] - dz * e2[:, 1]
            py = dz * e2[:, 0] - dx * e2[:, 2]
            pz = dx * e2[:, 1] - dy * e2[:, 0]
            det = e1[:, 0] * px + e1[:, 1] * py + e1[:, 2] * pz
            ok = np.abs(det) > 1e-6
            if not np.any(ok):
                continue

            inv_det = 1.0 / det[ok]
            v0k = v0[ok]
            tx = p0x - v0k[:, 0]
            ty = p0y - v0k[:, 1]
            tz = p0z - v0k[:, 2]
            u = (tx * px[ok] + ty * py[ok] + tz * pz[ok]) * inv_det
            ok_u = (u >= 0.0) & (u <= 1.0)
            if not np.any(ok_u):
                continue

            e1u = e1[ok][ok_u]
            txu, tyu, tzu = tx[ok_u], ty[ok_u], tz[ok_u]
            qx = tyu * e1u[:, 2] - tzu * e1u[:, 1]
            qy = tzu * e1u[:, 0] - txu * e1u[:, 2]
            qz = txu * e1u[:, 1] - tyu * e1u[:, 0]
            inv_du = inv_det[ok_u]
            v = (dx * qx + dy * qy + dz * qz) * inv_du
            ok_uv = (v >= 0.0) & (u[ok_u] + v <= 1.0)
            if not np.any(ok_uv):
                continue

            e2uv = e2[ok][ok_u][ok_uv]
            t_hit = (e2uv[:, 0] * qx[ok_uv] + e2uv[:, 1] * qy[ok_uv] + e2uv[:, 2] * qz[ok_uv]) * inv_du[ok_uv]
            if np.any((t_hit > t_min) & (t_hit < t_max)):
                return False

        return True

    def batch_los_visible(
        self,
        cam_pos: np.ndarray,
        targets: np.ndarray,
        t_min: float = 0.02,
        t_max: float = 0.985,
        chunk_size: int = 10,
    ) -> np.ndarray:
        """Vectorized Moller-Trumbore visibility test from cam_pos (3,) to targets (M, 3)."""
        p0 = np.asarray(cam_pos, dtype=np.float32)
        pts = np.asarray(targets, dtype=np.float32)
        return np.array(
            [self.is_segment_visible(p0, pts[i], t_min=t_min, t_max=t_max) for i in range(len(pts))],
            dtype=bool,
        )


def build_or_load_track_geometry(
    scn_path: Path,
    gmt_dirs: Path | list[Path],
    cache_path: Path,
    *,
    rebuild: bool = False,
    ground_re: re.Pattern[str] = DEFAULT_GROUND_RE,
    occluder_re: re.Pattern[str] = DEFAULT_OCCLUDER_RE,
    tree_re: re.Pattern[str] = DEFAULT_TREE_RE,
    crowd_re: re.Pattern[str] = DEFAULT_CROWD_RE,
) -> SpatialTrackGeometry:
    """Build or load cached SpatialTrackGeometry (ground, buildings, crowds, lowest-LOD trees)."""
    if cache_path.exists() and not rebuild:
        try:
            with np.load(cache_path, allow_pickle=False) as probe:
                ver = int(probe["cache_version"]) if "cache_version" in probe else 0
        except Exception:
            ver = 0
        if ver >= GEOM_CACHE_VERSION:
            return SpatialTrackGeometry.load_cache(cache_path)

    t0 = time.perf_counter()
    classes = classify_scn_meshes(
        scn_path,
        gmt_dirs,
        ground_re=ground_re,
        occluder_re=occluder_re,
        tree_re=tree_re,
        crowd_re=crowd_re,
    )

    unique_ground = list(dict.fromkeys(p for p, _ in classes["ground"]))
    unique_bf = list(dict.fromkeys(p for g in ("buildings", "fences") for p, _ in classes[g]))
    unique_trees = list(dict.fromkeys(p for p, _ in classes["trees"]))
    unique_props = list(dict.fromkeys(p for p, _ in classes.get("props", [])))

    workers = min(8, os.cpu_count() or 4)
    gnd_cache: dict[Path, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    bf_cache: dict[Path, tuple[np.ndarray, np.ndarray]] = {}
    tree_cache: dict[Path, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    prop_cache: dict[Path, tuple[np.ndarray, np.ndarray]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        gnd_futs = {p: pool.submit(read_gmt_mesh_with_surfaces, p, None) for p in unique_ground}
        bf_futs = {p: pool.submit(read_gmt_mesh, p, None) for p in unique_bf}
        tree_futs = {p: pool.submit(read_gmt_tree_data, p, None) for p in unique_trees}
        prop_futs = {p: pool.submit(read_gmt_simplified_mesh, p, None, max_tris=1200) for p in unique_props}
        for p, fut in gnd_futs.items():
            gnd_cache[p] = fut.result()
        for p, fut in bf_futs.items():
            bf_cache[p] = fut.result()
        for p, fut in tree_futs.items():
            tree_cache[p] = fut.result()
        for p, fut in prop_futs.items():
            prop_cache[p] = fut.result()

    vert_chunks: list[np.ndarray] = []
    tri_chunks: list[np.ndarray] = []
    gnd_surf_chunks: list[np.ndarray] = []
    v_offset = 0
    total_gb_tris = 0
    n_ground_tris = 0
    n_solid_tris = 0

    for p, pos_off in classes["ground"]:
        v, tr, sf = gnd_cache[p]
        if len(v) == 0 or len(tr) == 0:
            continue
        if np.any(pos_off != 0):
            v = v + pos_off.astype(np.float32)[None, :]
        vert_chunks.append(v)
        tri_chunks.append(tr + v_offset)
        gnd_surf_chunks.append(sf)
        v_offset += len(v)
        total_gb_tris += len(tr)
    n_ground_tris = total_gb_tris

    for group_name in ("buildings", "fences"):
        for p, pos_off in classes[group_name]:
            v, tr = bf_cache[p]
            if len(v) == 0 or len(tr) == 0:
                continue
            if np.any(pos_off != 0):
                v = v + pos_off.astype(np.float32)[None, :]
            vert_chunks.append(v)
            tri_chunks.append(tr + v_offset)
            v_offset += len(v)
            total_gb_tris += len(tr)
        if group_name == "buildings":
            n_solid_tris = total_gb_tris

    verts = np.vstack(vert_chunks).astype(np.float32, copy=False) if vert_chunks else np.empty((0, 3), dtype=np.float32)
    tris = np.vstack(tri_chunks).astype(np.int32, copy=False) if tri_chunks else np.empty((0, 3), dtype=np.int32)
    ground_surf = np.concatenate(gnd_surf_chunks).astype(np.uint8, copy=False) if gnd_surf_chunks else np.empty(0, dtype=np.uint8)
    crowd_pts = extract_crowd_anchors(classes["crowds"], dedup_cell=1.5)

    tree_v_chunks: list[np.ndarray] = []
    tree_t_chunks: list[np.ndarray] = []
    tree_bb_chunks: list[np.ndarray] = []
    tv_offset = 0
    for p, pos_off in classes["trees"]:
        tv, tt, tbb = tree_cache[p]
        has_off = bool(np.any(pos_off != 0))
        off_f = pos_off.astype(np.float32) if has_off else None
        if len(tv) > 0 and len(tt) > 0:
            tree_v_chunks.append((tv + off_f[None, :]) if has_off else tv)
            tree_t_chunks.append(tt + tv_offset)
            tv_offset += len(tv)
        if len(tbb) > 0:
            if has_off:
                tbb = tbb.copy()
                tbb[:, :3] += off_f[None, :]
            tree_bb_chunks.append(tbb)

    tree_verts = np.vstack(tree_v_chunks).astype(np.float32, copy=False) if tree_v_chunks else np.empty((0, 3), dtype=np.float32)
    tree_tris = np.vstack(tree_t_chunks).astype(np.int32, copy=False) if tree_t_chunks else np.empty((0, 3), dtype=np.int32)
    tree_billboards = (
        _dedup_billboards(np.vstack(tree_bb_chunks).astype(np.float32, copy=False), dedup_cell=2.0)
        if tree_bb_chunks
        else np.empty((0, 5), dtype=np.float32)
    )

    prop_v_chunks: list[np.ndarray] = []
    prop_t_chunks: list[np.ndarray] = []
    pv_offset = 0
    for p, pos_off in classes.get("props", []):
        pv, pt = prop_cache[p]
        if len(pv) > 0 and len(pt) > 0:
            if np.any(pos_off != 0):
                pv = pv + pos_off.astype(np.float32)[None, :]
            prop_v_chunks.append(pv)
            prop_t_chunks.append(pt + pv_offset)
            pv_offset += len(pv)

    prop_verts = np.vstack(prop_v_chunks).astype(np.float32, copy=False) if prop_v_chunks else np.empty((0, 3), dtype=np.float32)
    prop_tris = np.vstack(prop_t_chunks).astype(np.int32, copy=False) if prop_t_chunks else np.empty((0, 3), dtype=np.int32)

    g_keys, g_starts, g_counts, g_ids = _build_spatial_grid(verts, tris, CELL_SIZE)
    geom = SpatialTrackGeometry(
        verts=verts,
        tris=tris,
        n_ground_tris=n_ground_tris,
        crowd_pts=crowd_pts,
        grid_keys=g_keys,
        grid_starts=g_starts,
        grid_counts=g_counts,
        grid_tri_ids=g_ids,
        cell_size=CELL_SIZE,
        tree_verts=tree_verts,
        tree_tris=tree_tris,
        tree_billboards=tree_billboards,
        prop_verts=prop_verts,
        prop_tris=prop_tris,
        n_solid_tris=n_solid_tris,
        ground_surf=ground_surf,
    )
    geom.save_cache(cache_path)
    dt = time.perf_counter() - t0
    print(
        f"[rf2_gmt] Built spatial geometry in {dt:.2f}s: "
        f"{len(verts):,} verts, {len(tris):,} tris ({n_ground_tris:,} ground), "
        f"{len(crowd_pts):,} crowds, {len(tree_billboards):,} tree_bb, {len(tree_tris):,} tree_tris, "
        f"{len(prop_tris):,} prop_tris -> {cache_path}",
        flush=True,
    )
    return geom


def resolve_scn_timing_xobjects(
    scn_path: Path | None,
    gmt_dirs: Path | list[Path],
) -> dict[str, tuple[Path, np.ndarray]]:
    """Locate timing xObject GMTs (`xfinish`, `xsector1`, `xsector2`) from `.SCN` and `gmt_dirs`."""
    dirs = [gmt_dirs] if isinstance(gmt_dirs, Path) else list(gmt_dirs)
    gmt_lookup = _build_gmt_lookup(dirs)
    found: dict[str, tuple[Path, np.ndarray]] = {}
    targets = ("xfinish", "xsector1", "xsector2")

    if scn_path is not None and scn_path.exists():
        text = scn_path.read_text(encoding="latin-1", errors="replace")
        for name, body in re.findall(r"Instance=([^\s{]+)\s*\{([^}]*)\}", text, re.S):
            key = name.strip().lower()
            if key not in targets or key in found:
                continue
            pos_off = _parse_pos_offset(body)
            for m in re.finditer(r"MeshFile=([^\s]+)", body):
                fn = Path(m.group(1).replace("\\", "/")).name.lower()
                p = gmt_lookup.get(fn)
                if p is not None and p.exists():
                    found[key] = (p, pos_off)
                    break

    for key in targets:
        if key not in found:
            p = gmt_lookup.get(f"{key}.gmt")
            if p is not None and p.exists():
                found[key] = (p, np.zeros(3, dtype=np.float32))
    return found


def relocate_timing_xobject_gmt(
    gmt_path: Path,
    target_pos: np.ndarray,
    target_tang: np.ndarray,
    *,
    min_width_m: float = 20.0,
    pos_offset: np.ndarray | None = None,
    make_backup: bool = True,
) -> dict[str, Any]:
    """Relocate and orient a timing xObject GMT3 plane in-place while preserving materials and tail."""
    (
        raw_bytes,
        v_raw,
        tris,
        stride,
        vert_start,
        _idx_start,
        _idx_size,
        _end_off,
        nv,
        _ni,
        submeshes,
    ) = _read_gmt_raw_buffers_with_layout(gmt_path)
    if not raw_bytes or v_raw.size == 0 or tris.size == 0 or nv < 3:
        raise ValueError(f"Unreadable or empty timing xObject GMT: {gmt_path}")

    verts = np.asarray(v_raw[:, :3], dtype=np.float64)
    old_min = verts.min(axis=0)
    old_max = verts.max(axis=0)
    old_mid = 0.5 * (old_min + old_max)

    c_new = np.asarray(target_pos, dtype=np.float64).copy()
    if pos_offset is not None:
        c_new = c_new - np.asarray(pos_offset, dtype=np.float64)
    new_center = np.array([c_new[0], c_new[1] + 2.0, c_new[2]], dtype=np.float64)

    t_xz = np.array([float(target_tang[0]), 0.0, float(target_tang[2])], dtype=np.float64)
    t_norm = float(np.linalg.norm(t_xz))
    t_new = (t_xz / t_norm) if t_norm > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=np.float64)

    v0, v1, v2 = verts[tris[0, 0]], verts[tris[0, 1]], verts[tris[0, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    n_xz = np.array([fn[0], 0.0, fn[2]], dtype=np.float64)
    n_norm = float(np.linalg.norm(n_xz))
    if n_norm <= 1e-6 and stride >= 24 and v_raw.shape[1] >= 6:
        vn = -np.asarray(v_raw[0, 3:6], dtype=np.float64)
        n_xz = np.array([vn[0], 0.0, vn[2]], dtype=np.float64)
        n_norm = float(np.linalg.norm(n_xz))
    n_old = (n_xz / n_norm) if n_norm > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=np.float64)

    # Measure lateral span across track and widen if narrower than track + corridors
    l_old = np.array([-n_old[2], 0.0, n_old[0]], dtype=np.float64)
    shifted = verts - old_mid[None, :]
    lat_proj = shifted @ l_old
    old_width = float(lat_proj.max() - lat_proj.min())
    target_width = old_width
    if old_width > 1e-3 and min_width_m > old_width:
        scale_lat = min_width_m / old_width
        shifted = shifted + (lat_proj * (scale_lat - 1.0))[:, None] * l_old[None, :]
        target_width = float(min_width_m)

    # Rotate around Y so n_old maps onto t_new
    cos_a = float(n_old[0] * t_new[0] + n_old[2] * t_new[2])
    sin_a = float(n_old[0] * t_new[2] - n_old[2] * t_new[0])
    r_y = np.array(
        [
            [cos_a, 0.0, -sin_a],
            [0.0, 1.0, 0.0],
            [sin_a, 0.0, cos_a],
        ],
        dtype=np.float64,
    )

    new_verts = new_center[None, :] + (shifted @ r_y.T)
    buf = bytearray(raw_bytes)

    v_out = np.array(v_raw, dtype="<f4", copy=True)
    v_out[:, :3] = new_verts.astype(np.float32)
    if stride >= 24 and v_out.shape[1] >= 6:
        norms = np.asarray(v_out[:, 3:6], dtype=np.float64)
        n_lens = np.linalg.norm(norms, axis=1)
        if np.all((n_lens >= 0.5) & (n_lens <= 1.5)):
            rot_n = norms @ r_y.T
            rot_len = np.maximum(1e-9, np.linalg.norm(rot_n, axis=1, keepdims=True))
            v_out[:, 3:6] = (rot_n / rot_len).astype(np.float32)

    buf[vert_start : vert_start + nv * stride] = v_out.tobytes()

    bmin = new_verts.min(axis=0)
    bmax = new_verts.max(axis=0)
    ctr = 0.5 * (bmin + bmax)
    radius = float(np.max(np.linalg.norm(new_verts - ctr[None, :], axis=1)))
    corners = [
        (bmin[0], bmin[1], bmin[2]),
        (bmin[0], bmax[1], bmin[2]),
        (bmax[0], bmax[1], bmin[2]),
        (bmax[0], bmin[1], bmin[2]),
        (bmin[0], bmin[1], bmax[2]),
        (bmin[0], bmax[1], bmax[2]),
        (bmax[0], bmax[1], bmax[2]),
        (bmax[0], bmin[1], bmax[2]),
    ]
    for box_off in (8, 104):
        for ci, (cx, cy, cz) in enumerate(corners):
            struct.pack_into("<3f", buf, box_off + ci * 12, cx, cy, cz)
    struct.pack_into(
        "<6f",
        buf,
        200,
        float(bmin[0]),
        float(bmin[1]),
        float(bmin[2]),
        float(bmax[0]),
        float(bmax[1]),
        float(bmax[2]),
    )
    struct.pack_into("<f3f3f", buf, 224, radius, float(ctr[0]), float(ctr[1]), float(ctr[2]), float(ctr[0]), float(ctr[1]), float(ctr[2]))

    nsub, _suboff, nfaces, _faceoff, nnorm, _normoff = struct.unpack_from("<6I", raw_bytes, 332)
    face_start = 888 + max(len(submeshes), nsub) * 156
    norm_start = face_start + nfaces * 32
    if nsub >= 1 and nfaces == len(tris) and norm_start + nnorm * 16 == vert_start:
        for fi in range(nfaces):
            f_off = face_start + fi * 32
            i0, i1, i2 = struct.unpack_from("<3H", raw_bytes, f_off)
            if i0 < nv and i1 < nv and i2 < nv:
                f_verts = new_verts[[i0, i1, i2]]
                f_ctr = f_verts.mean(axis=0)
                f_rad = float(np.max(np.linalg.norm(f_verts - f_ctr[None, :], axis=1)))
                struct.pack_into("<3f", buf, f_off + 16, float(f_ctr[0]), float(f_ctr[1]), float(f_ctr[2]))
                struct.pack_into("<f", buf, f_off + 28, f_rad)
        for ni_idx in range(nnorm):
            n_off = norm_start + ni_idx * 16
            fn_old = np.array(struct.unpack_from("<3f", raw_bytes, n_off), dtype=np.float64)
            fn_len = float(np.linalg.norm(fn_old))
            if fn_len > 1e-6:
                fn_new = fn_old @ r_y.T
                fn_new = fn_new / max(1e-9, float(np.linalg.norm(fn_new)))
                struct.pack_into("<3f", buf, n_off, float(fn_new[0]), float(fn_new[1]), float(fn_new[2]))

    bak_path = gmt_path.with_suffix(gmt_path.suffix + ".bak")
    if make_backup and not bak_path.exists():
        bak_path.write_bytes(raw_bytes)
    gmt_path.write_bytes(bytes(buf))

    return {
        "path": str(gmt_path),
        "filename": gmt_path.name,
        "backup_path": str(bak_path) if bak_path.exists() else "",
        "old_center": [round(float(v), 3) for v in old_mid],
        "new_center": [round(float(v), 3) for v in ctr],
        "width_m": round(target_width, 2),
    }


def update_timing_xsector_gmts(
    scn_path: Path | None,
    gmt_dirs: Path | list[Path],
    track: Any,
    boundaries_wp: tuple[int, int, int] | list[int],
    *,
    update_finish: bool = False,
    make_backup: bool = True,
) -> dict[str, Any]:
    """Relocate `xsector1`, `xsector2` (and optionally `xfinish`) GMTs to match AIW sector boundaries."""
    n = len(track.pts)
    sf_wp = int(boundaries_wp[0]) % n
    s2_wp = int(boundaries_wp[1]) % n
    s3_wp = int(boundaries_wp[2]) % n

    resolved = resolve_scn_timing_xobjects(scn_path, gmt_dirs)
    targets: list[tuple[str, int]] = [("xsector1", s2_wp), ("xsector2", s3_wp)]
    if update_finish:
        targets.insert(0, ("xfinish", sf_wp))

    updated: list[dict[str, Any]] = []
    skipped: list[str] = []
    warnings: list[str] = []

    for key, wp in targets:
        entry = resolved.get(key)
        if entry is None:
            skipped.append(key)
            continue
        gmt_path, pos_off = entry
        w = track.width[wp] if getattr(track, "width", None) is not None else np.zeros(4)
        dw = track.dwidth[wp] if getattr(track, "dwidth", None) is not None else np.zeros(4)
        left = max(abs(float(w[0])), abs(float(w[2])), abs(float(dw[0])))
        right = max(abs(float(w[1])), abs(float(w[3])), abs(float(dw[1])))
        min_width_m = max(20.0, left + right + 6.0)
        try:
            res = relocate_timing_xobject_gmt(
                gmt_path,
                track.pts[wp],
                track.tang[wp],
                min_width_m=min_width_m,
                pos_offset=pos_off,
                make_backup=make_backup,
            )
            res["object"] = key
            res["wp_idx"] = wp
            updated.append(res)
        except Exception as exc:
            warnings.append(f"{key} ({gmt_path.name}): {exc}")

    return {"updated": updated, "skipped": skipped, "warnings": warnings}


def main() -> int:
    parser = argparse.ArgumentParser(description="Build/inspect rF2 GMT3 spatial track geometry cache.")
    parser.add_argument("--scn", type=Path, required=True)
    parser.add_argument("--gmt-dir", type=Path, action="append", required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()

    geom = build_or_load_track_geometry(args.scn, args.gmt_dir, args.cache, rebuild=args.rebuild)
    print(
        f"Loaded cache: verts={len(geom.verts):,}, tris={len(geom.tris):,}, "
        f"ground_tris={geom.n_ground_tris:,}, crowd_anchors={len(geom.crowd_pts):,}, "
        f"tree_bb={len(geom.tree_billboards):,}, tree_tris={len(geom.tree_tris):,}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
