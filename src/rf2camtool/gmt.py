"""Binary rFactor 2 GMT3 mesh reader, spatial ground sampler, and 3D occlusion engine."""

from __future__ import annotations

import argparse
import math
import re
import struct
import time
from pathlib import Path

import numpy as np

CELL_SIZE = 25.0
KEY_BIAS = 100_000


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


def read_gmt_mesh(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Decode world-space vertices (N, 3) float32 and triangle indices (M, 3) int32 from unencrypted GMT3."""
    data = path.read_bytes()
    if len(data) < 368:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.int32)

    u0, _u1 = struct.unpack("<2I", data[:8])
    nv, voff, ni, ioff = struct.unpack("<4I", data[316:332])
    if nv == 0 or ni < 3 or (ni % 3) != 0 or ioff <= voff:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.int32)

    vert_bytes = ioff - voff
    if vert_bytes % nv != 0:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.int32)
    stride = vert_bytes // nv
    if stride < 12 or (stride % 4) != 0:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.int32)

    idx_size = 4 if nv > 65535 else 2
    end_off = 4 + u0
    idx_start = end_off - ni * idx_size
    vert_start = idx_start - nv * stride
    if vert_start < 368 or end_off > len(data) or idx_start <= vert_start:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.int32)

    v_raw = np.frombuffer(data, dtype="<f4", count=nv * (stride // 4), offset=vert_start).reshape(nv, stride // 4)
    verts = np.ascontiguousarray(v_raw[:, :3], dtype=np.float32)

    i_dtype = "<u4" if idx_size == 4 else "<u2"
    tris = np.frombuffer(data, dtype=i_dtype, count=ni, offset=idx_start).reshape(-1, 3).astype(np.int32, copy=True)

    if tris.size and int(tris.max()) >= nv:
        valid = np.all((tris >= 0) & (tris < nv), axis=1)
        tris = tris[valid]

    return verts, tris


def classify_scn_meshes(scn_path: Path, gmt_dir: Path) -> dict[str, list[Path]]:
    """Parse an rF2 .SCN and classify GMTs into ground, occluder_extra (buildings/walls), and crowd."""
    text = scn_path.read_text(encoding="latin-1", errors="replace")
    instances = re.findall(r"Instance=([^\s{]+)\s*\{([^}]*)\}", text, re.S)

    ground: list[Path] = []
    buildings: list[Path] = []
    crowds: list[Path] = []
    seen: set[str] = set()

    for name, body in instances:
        if re.search(r"\bRender\s*=\s*False\b", body, re.I):
            continue
        nl = name.lower()
        if nl.startswith(("invisible", "trees", "rdsign", "trackmain_al", "xpit", "xsector", "xfinish")):
            continue

        for line in body.splitlines():
            if "MeshFile=" not in line:
                continue
            m = re.search(r"MeshFile=([^\s]+)", line)
            if not m:
                continue
            fn = m.group(1)
            fn_l = fn.lower()
            if fn_l in seen:
                continue
            p = gmt_dir / fn
            if not p.exists():
                continue

            is_hat = bool(re.search(r"\bHATTarget\s*=\s*True\b", line, re.I))
            is_ground = nl.startswith(("racesurface", "terrain", "vis-terrain")) and (
                is_hat or nl.startswith("terrain") or nl.startswith("vis-terrain")
            )
            # Exclude low-LOD duplicate _AL meshes when they aren't HATTarget
            if nl.startswith("racesurface") and not is_hat:
                continue

            is_crowd = nl.startswith("crowd")
            is_bldg = nl.startswith(
                (
                    "bldg",
                    "cerda",
                    "campo",
                    "collesano",
                    "obj_wall",
                    "obj_house",
                    "obj_bridge",
                    "obj_tribun",
                    "obj_pit",
                    "obj_grand",
                    "obj_tent",
                )
            ) and not any(skip in nl for skip in ("pedestrian", "window", "downpipe"))

            if is_ground:
                seen.add(fn_l)
                ground.append(p)
            elif is_bldg:
                seen.add(fn_l)
                buildings.append(p)
            elif is_crowd:
                seen.add(fn_l)
                crowds.append(p)

    return {"ground": ground, "buildings": buildings, "crowds": crowds}


def extract_crowd_anchors(crowd_paths: list[Path], dedup_cell: float = 4.0) -> np.ndarray:
    """Extract deduplicated world-space (x, y, z) spectator anchor points from crowd_*.gmt files."""
    raw_pts: list[np.ndarray] = []
    for p in crowd_paths:
        verts, _ = read_gmt_mesh(p)
        if len(verts) == 0:
            continue
        # Crowd billboards often share identical XYZ across 4 quad vertices
        rounded = np.round(verts, 2)
        _, uniq_idx = np.unique(rounded, axis=0, return_index=True)
        raw_pts.append(verts[uniq_idx])

    if not raw_pts:
        return np.empty((0, 3), dtype=np.float32)

    all_pts = np.vstack(raw_pts).astype(np.float32, copy=False)
    # Deduplicate on a coarse XZ grid keeping representative point per cell
    cells = np.floor(all_pts[:, [0, 2]] / dedup_cell).astype(np.int64)
    cell_keys = ((cells[:, 0] + 100_000) << 20) | (cells[:, 1] + 100_000)
    order = np.argsort(all_pts[:, 1])  # prefer lowest Y (ground-level spectators over balconies/roofs)
    sorted_pts = all_pts[order]
    sorted_keys = cell_keys[order]
    _, first_idx = np.unique(sorted_keys, return_index=True)
    return np.ascontiguousarray(sorted_pts[np.sort(first_idx)], dtype=np.float32)


class SpatialTrackGeometry:
    """2D CSR spatial grid over ground + building triangles for fast ground height & LOS raycasts."""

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
    ) -> None:
        self.verts = verts
        self.tris = tris
        self.n_ground_tris = int(n_ground_tris)
        self.crowd_pts = crowd_pts
        self.grid_keys = grid_keys
        self.grid_starts = grid_starts
        self.grid_counts = grid_counts
        self.grid_tri_ids = grid_tri_ids
        self.cell_size = float(cell_size)

        # Precompute triangle XZ and Y bounds for ultra-fast culling
        v0 = verts[tris[:, 0]]
        v1 = verts[tris[:, 1]]
        v2 = verts[tris[:, 2]]
        self.tri_min = np.minimum(np.minimum(v0, v1), v2)
        self.tri_max = np.maximum(np.maximum(v0, v1), v2)

    def save_cache(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            verts=self.verts,
            tris=self.tris,
            n_ground_tris=np.int64(self.n_ground_tris),
            crowd_pts=self.crowd_pts,
            grid_keys=self.grid_keys,
            grid_starts=self.grid_starts,
            grid_counts=self.grid_counts,
            grid_tri_ids=self.grid_tri_ids,
            cell_size=np.float64(self.cell_size),
        )

    @classmethod
    def load_cache(cls, path: Path) -> SpatialTrackGeometry:
        data = np.load(path, allow_pickle=False)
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
        )

    def _query_cell_tris(self, cx: int, cz: int) -> np.ndarray:
        key = ((int(cx) + KEY_BIAS) << 20) | (int(cz) + KEY_BIAS)
        idx = int(np.searchsorted(self.grid_keys, key))
        if idx < len(self.grid_keys) and self.grid_keys[idx] == key:
            s = int(self.grid_starts[idx])
            c = int(self.grid_counts[idx])
            return self.grid_tri_ids[s : s + c]
        return np.empty(0, dtype=np.int32)

    def _query_box_tris(self, x0: float, x1: float, z0: float, z1: float) -> np.ndarray:
        cx0 = int(np.floor(x0 / self.cell_size))
        cx1 = int(np.floor(x1 / self.cell_size))
        cz0 = int(np.floor(z0 / self.cell_size))
        cz1 = int(np.floor(z1 / self.cell_size))
        cxs = np.arange(cx0, cx1 + 1, dtype=np.int64)
        czs = np.arange(cz0, cz1 + 1, dtype=np.int64)
        gx, gz = np.meshgrid(cxs, czs, indexing="ij")
        keys = _pack_cell(gx.ravel(), gz.ravel())
        idxs = np.searchsorted(self.grid_keys, keys)
        valid = (idxs < len(self.grid_keys)) & (self.grid_keys[np.minimum(idxs, len(self.grid_keys) - 1)] == keys)
        if not np.any(valid):
            return np.empty(0, dtype=np.int32)
        chunks = [
            self.grid_tri_ids[int(self.grid_starts[i]) : int(self.grid_starts[i] + self.grid_counts[i])]
            for i in idxs[valid]
        ]
        if len(chunks) == 1:
            return chunks[0]
        return np.unique(np.concatenate(chunks))

    def sample_ground_y(self, x: float, z: float, ref_y: float, max_delta: float = 12.0) -> float | None:
        """Vertical ray-triangle hit on ground meshes returning Y closest to ref_y within max_delta."""
        cx = int(np.floor(x / self.cell_size))
        cz = int(np.floor(z / self.cell_size))
        tri_ids = self._query_cell_tris(cx, cz)
        if len(tri_ids) == 0:
            return None
        tri_ids = tri_ids[tri_ids < self.n_ground_tris]
        if len(tri_ids) == 0:
            return None

        # AABB filter in XZ and Y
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

        # 2D barycentric in XZ plane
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
        cx = int(np.floor(p[0] / self.cell_size))
        cz = int(np.floor(p[2] / self.cell_size))
        tri_ids = self._query_cell_tris(cx, cz)
        if len(tri_ids) == 0:
            return False
        b_ids = tri_ids[tri_ids >= self.n_ground_tris]
        if len(b_ids) == 0:
            return False
        # Check if there is a building triangle directly overhead within 12 m AND near p's XZ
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
        # Verify vertical ray hit above p[1]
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

    def _query_ray_cells_tris(self, p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
        """Return unique triangle IDs only along the 2D grid cells crossed by segment p0 -> p1."""
        cs = self.cell_size
        x0, z0 = float(p0[0]) / cs, float(p0[2]) / cs
        x1, z1 = float(p1[0]) / cs, float(p1[2]) / cs

        cx, cz = int(math.floor(x0)), int(math.floor(z0))
        cx_end, cz_end = int(math.floor(x1)), int(math.floor(z1))
        if cx == cx_end and cz == cz_end:
            return self._query_cell_tris(cx, cz)

        dx = x1 - x0
        dz = z1 - z0
        step_x = 1 if dx > 0 else (-1 if dx < 0 else 0)
        step_z = 1 if dz > 0 else (-1 if dz < 0 else 0)

        t_delta_x = abs(1.0 / dx) if dx != 0.0 else 1e30
        t_delta_z = abs(1.0 / dz) if dz != 0.0 else 1e30

        t_max_x = ((cx + 1.0 - x0) * t_delta_x) if step_x > 0 else (((x0 - cx) * t_delta_x) if step_x < 0 else 1e30)
        t_max_z = ((cz + 1.0 - z0) * t_delta_z) if step_z > 0 else (((z0 - cz) * t_delta_z) if step_z < 0 else 1e30)

        chunks: list[np.ndarray] = []
        max_steps = abs(cx_end - cx) + abs(cz_end - cz) + 4
        for _ in range(max_steps):
            t_ids = self._query_cell_tris(cx, cz)
            if len(t_ids):
                chunks.append(t_ids)
            if cx == cx_end and cz == cz_end:
                break
            if t_max_x < t_max_z:
                t_max_x += t_delta_x
                cx += step_x
            else:
                t_max_z += t_delta_z
                cz += step_z

        if not chunks:
            return np.empty(0, dtype=np.int32)
        if len(chunks) == 1:
            return chunks[0]
        return np.unique(np.concatenate(chunks))

    def is_segment_visible(
        self,
        p0: np.ndarray,
        p1: np.ndarray,
        t_min: float = 0.02,
        t_max: float = 0.985,
    ) -> bool:
        """Fast single-segment Moller-Trumbore visibility check using 2D DDA cell traversal."""
        tri_ids = self._query_ray_cells_tris(p0, p1)
        if len(tri_ids) == 0:
            return True

        seg_min = np.minimum(p0, p1)
        seg_max = np.maximum(p0, p1)
        sub = (
            (self.tri_max[tri_ids, 0] >= seg_min[0])
            & (self.tri_min[tri_ids, 0] <= seg_max[0])
            & (self.tri_max[tri_ids, 2] >= seg_min[2])
            & (self.tri_min[tri_ids, 2] <= seg_max[2])
            & (self.tri_max[tri_ids, 1] >= seg_min[1])
            & (self.tri_min[tri_ids, 1] <= seg_max[1])
        )
        cand = tri_ids[sub]
        if len(cand) == 0:
            return True

        t_idx = self.tris[cand]
        v0 = self.verts[t_idx[:, 0]]
        v1 = self.verts[t_idx[:, 1]]
        v2 = self.verts[t_idx[:, 2]]
        e1 = v1 - v0
        e2 = v2 - v0
        d = p1 - p0

        pvec = np.cross(d, e2)
        det = np.einsum("ij,ij->i", e1, pvec)
        ok = np.abs(det) > 1e-6
        if not np.any(ok):
            return True
        inv_det = 1.0 / det[ok]
        tvec = p0 - v0[ok]
        u = np.einsum("ij,ij->i", tvec, pvec[ok]) * inv_det
        ok_u = (u >= 0.0) & (u <= 1.0)
        if not np.any(ok_u):
            return True
        qvec = np.cross(tvec[ok_u], e1[ok][ok_u])
        v = np.einsum("j,ij->i", d, qvec) * inv_det[ok_u]
        ok_uv = (v >= 0.0) & (u[ok_u] + v <= 1.0)
        if not np.any(ok_uv):
            return True
        t_hit = np.einsum("ij,ij->i", e2[ok][ok_u][ok_uv], qvec[ok_uv]) * inv_det[ok_u][ok_uv]
        return not bool(np.any((t_hit > t_min) & (t_hit < t_max)))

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
        return np.array([self.is_segment_visible(p0, pts[i], t_min=t_min, t_max=t_max) for i in range(len(pts))], dtype=bool)


def _build_spatial_grid(verts: np.ndarray, tris: np.ndarray, cell_size: float = CELL_SIZE) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    min_xz = np.minimum(np.minimum(v0[:, [0, 2]], v1[:, [0, 2]]), v2[:, [0, 2]])
    max_xz = np.maximum(np.maximum(v0[:, [0, 2]], v1[:, [0, 2]]), v2[:, [0, 2]])

    c0 = np.floor(min_xz / cell_size).astype(np.int64)
    c1 = np.floor(max_xz / cell_size).astype(np.int64)
    dx = c1[:, 0] - c0[:, 0] + 1
    dz = c1[:, 1] - c0[:, 1] + 1
    span = dx * dz

    # Fast path for single-cell triangles
    single_mask = span == 1
    single_ids = np.nonzero(single_mask)[0].astype(np.int32)
    single_keys = _pack_cell(c0[single_mask, 0], c0[single_mask, 1])

    # Multi-cell triangles (filter absurdly huge horizon tris > 400 cells so skyboxes don't bloat grid)
    multi_mask = (span > 1) & (span <= 400)
    multi_idxs = np.nonzero(multi_mask)[0]

    extra_keys: list[np.ndarray] = []
    extra_ids: list[np.ndarray] = []
    for tid in multi_idxs:
        cx0, cz0 = int(c0[tid, 0]), int(c0[tid, 1])
        cx1, cz1 = int(c1[tid, 0]), int(c1[tid, 1])
        cxs = np.arange(cx0, cx1 + 1, dtype=np.int64)
        czs = np.arange(cz0, cz1 + 1, dtype=np.int64)
        gx, gz = np.meshgrid(cxs, czs, indexing="ij")
        ks = _pack_cell(gx.ravel(), gz.ravel())
        extra_keys.append(ks)
        extra_ids.append(np.full(len(ks), tid, dtype=np.int32))

    if extra_keys:
        all_keys = np.concatenate([single_keys, *extra_keys])
        all_ids = np.concatenate([single_ids, *extra_ids])
    else:
        all_keys = single_keys
        all_ids = single_ids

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


def build_or_load_targa_geometry(
    scn_path: Path,
    gmt_dir: Path,
    cache_path: Path,
    *,
    rebuild: bool = False,
) -> SpatialTrackGeometry:
    """Build or load cached SpatialTrackGeometry for a track SCN + GMT directory."""
    if cache_path.exists() and not rebuild:
        return SpatialTrackGeometry.load_cache(cache_path)

    t0 = time.perf_counter()
    classes = classify_scn_meshes(scn_path, gmt_dir)

    vert_chunks: list[np.ndarray] = []
    tri_chunks: list[np.ndarray] = []
    v_offset = 0
    n_ground_tris = 0

    for group_name in ("ground", "buildings"):
        group_tris = 0
        for p in classes[group_name]:
            v, tr = read_gmt_mesh(p)
            if len(v) == 0 or len(tr) == 0:
                continue
            vert_chunks.append(v)
            tri_chunks.append(tr + v_offset)
            v_offset += len(v)
            group_tris += len(tr)
        if group_name == "ground":
            n_ground_tris = group_tris

    verts = np.vstack(vert_chunks).astype(np.float32, copy=False)
    tris = np.vstack(tri_chunks).astype(np.int32, copy=False)
    crowd_pts = extract_crowd_anchors(classes["crowds"], dedup_cell=4.0)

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
    )
    geom.save_cache(cache_path)
    dt = time.perf_counter() - t0
    print(
        f"[rf2_gmt] Built spatial geometry in {dt:.2f}s: "
        f"{len(verts):,} verts, {len(tris):,} tris ({n_ground_tris:,} ground), "
        f"{len(crowd_pts):,} crowd anchors, {len(g_keys):,} grid cells -> {cache_path}"
    )
    return geom


def main() -> int:
    parser = argparse.ArgumentParser(description="Build/inspect rF2 GMT3 spatial track geometry cache.")
    parser.add_argument("--scn", type=Path, required=True)
    parser.add_argument("--gmt-dir", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()

    geom = build_or_load_targa_geometry(args.scn, args.gmt_dir, args.cache, rebuild=args.rebuild)
    print(
        f"Loaded cache: verts={len(geom.verts):,}, tris={len(geom.tris):,}, "
        f"ground_tris={geom.n_ground_tris:,}, crowd_anchors={len(geom.crowd_pts):,}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
