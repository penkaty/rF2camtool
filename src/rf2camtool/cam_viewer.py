"""Interactive track-agnostic HTML5 Canvas + WebGL 3D GMT camera studio, flightpath editor, and mesh server."""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import struct
import subprocess
import sys
import threading
import webbrowser
from dataclasses import asdict
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np

from rf2camtool import gmt as rf2_gmt
from rf2camtool import tracks as rf2_tracks


def _to_json_safe(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, dict):
        return {k: _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    return obj


def _make_box_tris(centers: np.ndarray, half_ext: np.ndarray, base_color: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Generate shaded triangle vertices (K*12, 3, 3) and colors (K*12, 3) for axis-aligned boxes."""
    if len(centers) == 0:
        return np.empty((0, 3, 3), dtype=np.float32), np.empty((0, 3), dtype=np.float32)

    hx, hy, hz = float(half_ext[0]), float(half_ext[1]), float(half_ext[2])
    unit_v = np.array(
        [
            [-hx, 0.0, -hz],
            [hx, 0.0, -hz],
            [hx, 2 * hy, -hz],
            [-hx, 2 * hy, -hz],
            [-hx, 0.0, hz],
            [hx, 0.0, hz],
            [hx, 2 * hy, hz],
            [-hx, 2 * hy, hz],
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [
            [0, 1, 2], [0, 2, 3],
            [5, 4, 7], [5, 7, 6],
            [4, 0, 3], [4, 3, 7],
            [1, 5, 6], [1, 6, 2],
            [3, 2, 6], [3, 6, 7],
            [4, 5, 1], [4, 1, 0],
        ],
        dtype=np.int32,
    )
    face_shades = np.array([0.75, 0.75, 0.85, 0.85, 0.68, 0.68, 0.92, 0.92, 1.0, 1.0, 0.5, 0.5], dtype=np.float32)

    tris = centers[:, None, None, :] + unit_v[faces][None, :, :, :]
    cols = base_color[None, None, :] * face_shades[None, :, None]
    return (
        tris.reshape(-1, 3, 3).astype(np.float32),
        np.broadcast_to(cols, (len(centers), 12, 3)).reshape(-1, 3).astype(np.float32),
    )


def _expand_billboard_trees(bbs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Expand billboard descriptors [x, y_base, z, half_w, height] into lightweight 12-tri crossed-quad trees."""
    if len(bbs) == 0:
        return np.empty((0, 3, 3), dtype=np.float32), np.empty((0, 3), dtype=np.float32)

    tri_list: list[np.ndarray] = []
    col_list: list[np.ndarray] = []
    c_canopy_a = np.array([0.16, 0.42, 0.17], dtype=np.float32)
    c_canopy_b = np.array([0.12, 0.34, 0.14], dtype=np.float32)
    c_trunk = np.array([0.34, 0.24, 0.15], dtype=np.float32)

    for x, yb, z, hw, hh in bbs:
        hw_f = float(hw)
        hh_f = float(hh)
        yc0 = float(yb) + 0.22 * hh_f
        ym = float(yb) + 0.62 * hh_f
        yt = float(yb) + hh_f
        tw = min(0.45, max(0.18, hw_f * 0.16))
        ytk = float(yb) + 0.38 * hh_f
        w_low = hw_f * 0.85
        w_mid = hw_f

        # Crossed canopy A (X-plane) + B (Z-plane): 8 triangles, plus 4 trunk triangles = 12 tris
        t = np.array(
            [
                # Canopy X-quad lower & upper diamond
                [[x - w_low, yc0, z], [x + w_low, yc0, z], [x + w_mid, ym, z]],
                [[x - w_low, yc0, z], [x + w_mid, ym, z], [x - w_mid, ym, z]],
                [[x - w_mid, ym, z], [x + w_mid, ym, z], [x, yt, z]],
                # Canopy Z-quad lower & upper diamond
                [[x, yc0, z - w_low], [x, yc0, z + w_low], [x, ym, z + w_mid]],
                [[x, yc0, z - w_low], [x, ym, z + w_mid], [x, ym, z - w_mid]],
                [[x, ym, z - w_mid], [x, ym, z + w_mid], [x, yt, z]],
                # Narrow crossed trunk
                [[x - tw, yb, z], [x + tw, yb, z], [x + tw, ytk, z]],
                [[x - tw, yb, z], [x + tw, ytk, z], [x - tw, ytk, z]],
                [[x, yb, z - tw], [x, yb, z + tw], [x, ytk, z + tw]],
                [[x, yb, z - tw], [x, ytk, z + tw], [x, ytk, z - tw]],
            ],
            dtype=np.float32,
        )
        c = np.array(
            [
                c_canopy_a, c_canopy_a, c_canopy_a * 1.1,
                c_canopy_b, c_canopy_b, c_canopy_b * 1.1,
                c_trunk, c_trunk, c_trunk * 0.88, c_trunk * 0.88,
            ],
            dtype=np.float32,
        )
        tri_list.append(t)
        col_list.append(c)

    return np.concatenate(tri_list, axis=0), np.concatenate(col_list, axis=0)


RFM2_MAGIC = 0x52464D32
_RFM2_VTX_DTYPE = np.dtype(
    [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1"), ("a", "u1")]
)

MESH_QUALITY_PRESETS: dict[str, dict[str, float | int]] = {
    "low": {
        "radius": 750.0,
        "max_tris": 120000,
        "bldg_cap": 35000,
        "fence_cap": 15000,
        "prop_cap": 15000,
        "tree_cap": 12000,
        "bb_cap": 700,
        "crowd_cap": 200,
    },
    "med": {
        "radius": 1100.0,
        "max_tris": 220000,
        "bldg_cap": 70000,
        "fence_cap": 30000,
        "prop_cap": 35000,
        "tree_cap": 25000,
        "bb_cap": 1100,
        "crowd_cap": 300,
    },
    "high": {
        "radius": 1400.0,
        "max_tris": 340000,
        "bldg_cap": 115000,
        "fence_cap": 45000,
        "prop_cap": 55000,
        "tree_cap": 40000,
        "bb_cap": 1600,
        "crowd_cap": 400,
    },
}


def _select_nearest_ids(ids: np.ndarray, d2: np.ndarray, limit: int) -> np.ndarray:
    """Keep up to `limit` nearest items without stride-slicing holes inside meshes."""
    if len(ids) <= limit:
        return ids
    if limit <= 0:
        return ids[:0]
    keep = np.argpartition(d2, limit)[:limit]
    return ids[keep]


def _shade_tris(
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    base_rgb: np.ndarray,
    sun: np.ndarray,
    *,
    key_weight: float = 0.42,
) -> np.ndarray:
    """Compute hemisphere + directional sun shading for triangle faces."""
    nrm = np.cross(v1 - v0, v2 - v0)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-6)
    up_fac = (0.5 + 0.5 * np.clip(nrm[:, 1], -1.0, 1.0))[:, None]
    sky = np.array([[0.88, 0.94, 1.04]], dtype=np.float32)
    gnd = np.array([[0.58, 0.54, 0.48]], dtype=np.float32)
    hemi = gnd * (1.0 - up_fac) + sky * up_fac
    sun_key = key_weight * np.abs(nrm @ sun)[:, None]
    return np.clip(base_rgb * ((1.0 - key_weight) * hemi + sun_key), 0.0, 1.0).astype(np.float32)


def extract_local_gmt_mesh(
    geom: rf2_gmt.SpatialTrackGeometry,
    cx: float,
    cy: float,
    cz: float,
    radius: float | None = None,
    max_tris: int | None = None,
    *,
    include_trees: bool = True,
    include_props: bool = True,
    include_crowds: bool = True,
    quality: str = "high",
) -> bytes:
    """Extract shaded local GMT triangles + crowds + fences + trees/props as packed RFM2 binary buffer.

    Format: uint32 magic ('RFM2' LE = 0x52464D32) + uint32 opaque_cnt + uint32 fence_cnt + uint32 tree_cnt
    followed by (opaque_cnt + fence_cnt + tree_cnt) * 3 vertices of (float32 x, y, z + uint8 r, g, b, a).
    """
    preset = MESH_QUALITY_PRESETS.get(str(quality).lower(), MESH_QUALITY_PRESETS["high"])
    eff_radius = float(preset["radius"]) if radius is None else float(radius)
    eff_max_tris = int(preset["max_tris"]) if max_tris is None else int(max_tris)
    bldg_cap = int(preset["bldg_cap"])
    fence_cap = int(preset["fence_cap"])
    prop_cap = int(preset["prop_cap"])
    tree_cap = int(preset["tree_cap"])
    bb_cap = int(preset["bb_cap"])
    crowd_cap = int(preset["crowd_cap"])

    tri_ids = geom._query_box_tris(cx - eff_radius, cx + eff_radius, cz - eff_radius, cz + eff_radius)
    if len(tri_ids) > 0:
        mids = 0.5 * (geom.tri_min[tri_ids] + geom.tri_max[tri_ids])
        d2 = (mids[:, 0] - cx) ** 2 + (mids[:, 2] - cz) ** 2
        in_r = (d2 <= eff_radius * eff_radius) & (np.abs(mids[:, 1] - cy) <= 450.0)
        tri_ids = tri_ids[in_r]
        d2 = d2[in_r]
    else:
        d2 = np.empty(0, dtype=np.float32)

    n_solid = int(getattr(geom, "n_solid_tris", len(geom.tris)))
    gnd_mask = tri_ids < geom.n_ground_tris
    bldg_mask = (tri_ids >= geom.n_ground_tris) & (tri_ids < n_solid)
    fence_mask = tri_ids >= n_solid

    gnd_ids = tri_ids[gnd_mask]
    gnd_d2 = d2[gnd_mask]
    bldg_ids = _select_nearest_ids(tri_ids[bldg_mask], d2[bldg_mask], bldg_cap)
    fence_ids = _select_nearest_ids(tri_ids[fence_mask], d2[fence_mask], fence_cap)

    prop_tri_ids = np.empty(0, dtype=np.int32)
    if include_props and len(getattr(geom, "prop_tris", ())) > 0:
        p_cand = geom._query_box_prop_tris(cx - eff_radius, cx + eff_radius, cz - eff_radius, cz + eff_radius)
        if len(p_cand) > 0:
            pmids = geom.prop_tri_mids[p_cand]
            pd2 = (pmids[:, 0] - cx) ** 2 + (pmids[:, 2] - cz) ** 2
            pin = (pd2 <= eff_radius * eff_radius) & (np.abs(pmids[:, 1] - cy) <= 400.0)
            prop_tri_ids = _select_nearest_ids(p_cand[pin], pd2[pin], prop_cap)

    crowd_tris = np.empty((0, 3, 3), dtype=np.float32)
    crowd_cols = np.empty((0, 3), dtype=np.float32)
    if include_crowds and len(geom.crowd_pts) > 0:
        cd2 = (geom.crowd_pts[:, 0] - cx) ** 2 + (geom.crowd_pts[:, 2] - cz) ** 2
        cin = (cd2 <= 500.0 * 500.0) & (np.abs(geom.crowd_pts[:, 1] - cy) <= 80.0)
        c_near = _select_nearest_ids(geom.crowd_pts[cin], cd2[cin], crowd_cap)
        crowd_tris, crowd_cols = _make_box_tris(
            c_near.astype(np.float32),
            np.array([0.32, 0.88, 0.32], dtype=np.float32),
            np.array([0.24, 0.82, 0.36], dtype=np.float32),
        )

    # Lowest-LOD Tree extraction
    tree_tri_ids = np.empty(0, dtype=np.int32)
    bb_tris = np.empty((0, 3, 3), dtype=np.float32)
    bb_cols = np.empty((0, 3), dtype=np.float32)
    if include_trees:
        if len(geom.tree_tris) > 0:
            t_cand = geom._query_box_tree_tris(cx - eff_radius, cx + eff_radius, cz - eff_radius, cz + eff_radius)
            if len(t_cand) > 0:
                tmids = geom.tree_tri_mids[t_cand]
                td2 = (tmids[:, 0] - cx) ** 2 + (tmids[:, 2] - cz) ** 2
                tin = (td2 <= eff_radius * eff_radius) & (np.abs(tmids[:, 1] - cy) <= 380.0)
                tree_tri_ids = _select_nearest_ids(t_cand[tin], td2[tin], tree_cap)
        if len(geom.tree_billboards) > 0:
            b_cand = geom._query_box_billboards(cx - eff_radius, cx + eff_radius, cz - eff_radius, cz + eff_radius)
            if len(b_cand) > 0:
                bbs = geom.tree_billboards[b_cand]
                bd2 = (bbs[:, 0] - cx) ** 2 + (bbs[:, 2] - cz) ** 2
                bin_r = (bd2 <= eff_radius * eff_radius) & (np.abs(bbs[:, 1] - cy) <= 320.0)
                bbs = _select_nearest_ids(bbs[bin_r], bd2[bin_r], bb_cap)
                bb_tris, bb_cols = _expand_billboard_trees(bbs)

    used_non_ground = (
        len(bldg_ids) + len(fence_ids) + len(prop_tri_ids) + len(crowd_tris) + len(tree_tri_ids) + len(bb_tris)
    )
    rem_budget = max(24000, eff_max_tris - used_non_ground)
    gnd_ids = _select_nearest_ids(gnd_ids, gnd_d2, rem_budget)

    sun = np.array([0.45, 0.82, 0.35], dtype=np.float32)
    sun /= np.linalg.norm(sun)

    opaque_tris: list[np.ndarray] = []
    opaque_cols: list[np.ndarray] = []
    fence_tri_chunks: list[np.ndarray] = []
    fence_col_chunks: list[np.ndarray] = []
    tree_tri_chunks: list[np.ndarray] = []
    tree_col_chunks: list[np.ndarray] = []

    if len(gnd_ids) > 0:
        gt = geom.tris[gnd_ids]
        gv0, gv1, gv2 = geom.verts[gt[:, 0]], geom.verts[gt[:, 1]], geom.verts[gt[:, 2]]
        nrm = np.cross(gv1 - gv0, gv2 - gv0)
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-6)
        slope_steep = np.abs(nrm[:, 1]) < 0.78
        base_g = np.where(
            slope_steep[:, None],
            np.array([[0.46, 0.42, 0.33]], dtype=np.float32),
            np.array([[0.34, 0.44, 0.29]], dtype=np.float32),
        )
        raw_surf = getattr(geom, "ground_surf", None)
        if raw_surf is not None and len(raw_surf) >= geom.n_ground_tris:
            gsurf = raw_surf[gnd_ids]
            surf_palette = np.array(
                [
                    [0.34, 0.44, 0.29],  # SURF_GRASS (0)
                    [0.23, 0.24, 0.26],  # SURF_ASPHALT (1)
                    [0.76, 0.32, 0.28],  # SURF_KERB (2)
                    [0.65, 0.58, 0.45],  # SURF_GRAVEL (3)
                    [0.86, 0.86, 0.84],  # SURF_PAINT (4)
                    [0.24, 0.44, 0.62],  # SURF_WATER (5)
                    [0.38, 0.39, 0.41],  # SURF_CONCRETE (6)
                ],
                dtype=np.float32,
            )
            non_grass = (gsurf > 0) & (gsurf < len(surf_palette))
            if np.any(non_grass):
                base_g[non_grass] = surf_palette[gsurf[non_grass]]
        opaque_tris.append(np.stack([gv0, gv1, gv2], axis=1))
        opaque_cols.append(_shade_tris(gv0, gv1, gv2, base_g, sun, key_weight=0.40))

    if len(bldg_ids) > 0:
        bt = geom.tris[bldg_ids]
        bv0, bv1, bv2 = geom.verts[bt[:, 0]], geom.verts[bt[:, 1]], geom.verts[bt[:, 2]]
        base_b = np.array([[0.76, 0.64, 0.52]], dtype=np.float32)
        opaque_tris.append(np.stack([bv0, bv1, bv2], axis=1))
        opaque_cols.append(_shade_tris(bv0, bv1, bv2, base_b, sun, key_weight=0.44))

    if len(prop_tri_ids) > 0:
        pt = geom.prop_tris[prop_tri_ids]
        pv0, pv1, pv2 = geom.prop_verts[pt[:, 0]], geom.prop_verts[pt[:, 1]], geom.prop_verts[pt[:, 2]]
        base_p = np.array([[0.60, 0.64, 0.70]], dtype=np.float32)
        opaque_tris.append(np.stack([pv0, pv1, pv2], axis=1))
        opaque_cols.append(_shade_tris(pv0, pv1, pv2, base_p, sun, key_weight=0.44))

    if len(crowd_tris) > 0:
        opaque_tris.append(crowd_tris)
        opaque_cols.append(crowd_cols)

    if len(fence_ids) > 0:
        ft = geom.tris[fence_ids]
        fv0, fv1, fv2 = geom.verts[ft[:, 0]], geom.verts[ft[:, 1]], geom.verts[ft[:, 2]]
        base_f = np.array([[0.64, 0.70, 0.76]], dtype=np.float32)
        fence_tri_chunks.append(np.stack([fv0, fv1, fv2], axis=1))
        fence_col_chunks.append(_shade_tris(fv0, fv1, fv2, base_f, sun, key_weight=0.32))

    if len(tree_tri_ids) > 0:
        tt = geom.tree_tris[tree_tri_ids]
        tv0, tv1, tv2 = geom.tree_verts[tt[:, 0]], geom.tree_verts[tt[:, 1]], geom.tree_verts[tt[:, 2]]
        base_t = np.array([[0.18, 0.39, 0.16]], dtype=np.float32)
        tree_tri_chunks.append(np.stack([tv0, tv1, tv2], axis=1))
        tree_col_chunks.append(_shade_tris(tv0, tv1, tv2, base_t, sun, key_weight=0.38))

    if len(bb_tris) > 0:
        tree_tri_chunks.append(bb_tris)
        tree_col_chunks.append(bb_cols)

    if not opaque_tris and not fence_tri_chunks and not tree_tri_chunks:
        return struct.pack("<4I", RFM2_MAGIC, 0, 0, 0)

    all_t: list[np.ndarray] = []
    all_c: list[np.ndarray] = []
    opaque_cnt = 0
    fence_cnt = 0
    tree_cnt = 0
    if opaque_tris:
        ot = np.concatenate(opaque_tris, axis=0).astype(np.float32, copy=False)
        oc = np.concatenate(opaque_cols, axis=0).astype(np.float32, copy=False)
        opaque_cnt = len(ot)
        all_t.append(ot)
        all_c.append(oc)
    if fence_tri_chunks:
        ft_arr = np.concatenate(fence_tri_chunks, axis=0).astype(np.float32, copy=False)
        fc_arr = np.concatenate(fence_col_chunks, axis=0).astype(np.float32, copy=False)
        fence_cnt = len(ft_arr)
        all_t.append(ft_arr)
        all_c.append(fc_arr)
    if tree_tri_chunks:
        tr_t = np.concatenate(tree_tri_chunks, axis=0).astype(np.float32, copy=False)
        tr_c = np.concatenate(tree_col_chunks, axis=0).astype(np.float32, copy=False)
        tree_cnt = len(tr_t)
        all_t.append(tr_t)
        all_c.append(tr_c)

    joined_t = np.concatenate(all_t, axis=0)
    joined_c = np.clip(np.concatenate(all_c, axis=0) * 255.0, 0.0, 255.0).astype(np.uint8)
    packed = np.empty((opaque_cnt + fence_cnt + tree_cnt, 3), dtype=_RFM2_VTX_DTYPE)
    packed["x"] = joined_t[:, :, 0]
    packed["y"] = joined_t[:, :, 1]
    packed["z"] = joined_t[:, :, 2]
    packed["r"] = joined_c[:, None, 0]
    packed["g"] = joined_c[:, None, 1]
    packed["b"] = joined_c[:, None, 2]
    packed["a"] = 255
    return struct.pack("<4I", RFM2_MAGIC, opaque_cnt, fence_cnt, tree_cnt) + packed.tobytes()


def serialize_placed_cams(placed: list[dict | Any], track: Any) -> list[dict]:
    """Convert PlacedCam objects or dicts into compact JSON-ready studio camera records."""
    from rf2camtool import cam_gen

    records: list[dict] = []
    for idx, raw in enumerate(placed):
        c = asdict(raw) if hasattr(raw, "__dataclass_fields__") else dict(raw)
        pos = _to_json_safe(c["pos"])
        aim = _to_json_safe(c["aim"])
        anchors = _to_json_safe(c.get("flightpath_anchors") or [])
        ctrl_pts = _to_json_safe(c.get("control_points") or [])
        raw_points = c.get("activation_points") or [
            {"pos": c["act_pos"], "radius": c["act_radius"], "wp_idx": c["act_wp"]}
        ]
        activation_points = []
        for point in raw_points:
            point_data = asdict(point) if hasattr(point, "__dataclass_fields__") else point
            point_pos = _to_json_safe(point_data.get("pos", point_data.get("act", c["act_pos"])))
            point_wp = int(point_data.get("wp_idx", point_data.get("act_wp", c["act_wp"]))) % len(track.pts)
            activation_points.append(
                {
                    "act": [round(float(point_pos[0]), 3), round(float(point_pos[1]), 3), round(float(point_pos[2]), 3)],
                    "rad": round(float(point_data.get("radius", point_data.get("rad", c["act_radius"]))), 2),
                    "act_wp": point_wp,
                }
            )
        act = activation_points[0]["act"]
        act_wp = activation_points[0]["act_wp"]
        records.append(
            {
                "idx": idx,
                "name": str(c["name"]),
                "type": str(c["cam_type"]),
                "group": int(c.get("group", 2)),
                "groups_mask": int(c.get("groups_mask", 1 << (int(c.get("group", 2)) - 1))),
                "pos": [round(float(pos[0]), 3), round(float(pos[1]), 3), round(float(pos[2]), 3)],
                "aim": [round(float(aim[0]), 3), round(float(aim[1]), 3), round(float(aim[2]), 3)],
                "act": [round(float(act[0]), 3), round(float(act[1]), 3), round(float(act[2]), 3)],
                "rad": activation_points[0]["rad"],
                "act_wp": act_wp,
                "seg_s": int(c["seg_start_wp"]),
                "seg_e": int(c["seg_end_wp"]),
                "activation_points": activation_points,
                "km": round(float(track.s[act_wp]) / 1000.0, 3),
                "fov": round(float(c["fov_max"]), 1),
                "fov_min": round(float(c.get("fov_min", c["fov_max"])), 1),
                "min_fov": round(float(c.get("min_fov", 5.0)), 2),
                "max_zoom": round(float(c.get("max_zoom_factor", 0.10)), 3),
                "clip_near": round(
                    float(
                        c.get("clip_near")
                        or cam_gen.default_clip_near(
                            str(c["cam_type"]),
                            int(c["flags1"]),
                            str(c["tier"]),
                            float(c["dy_road"]),
                        )
                    ),
                    3,
                ),
                "clip_far": round(
                    float(
                        c.get("clip_far")
                        or cam_gen.default_clip_far(
                            str(c["cam_type"]),
                            int(c["flags1"]),
                            str(c["tier"]),
                            float(c["dy_road"]),
                        )
                    ),
                    1,
                ),
                "flags1": int(c["flags1"]),
                "tier": str(c["tier"]),
                "dy_g": round(float(c["dy_ground"]), 2),
                "dy_r": round(float(c["dy_road"]), 2),
                "h_dist": round(float(c["horiz_dist"]), 2),
                "vis_m": round(float(c["vis_span_m"]), 1),
                "hp_clr": round(float(c["hairpin_clearance"]), 1),
                "is_hp": bool(c["is_hairpin"]),
                "is_vil": bool(c.get("is_village", False)),
                "fol_hits": int(c.get("foliage_hits", 0)),
                "mov_rate": round(float(c.get("movement_rate", 0.0)), 4),
                "anchors": [[round(float(v), 3) for v in pt] for pt in anchors],
                "ctrl_pts": [[round(float(v), 3) for v in pt] for pt in ctrl_pts],
            }
        )
    point_anchors = [
        (cam_idx, point_idx, point["act_wp"])
        for cam_idx, cam in enumerate(records)
        for point_idx, point in enumerate(cam["activation_points"])
    ]
    segments = cam_gen.activation_segments_for_anchors(track, point_anchors)
    for cam_idx, cam in enumerate(records):
        for point_idx, point in enumerate(cam["activation_points"]):
            point["seg_s"], point["seg_e"], point["span_m"] = segments[(cam_idx, point_idx)]
        if cam["activation_points"]:
            cam["seg_s"] = cam["activation_points"][0]["seg_s"]
            cam["seg_e"] = cam["activation_points"][0]["seg_e"]
            cam["vis_m"] = cam["activation_points"][0]["span_m"]
    return records


def empty_studio_payload(active_group: int = 1) -> dict:
    """Return an empty studio payload used when launching without a track pre-loaded."""
    return {
        "loaded": False,
        "display_name": "No Track Loaded",
        "slug": "track",
        "source_kind": "loose",
        "track_len_m": 0.0,
        "wp_step_m": 5.0,
        "n_wp": 0,
        "step": 1,
        "active_group": int(active_group),
        "group_counts": {"1": 0, "2": 0, "3": 0, "4": 0},
        "out_cam_path": "",
        "gen_params": {
            "preset": "spectator",
            "target_count": 20,
            "spacing": 240.0,
            "eye_height": 1.80,
            "static_ratio": 0.13,
            "auto_zoom_ratio": 0.0,
            "flightpath_ratio": 0.10,
            "flightpath_style": "dolly",
            "helicam_ratio": 0.0,
            "heli_altitude": 35.0,
            "heli_offset": 24.0,
            "heli_auto_zoom": True,
            "clip_far": 10000.0,
            "path_move_mode": "chase",
        },
        "track_xyz": [],
        "track_wp_lr_off": [],
        "track_fast_xyz": [],
        "track_hp": [],
        "sectors": None,
        "aiw_sectors": None,
        "aiw_path": "",
        "g1_xz": [],
        "crowd_xz": [],
        "cams": [],
        "overrides": {},
        "has_draft": False,
        "draft_saved_at": "",
        "draft_groups": [],
        "draft_meta_by_group": {},
    }


def write_html_review(
    out_path: Path,
    *,
    track: Any,
    placed: list[dict],
    g1_positions: np.ndarray,
    crowd_pts: np.ndarray,
    track_name: str = "rFactor 2 Track",
    track_slug: str = "track",
    source_kind: str = "loose",
    active_group: int = 1,
    group_counts: dict[int, int] | None = None,
    out_cam_path: str = "",
    gen_params: dict | None = None,
) -> None:
    """Generate a single-file track-agnostic HTML5 Canvas + WebGL 3D camera studio file."""
    from rf2camtool import cam_gen

    step = max(1, int(round(10.0 / getattr(track, "wp_step_m", 5.0))))
    pts_sub = track.pts[::step]
    hp_sub = track.is_hairpin[::step]
    cam_records = serialize_placed_cams(placed, track)
    g_counts = group_counts or {
        g: (len(cam_records) if g == int(active_group) else 0) for g in (1, 2, 3, 4)
    }
    gp = gen_params or {
        "target_count": max(6, len(cam_records)),
        "spacing": round(float(track.total_len) / max(1, len(cam_records)), 1),
        "eye_height": 1.80,
        "static_ratio": 0.13,
        "flightpath_ratio": 0.10,
        "flightpath_style": "dolly",
    }

    payload = {
        "loaded": True,
        "display_name": track_name,
        "slug": track_slug,
        "source_kind": source_kind,
        "track_len_m": round(float(track.total_len), 1),
        "track_len_exact_m": float(track.total_len),
        "wp_step_m": round(float(getattr(track, "wp_step_m", 5.0)), 3),
        "n_wp": len(track.pts),
        "step": step,
        "active_group": int(active_group),
        "group_counts": {str(k): int(v) for k, v in g_counts.items()},
        "out_cam_path": out_cam_path,
        "gen_params": gp,
        "track_xyz": np.round(pts_sub, 2).tolist(),
        "track_wp_xyz": np.round(track.pts, 2).tolist(),
        "track_wp_lr_off": np.round(cam_gen.compute_track_edge_offsets(track), 2).tolist(),
        "track_fast_xyz": np.round(
            track.fast_pts if getattr(track, "fast_pts", None) is not None else track.pts, 2
        ).tolist(),
        "track_s": np.round(track.s, 3).tolist(),
        "track_hp": hp_sub.astype(int).tolist(),
        "sectors": cam_gen.get_track_timing_sectors(track),
        "aiw_sectors": cam_gen.get_track_timing_sectors(track),
        "aiw_path": "",
        "g1_xz": np.round(g1_positions[:, [0, 2]], 1).tolist() if len(g1_positions) else [],
        "crowd_xz": np.round(crowd_pts[:: (4 if len(crowd_pts) > 200 else 1), [0, 2]], 1).tolist() if len(crowd_pts) else [],
        "cams": cam_records,
        "overrides": {},
        "has_draft": False,
        "draft_saved_at": "",
        "draft_groups": [],
        "draft_meta_by_group": {},
    }
    html = render_studio_html(payload)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")


def render_studio_html(payload: dict) -> str:
    """Render the self-contained interactive camera studio HTML from a studio payload dict."""
    from rf2camtool import cam_gen
    track_name = str(payload.get("display_name") or "rF2 Camera Studio")
    page_title = f"{track_name} — rF2 Camera Studio" if payload.get("loaded") else "rF2 Camera Studio"
    init_group = int(payload.get("active_group") or 1)
    if init_group not in (1, 2, 3, 4):
        init_group = 1
    g_counts = payload.get("group_counts") or {}
    gbtn_html = "\n      ".join(
        f'<button class="gbtn{" active" if g == init_group else ""}" data-g="{g}">G{g} ({int(g_counts.get(str(g), 0))})</button>'
        for g in (1, 2, 3, 4)
    )
    wiz_gbtn_html = "\n            ".join(
        f'<button class="btn wiz-gbtn{" active" if g == init_group else ""}" data-g="{g}">Group {g}</button>'
        for g in (1, 2, 3, 4)
    )
    data_json = json.dumps(payload, separators=(",", ":"))

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>{page_title}</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: #0f1216; color: #e6edf3; display: grid; grid-template-columns: 360px 1fr 430px; height: 100vh; overflow: hidden; }}
  body.wide3d {{ grid-template-columns: 310px 1fr 620px; }}
  .panel {{ background: #161b22; border-right: 1px solid #30363d; display: flex; flex-direction: column; overflow: hidden; }}
  .panel-right {{ border-right: none; border-left: 1px solid #30363d; }}
  .group-banner {{ padding: 8px 12px; display: flex; flex-direction: column; gap: 6px; border-bottom: 1px solid #30363d; background: #1b2432; }}
  .group-banner.g1 {{ background: linear-gradient(90deg, #3b1d24, #1b222c); border-bottom-color: #f85149; }}
  .group-banner.g2 {{ background: linear-gradient(90deg, #132d22, #1b222c); border-bottom-color: #2ea043; }}
  .group-banner.g3 {{ background: linear-gradient(90deg, #172742, #1b222c); border-bottom-color: #388bfd; }}
  .group-banner.g4 {{ background: linear-gradient(90deg, #2b1d3e, #1b222c); border-bottom-color: #a371f7; }}
  .gb-top {{ display: flex; justify-content: space-between; align-items: center; gap: 6px; }}
  .gb-badge {{ font-size: 11px; font-weight: 700; letter-spacing: 0.4px; padding: 2px 7px; border-radius: 4px; background: rgba(255,255,255,0.12); color: #fff; }}
  .src-pill {{ font-size: 10px; padding: 2px 6px; border-radius: 4px; background: #21262d; color: #8b949e; border: 1px solid #30363d; }}
  .group-tabs {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 4px; }}
  .gbtn {{ background: #0d1117; color: #8b949e; border: 1px solid #30363d; border-radius: 5px; padding: 4px 4px; font-size: 11px; cursor: pointer; font-weight: 600; }}
  .gbtn.active {{ background: #1f6feb; color: #fff; border-color: #58a6ff; }}
  .pool-counter-bar {{ display: grid; grid-template-columns: 1fr 1fr; gap: 4px; }}
  .pool-pill {{ background: rgba(13,17,23,0.85); color: #8b949e; border: 1px solid #30363d; border-radius: 5px; padding: 3px 6px; font-size: 10px; font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-variant-numeric: tabular-nums; text-align: center; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; cursor: help; }}
  .pool-pill.warn {{ color: #e3b341; border-color: #9e6a03; background: rgba(158,106,3,0.16); }}
  .pool-pill.over {{ color: #ff7b72; border-color: #f85149; background: rgba(248,81,73,0.18); font-weight: 600; }}
  .hdr {{ padding: 8px 12px; border-bottom: 1px solid #30363d; display: flex; justify-content: space-between; align-items: center; gap: 8px; }}
  .hdr h1 {{ margin: 0 0 2px; font-size: 13px; font-weight: 600; }}
  .stats {{ font-size: 11px; color: #8b949e; line-height: 1.35; }}
  .regen-box {{ padding: 8px 12px; border-bottom: 1px solid #30363d; background: #12171f; font-size: 11px; }}
  .regen-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 6px; margin-top: 6px; }}
  .regen-grid label {{ display: block; color: #8b949e; font-size: 10px; margin-bottom: 2px; }}
  .regen-grid input, .regen-grid select {{ width: 100%; padding: 3px 6px; background: #0d1117; border: 1px solid #30363d; border-radius: 4px; color: #e6edf3; font-size: 11px; }}
  .filters {{ display: flex; flex-wrap: wrap; gap: 4px; padding: 6px 10px; border-bottom: 1px solid #30363d; }}
  .btn {{ background: #21262d; color: #c9d1d9; border: 1px solid #30363d; border-radius: 5px; padding: 4px 8px; font-size: 11px; cursor: pointer; }}
  .btn:hover {{ background: #30363d; }}
  .btn:disabled {{ opacity: 0.4; cursor: default; pointer-events: none; }}
  .btn.active {{ background: #1f6feb; color: #fff; border-color: #388bfd; }}
  .btn-warn.active {{ background: #d29922; color: #000; border-color: #e3b341; font-weight: 600; }}
  .btn-primary {{ background: #238636; border-color: #2ea043; color: #fff; font-weight: 600; padding: 5px 10px; font-size: 12px; }}
  .btn-primary:hover {{ background: #2ea043; }}
  .btn-save {{ background: #1f6feb; border-color: #388bfd; color: #fff; font-weight: 600; padding: 5px 10px; font-size: 12px; }}
  .btn-save:hover {{ background: #388bfd; }}
  .dirty-dot {{ color: #d29922; font-weight: 700; }}
  #search {{ width: calc(100% - 20px); margin: 6px 10px 2px; padding: 5px 8px; background: #0d1117; border: 1px solid #30363d; border-radius: 5px; color: #e6edf3; font-size: 12px; }}
  .list {{ flex: 1; overflow-y: auto; padding: 4px 8px; }}
  .item {{ padding: 6px 8px; border-radius: 6px; margin-bottom: 3px; cursor: pointer; border: 1px solid transparent; font-size: 12px; }}
  .item:hover {{ background: #21262d; }}
  .item:focus-visible {{ outline: 2px solid #58a6ff; outline-offset: -2px; }}
  .item.sel {{ background: #1c2d42; border-color: #388bfd; }}
  .item.multi-sel {{ background: #1d2738; border-color: #d29922; }}
  .item.is-del {{ opacity: 0.45; text-decoration: line-through; }}
  .item .top {{ display: flex; justify-content: space-between; font-weight: 600; gap: 4px; }}
  .item .sub {{ font-size: 10px; color: #8b949e; margin-top: 2px; }}
  .badge {{ display: inline-block; padding: 1px 4px; border-radius: 4px; font-size: 9px; font-weight: 700; margin-left: 2px; }}
  .b-static {{ background: #8957e5; color: #fff; }}
  .b-fp {{ background: #1f6feb; color: #fff; }}
  .b-heli {{ background: #136f63; color: #fff; }}
  .b-zoom {{ background: #9e6a03; color: #fff; }}
  .b-hp {{ background: #d29922; color: #000; }}
  .b-crowd {{ background: #238636; color: #fff; }}
  .b-shared {{ background: #f0883e; color: #000; }}
  .b-del {{ background: #da3633; color: #fff; }}
  .b-swap {{ background: #da3633; color: #fff; }}
  .b-flag {{ background: #30363d; color: #c9d1d9; }}
  .btn-swap-alert {{ border-color: #f85149; color: #ff7b72; }}
  .btn-swap-alert.active {{ background: #da3633; color: #fff; border-color: #ff7b72; }}
  .swap-warn {{ margin: 4px 0 8px; padding: 6px 8px; border-radius: 5px; border: 1px solid #f85149; background: rgba(248,81,73,0.14); color: #ffb4ae; font-size: 11px; line-height: 1.35; }}
  #canvasWrap {{ position: relative; background: #0b0e12; overflow: hidden; }}
  #map {{ display: block; width: 100%; height: 100%; cursor: grab; }}
  #map.draw-mode, #map.add-camera-mode, #map.edit-sectors-mode {{ cursor: crosshair; }}
  #map:active {{ cursor: grabbing; }}
  .overlay-bar {{ position: absolute; top: 10px; left: 10px; right: 80px; display: flex; gap: 6px; flex-wrap: wrap; background: rgba(22,27,34,0.92); padding: 6px 10px; border-radius: 8px; border: 1px solid #30363d; font-size: 11px; align-items: center; }}
  .overlay-bar label {{ display: flex; align-items: center; gap: 4px; cursor: pointer; }}
  .sector-edit-bar {{ position: absolute; top: 52px; left: 10px; display: none; gap: 6px; flex-wrap: wrap; align-items: center; background: rgba(22,27,34,0.95); padding: 6px 10px; border-radius: 8px; border: 1px solid #388bfd; font-size: 11px; z-index: 5; box-shadow: 0 4px 14px rgba(0,0,0,0.45); }}
  .sector-edit-bar.open {{ display: flex; }}
  .sector-edit-hint {{ color: #8b949e; font-size: 11px; margin: 0 4px; }}
  .map-bottom-stack {{ position: absolute; bottom: 10px; left: 10px; right: 10px; display: flex; flex-direction: column; gap: 6px; pointer-events: none; z-index: 4; }}
  .legend {{ align-self: flex-start; pointer-events: auto; background: rgba(22,27,34,0.9); padding: 5px 10px; border-radius: 6px; border: 1px solid #30363d; font-size: 11px; color: #8b949e; max-width: 100%; }}
  .circuit-playback-bar {{ pointer-events: auto; background: rgba(22,27,34,0.94); border: 1px solid #30363d; border-radius: 8px; padding: 7px 10px; display: flex; flex-direction: column; gap: 6px; box-shadow: 0 4px 16px rgba(0,0,0,0.45); }}
  .cp-controls {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; font-size: 11px; }}
  .cp-track-wrap {{ position: relative; height: 24px; border-radius: 5px; background: #0d1117; border: 1px solid #30363d; overflow: hidden; user-select: none; }}
  .cp-sectors {{ width: 100%; height: 100%; display: flex; position: relative; z-index: 0; }}
  .cp-sec {{ height: 100%; display: flex; align-items: center; justify-content: center; font-size: 10px; font-weight: 600; letter-spacing: 0.3px; color: rgba(230,237,243,0.88); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; padding: 0 4px; border-right: 2px solid rgba(230,237,243,0.45); }}
  .cp-sec:last-child {{ border-right: none; }}
  .cp-sec.cp-s1 {{ background: rgba(56,139,253,0.16); }}
  .cp-sec.cp-s2 {{ background: rgba(46,160,67,0.16); }}
  .cp-sec.cp-s3 {{ background: rgba(210,153,34,0.16); }}
  .cp-fill {{ position: absolute; top: 0; bottom: 0; left: 0; width: 0%; background: rgba(88,166,255,0.22); pointer-events: none; z-index: 1; }}
  .cp-thumb {{ position: absolute; top: 0; bottom: 0; left: 0%; width: 3px; background: #ffd33d; box-shadow: 0 0 6px rgba(255,211,61,0.95); transform: translateX(-50%); pointer-events: none; z-index: 2; }}
  .cp-range {{ position: absolute; inset: 0; width: 100%; height: 100%; margin: 0; opacity: 0; cursor: pointer; z-index: 3; }}
  .peek-wrap {{ padding: 8px 10px; border-bottom: 1px solid #30363d; background: #0d1117; position: relative; display: flex; flex-direction: column; }}
  .peek-wrap:fullscreen {{ padding: 0; width: 100vw; height: 100vh; background: #000; }}
  .peek-wrap:fullscreen #glPeek {{ width: 100%; height: 100%; aspect-ratio: auto; border: none; border-radius: 0; flex: 1; }}
  #glPeek {{ width: 100%; aspect-ratio: 16 / 9; display: block; border-radius: 6px; border: 1px solid #30363d; background: #101820; outline: none; }}
  .fs-hud {{ display: none; position: absolute; top: 12px; left: 12px; right: 12px; justify-content: space-between; align-items: center; pointer-events: none; gap: 8px; }}
  .peek-wrap:fullscreen .fs-hud {{ display: flex; }}
  .fs-card {{ pointer-events: auto; background: rgba(13,17,23,0.84); border: 1px solid #30363d; border-radius: 8px; padding: 6px 10px; font-size: 12px; display: flex; gap: 10px; align-items: center; }}
  .fs-help {{ display: none; position: absolute; bottom: 48px; left: 12px; background: rgba(13,17,23,0.82); border: 1px solid #30363d; border-radius: 6px; padding: 5px 10px; font-size: 11px; color: #c9d1d9; }}
  .peek-wrap:fullscreen .fs-help {{ display: block; }}
  .peek-pending-bar {{ display: none; align-items: center; justify-content: space-between; gap: 6px; margin-top: 6px; padding: 5px 8px; border-radius: 6px; border: 1px solid #2ea043; background: rgba(35,134,54,0.16); font-size: 11px; color: #e6edf3; }}
  .peek-wrap:fullscreen .peek-pending-bar {{ position: absolute; bottom: 48px; right: 12px; z-index: 5; background: rgba(13,17,23,0.92); margin-top: 0; }}
  .peek-pending-info {{ font-family: ui-monospace, SFMono-Regular, Consolas, monospace; color: #aff5b4; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
  .peek-wrap:fullscreen .scrub-row {{ position: absolute; bottom: 8px; left: 12px; right: 12px; background: rgba(13,17,23,0.86); padding: 6px 10px; border-radius: 8px; border: 1px solid #30363d; margin-top: 0; }}
  .scrub-row {{ display: flex; align-items: center; gap: 6px; margin-top: 6px; font-size: 11px; color: #8b949e; flex-wrap: wrap; }}
  .scrub-row input[type=range] {{ flex: 1; min-width: 70px; }}
  .form-body {{ padding: 8px 10px; overflow-y: auto; flex: 1; font-size: 12px; }}
  .kv {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 5px 6px; margin-bottom: 8px; background: #0d1117; padding: 7px; border-radius: 6px; border: 1px solid #30363d; }}
  .kv div span {{ display: block; font-size: 10px; color: #8b949e; }}
  .field {{ margin-bottom: 6px; }}
  .field label {{ display: block; font-size: 10px; color: #8b949e; margin-bottom: 2px; }}
  .field input, .field select {{ width: 100%; padding: 4px 6px; background: #0d1117; border: 1px solid #30363d; border-radius: 5px; color: #e6edf3; font-size: 11px; }}
  .row3 {{ display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 6px; }}
  .row2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }}
  .group-share {{ display: flex; align-items: center; gap: 10px; background: #0d1117; border: 1px solid #30363d; border-radius: 5px; padding: 5px 8px; margin-bottom: 7px; font-size: 11px; }}
  .group-share label {{ display: flex; align-items: center; gap: 3px; cursor: pointer; margin: 0; color: #e6edf3; }}
  .fp-box {{ background: #0d1117; border: 1px solid #30363d; border-radius: 6px; padding: 7px; margin: 7px 0; }}
  .anchor-row {{ display: grid; grid-template-columns: 24px 1fr 1fr 1fr auto auto; gap: 4px; align-items: center; margin-top: 4px; font-size: 10px; }}
  .anchor-row input {{ width: 100%; padding: 2px 4px; background: #161b22; border: 1px solid #30363d; border-radius: 3px; color: #e6edf3; font-size: 10px; }}
  .anchor-row.active-pt {{ background: #1c2d42; padding: 2px; border-radius: 4px; }}
  .modal-bg {{ position: fixed; inset: 0; background: rgba(7,10,14,0.82); backdrop-filter: blur(4px); display: none; align-items: center; justify-content: center; z-index: 9999; padding: 16px; }}
  .modal-bg.open {{ display: flex; }}
  .modal {{ width: min(680px, 100%); max-height: 88vh; background: #161b22; border: 1px solid #30363d; border-radius: 10px; display: flex; flex-direction: column; overflow: hidden; box-shadow: 0 20px 60px rgba(0,0,0,0.65); }}
  .modal-hdr {{ padding: 12px 16px; border-bottom: 1px solid #30363d; display: flex; justify-content: space-between; align-items: center; }}
  .modal-body {{ padding: 14px 16px; overflow-y: auto; display: flex; flex-direction: column; gap: 12px; font-size: 12px; }}
  .modal-row {{ display: flex; gap: 6px; align-items: center; }}
  .modal-row input {{ flex: 1; padding: 6px 9px; background: #0d1117; border: 1px solid #30363d; border-radius: 6px; color: #e6edf3; font-size: 12px; }}
  .track-list {{ max-height: 220px; overflow-y: auto; border: 1px solid #30363d; border-radius: 6px; background: #0d1117; padding: 4px; display: flex; flex-direction: column; gap: 3px; }}
  .t-row {{ display: flex; justify-content: space-between; align-items: center; padding: 6px 9px; border-radius: 5px; cursor: pointer; gap: 8px; border: 1px solid transparent; }}
  .t-row:hover {{ background: #1f2937; }}
  .t-row.sel {{ background: #1c2d42; border-color: #388bfd; }}
  .tp-lay-btn.sel {{ background: #1f6feb; border-color: #58a6ff; color: #fff; font-weight: 600; }}
  .t-kind {{ font-size: 10px; font-weight: 700; padding: 1px 6px; border-radius: 4px; }}
  .t-loose {{ background: #238636; color: #fff; }}
  .t-mas {{ background: #1f6feb; color: #fff; }}
  .footer-actions {{ padding: 8px 10px; border-top: 1px solid #30363d; background: #12171f; flex-shrink: 0; }}
  .wiz-steps {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; margin-bottom: 4px; }}
  .wiz-step {{ padding: 5px 8px; border-radius: 6px; border: 1px solid #30363d; background: #0d1117; color: #8b949e; font-size: 11px; text-align: center; font-weight: 600; }}
  .wiz-step.active {{ background: #1c2d42; border-color: #58a6ff; color: #fff; }}
  .wiz-step.done {{ background: #132d22; border-color: #2ea043; color: #3fb950; }}
  .preset-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }}
  .preset-card {{ background: #0d1117; border: 1px solid #30363d; border-radius: 8px; padding: 10px; cursor: pointer; display: flex; flex-direction: column; gap: 4px; }}
  .preset-card:hover {{ border-color: #58a6ff; }}
  .preset-card.sel {{ background: #162436; border-color: #388bfd; box-shadow: 0 0 0 1px #388bfd; }}
  .preset-card b {{ font-size: 12px; color: #e6edf3; }}
  .preset-card span {{ font-size: 11px; color: #8b949e; line-height: 1.35; }}
  .studio-prog-wrap {{ display: none; position: fixed; top: 0; left: 0; right: 0; z-index: 10050; background: rgba(13,17,23,0.96); border-bottom: 1px solid #30363d; padding: 5px 12px; box-shadow: 0 4px 16px rgba(0,0,0,0.5); }}
  .studio-prog-wrap.active {{ display: block; }}
  .prog-track {{ position: relative; width: 100%; height: 22px; background: #0d1117; border: 1px solid #30363d; border-radius: 5px; overflow: hidden; }}
  .prog-fill {{ position: absolute; left: 0; top: 0; bottom: 0; width: 0%; background: linear-gradient(90deg, #1f6feb, #2ea043); transition: width 0.22s ease; opacity: 0.88; }}
  .prog-line {{ position: relative; z-index: 1; font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 11px; color: #f0f6fc; line-height: 20px; padding: 0 8px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; text-shadow: 0 1px 2px rgba(0,0,0,0.9); }}
  .modal-prog-wrap {{ display: none; }}
  .modal-prog-wrap.active {{ display: block; }}
</style>
</head>
<body>
<div id="studioProgressWrap" class="studio-prog-wrap">
  <div class="prog-track">
    <div id="studioProgressBar" class="prog-fill"></div>
    <div id="studioProgressText" class="prog-line">Working...</div>
  </div>
</div>
<div class="panel">
  <div id="groupBanner" class="group-banner g{init_group}">
    <div class="gb-top">
      <span id="trackTitle" style="font-weight:700;font-size:13px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">Loading...</span>
      <div style="display:flex;gap:4px;align-items:center;flex-shrink:0;">
        <span id="srcPill" class="src-pill">loose</span>
        <button class="btn" id="btnChangeTrack">Change Track</button>
        <button class="btn btn-warn" id="btnStopServer" title="Stop local Python studio server">Stop Server</button>
      </div>
    </div>
    <div class="gb-top">
      <span id="activeGroupBadge" class="gb-badge">ACTIVE: GROUP {init_group}</span>
      <span id="trackLenSpan" class="stats">0.0 km</span>
    </div>
    <div class="group-tabs">
      {gbtn_html}
    </div>
    <div id="poolCounterBar" class="pool-counter-bar" title="">
      <span id="poolTrackPill" class="pool-pill">Tracking: 0/512 (512 free)</span>
      <span id="poolStaticPill" class="pool-pill">Static: 0/512 (512 free)</span>
    </div>
  </div>
  <div class="hdr">
    <div id="summary" class="stats">Loading...</div>
    <div style="display:flex;gap:4px;">
      <button class="btn" id="btnSelectAll" title="Select every camera in the active group, including filtered-out cameras">Select All</button>
      <button class="btn" id="btnToggleRegen">Regenerate...</button>
    </div>
  </div>
  <input id="search" type="text" placeholder="Filter by name, km, hairpin, flightpath, helicam..." />
  <div class="filters">
    <button class="btn active" data-f="all">All</button>
    <button class="btn" data-f="hp">Hairpins</button>
    <button class="btn" data-f="static">Static</button>
    <button class="btn" data-f="fp">Flightpath</button>
    <button class="btn" data-f="heli">Helicam</button>
    <button class="btn" data-f="shared">Shared</button>
    <button class="btn" data-f="crowd">Crowd</button>
    <button class="btn" data-f="tight">Tight</button>
    <button class="btn" data-f="swap" id="btnFilterSwap">Swap Risk</button>
  </div>
  <div id="camList" class="list"></div>
</div>

<div id="canvasWrap">
  <canvas id="map"></canvas>
  <div class="overlay-bar">
    <label><input type="checkbox" id="chkG1" checked /> G1</label>
    <label><input type="checkbox" id="chkG2" checked /> G2</label>
    <label><input type="checkbox" id="chkG3" checked /> G3</label>
    <label><input type="checkbox" id="chkG4" checked /> G4</label>
    <label><input type="checkbox" id="chkCrowd" /> Crowd</label>
    <label><input type="checkbox" id="chkHP" checked /> Hairpins</label>
    <label><input type="checkbox" id="chkAct" checked /> Activation Spheres</label>
    <button class="btn" id="btnFit">Fit Full Lap</button>
    <button class="btn" id="btnFocus">Focus Selected</button>
    <button class="btn btn-warn" id="btnDrawPath">Draw Flightpath</button>
    <button class="btn" id="btnNewFpCam">+ New Flightpath Cam</button>
    <button class="btn" id="btnAddCamera">+ New Camera</button>
    <button class="btn" id="btnEditSectors" title="Click map to snap timing sector boundaries (S/F, S2, S3)">Edit Sectors</button>
  </div>
  <div id="sectorEditBar" class="sector-edit-bar">
    <span style="font-weight:600;color:#e6edf3;">Timing Sectors:</span>
    <button class="btn sec-boundary-btn" data-sec-idx="0">S/F</button>
    <button class="btn sec-boundary-btn active" data-sec-idx="1">S2</button>
    <button class="btn sec-boundary-btn" data-sec-idx="2">S3</button>
    <span id="sectorEditHint" class="sector-edit-hint">Click track map to snap S2 boundary</span>
    <button class="btn" id="btnResetSectors" title="Restore detected .AIW timing sectors">Reset to AIW</button>
    <button class="btn btn-primary" id="btnWriteAiwSectors" style="padding:3px 9px;font-size:11px;" title="Write timing sectors directly to .AIW (with .bak backup)">Write to .AIW</button>
    <button class="btn" id="btnDoneSectors">Done</button>
  </div>
  <div class="map-bottom-stack">
    <div id="mapLegend" class="legend">Wheel: Zoom · Drag: Pan · Drag Selected Cam/Act Pt · Click/Ctrl+Click: Select (Multi) · Green=Crowd · Purple=StaticCam · Blue=Flightpath · Teal=Helicam · Cyan=Tracking · Pulsing Red=Swap Risk</div>
    <div id="circuitPlaybackBar" class="circuit-playback-bar">
      <div class="cp-controls">
        <button class="btn btn-primary" id="btnLapPlay" style="padding:3px 10px;font-size:11px;">Play Lap</button>
        <button class="btn" id="btnLapReset" title="Jump car to Start/Finish">S/F</button>
        <label style="display:flex;align-items:center;gap:4px;color:#8b949e;">Speed
          <select id="lapSpeed" style="background:#0d1117;color:#e6edf3;border:1px solid #30363d;border-radius:4px;padding:2px 5px;font-size:11px;">
            <option value="0.5">0.5x</option>
            <option value="1" selected>1x</option>
            <option value="2">2x</option>
            <option value="4">4x</option>
          </select>
        </label>
        <span id="lapHud" class="stats" style="color:#c9d1d9;margin-left:auto;">S1 · 0.00 / 0.00 km</span>
      </div>
      <div id="lapScrubBar" class="cp-track-wrap">
        <div id="lapScrubSectors" class="cp-sectors"></div>
        <div id="lapScrubFill" class="cp-fill"></div>
        <div id="lapScrubThumb" class="cp-thumb"></div>
        <input type="range" id="lapScrub" class="cp-range" min="0" max="1000" step="1" value="0" aria-label="Full circuit lap scrubber" />
      </div>
    </div>
  </div>
</div>

<div class="panel panel-right">
  <div class="hdr">
    <div>
      <h1 id="selTitle">Select a Camera</h1>
      <div id="selSub" class="stats">Click any list item or map marker</div>
    </div>
    <div style="display:flex;gap:4px;">
      <button class="btn" id="btnUndo" title="Undo (Ctrl+Z)" disabled>Undo</button>
      <button class="btn" id="btnRedo" title="Redo (Ctrl+Y)" disabled>Redo</button>
      <button class="btn" id="btnWide3d">Expand 3D</button>
      <button class="btn" id="btnFullscreen">Fullscreen (F)</button>
    </div>
  </div>
  <div id="peekContainer" class="peek-wrap">
    <canvas id="glPeek" width="640" height="360" tabindex="0"></canvas>
    <div class="fs-hud">
      <div class="fs-card">
        <b id="fsCamLabel">-</b>
        <span id="fsPosLabel" style="color:#8b949e;">0, 0, 0</span>
        <span id="fsSpeedLabel" style="color:#58a6ff;">NORMAL</span>
      </div>
      <div class="fs-card">
        <label style="display:flex;align-items:center;gap:4px;cursor:pointer;"><input type="checkbox" id="chkFreeLook" /> Free-Look</label>
        <button class="btn" id="btnUndo3d" title="Undo (Ctrl+Z)" disabled>Undo</button>
        <button class="btn" id="btnRedo3d" title="Redo (Ctrl+Y)" disabled>Redo</button>
        <button class="btn" id="btnReset3d">Reset</button>
        <button class="btn" id="btnSnapPath3d">Snap Path Pt</button>
        <button class="btn" id="btnExitFs">Exit (Esc)</button>
      </div>
    </div>
    <div class="fs-help">WASD Move · Q Up / E Down · LShift 4x Fast · LCtrl 0.2x Slow · Drag Look · Wheel FOV · F Fullscreen</div>
    <div id="peekPendingBar" class="peek-pending-bar">
      <span id="peekPendingInfo" class="peek-pending-info">3D preview modified</span>
      <div style="display:flex;gap:5px;flex-shrink:0;">
        <button class="btn btn-primary" id="btnApply3d" title="Apply 3D position, aim, and FOV to 2D map &amp; Undo history">Apply 3D Position</button>
        <button class="btn" id="btnDiscard3d" title="Discard unapplied 3D viewport changes">Discard</button>
      </div>
    </div>
    <div class="scrub-row">
      <button class="btn" id="btnPlay">Play</button>
      <input type="range" id="carScrub" min="0" max="100" value="35" />
      <label style="display:flex;align-items:center;gap:3px;cursor:pointer;"><input type="checkbox" id="chkFreeLookBar" /> Free-Look</label>
      <label style="display:flex;align-items:center;gap:3px;cursor:pointer;"><input type="checkbox" id="chkTrees" checked /> Trees</label>
      <label style="display:flex;align-items:center;gap:3px;cursor:pointer;"><input type="checkbox" id="chkProps" checked /> Objects</label>
      <label style="display:flex;align-items:center;gap:3px;cursor:pointer;" title="Show lightweight crowd/crew/marshal markers"><input type="checkbox" id="chkPeople" checked /> People</label>
      <label style="display:flex;align-items:center;gap:3px;cursor:pointer;" title="Overlay AIW centerline and track-edge lines in 3D"><input type="checkbox" id="chkAiw3d" /> AIW</label>
      <select id="meshQuality" title="3D Render Quality" style="width:auto;padding:2px 5px;font-size:11px;background:var(--bg);color:var(--text);border:1px solid var(--border);border-radius:4px;">
        <option value="low">Low</option>
        <option value="med">Med</option>
        <option value="high" selected>High</option>
      </select>
      <input type="range" id="treeOpacity" min="0" max="100" value="50" style="width:54px;flex:none;" title="Tree Opacity" />
      <span id="treeOpVal">50%</span>
      <span id="meshStatus">Road preview</span>
    </div>
  </div>
  <div class="form-body" id="inspectorBody" style="display:none;">
    <div class="kv" id="selMetrics"></div>
    <div class="group-share">
      <span style="color:#8b949e;font-weight:600;">Share Groups:</span>
      <label><input type="checkbox" class="grp-chk" data-g="1" /> G1</label>
      <label><input type="checkbox" class="grp-chk" data-g="2" /> G2</label>
      <label><input type="checkbox" class="grp-chk" data-g="3" /> G3</label>
      <label><input type="checkbox" class="grp-chk" data-g="4" /> G4</label>
      <span id="grpMaskLabel" class="stats" style="margin-left:auto;">Groups=2</span>
    </div>
    <div class="row3">
      <div class="field"><label>Nudge dX (m)</label><input type="number" step="0.5" id="ovDx" value="0" /></div>
      <div class="field"><label>Nudge dY (m)</label><input type="number" step="0.2" id="ovDy" value="0" /></div>
      <div class="field"><label>Nudge dZ (m)</label><input type="number" step="0.5" id="ovDz" value="0" /></div>
    </div>
    <div class="row3">
      <div class="field"><label>FOV (deg)</label><input type="number" step="1" id="ovFov" /></div>
      <div class="field"><label>Type</label>
        <select id="ovType"><option value="TrackingCam">TrackingCam</option><option value="StaticCam">StaticCam</option></select>
      </div>
      <div class="field"><label>Activation point</label>
        <div style="display:flex;gap:4px;align-items:center;">
          <select id="ovActPoint" style="flex:1;min-width:0;"></select>
          <button class="btn" id="btnDelActPoint" type="button" title="A camera must have at least 1 activation point" style="padding:4px 7px;flex-shrink:0;border-color:#f85149;color:#ff7b72;" disabled>&#10005;</button>
        </div>
      </div>
    </div>
    <div class="row2">
      <div class="field"><label>Act WP</label><input type="number" step="1" id="ovActWp" /></div>
      <div class="field"><label>Activation radius (m)</label><input type="number" step="0.5" min="0.1" id="ovActRadius" /></div>
    </div>
    <div id="ovSwapWarn" class="swap-warn" style="display:none;"></div>
    <div class="row2">
      <div class="field"><label>Motion Flags</label>
        <select id="ovFlags">
          <option value="0">0 — Fixed Tripod</option>
          <option value="4">4 — Shake</option>
          <option value="8">8 — Handheld</option>
          <option value="12">12 — Handheld + Shake</option>
        </select>
      </div>
      <div class="field" style="display:flex;flex-direction:column;justify-content:flex-end;gap:3px;padding-bottom:2px;">
        <label style="display:flex;align-items:center;gap:5px;cursor:pointer;margin:0;color:#e6edf3;font-size:11px;">
          <input type="checkbox" id="ovAutoZoom" style="width:auto;" /> Dynamic Auto-Zoom (+1)
        </label>
        <label style="display:flex;align-items:center;gap:5px;cursor:pointer;margin:0;color:#e6edf3;font-size:11px;">
          <input type="checkbox" id="ovChasePath" style="width:auto;" /> Chase Path (+2)
        </label>
      </div>
    </div>
    <div class="row2">
      <div class="field"><label>Min FOV (deg)</label><input type="number" step="0.5" min="1" max="90" id="ovMinFov" value="5" /></div>
      <div class="field"><label>Max Zoom Factor</label><input type="number" step="0.01" min="0" max="1" id="ovMaxZoom" value="0.10" /></div>
    </div>
    <div class="row2">
      <div class="field"><label>Distance Culling (m)</label><input type="number" step="100" min="100" max="1000000" id="ovClipFar" /></div>
      <div></div>
    </div>

    <div class="fp-box">
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <b style="font-size:11px;">Flightpath (MovementPath)</b>
        <div style="display:flex;gap:4px;">
          <button class="btn" id="btnToggleDraw2">Draw on Map</button>
          <button class="btn" id="btnClearPath" style="color:#f85149;">Clear</button>
        </div>
      </div>
      <div class="row2" style="margin-top:5px;">
        <div class="field" style="margin:0;"><label id="ovMovRateLabel">MovementRate (× car)</label><input type="number" step="0.02" min="0" max="200" id="ovMovRate" value="0" /></div>
        <div class="field" style="margin:0;"><label>Click Height Offset (m)</label><input type="number" step="0.5" id="fpHeightOff" value="2.0" /></div>
      </div>
      <div id="anchorList"></div>
    </div>

    <div style="display:flex; gap:6px; margin-top:6px;">
      <button class="btn" id="btnDelCam" style="color:#f85149; flex:1;">Toggle Delete</button>
    </div>
  </div>
  <div class="form-body" id="bulkInspectorBody" style="display:none;">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;gap:6px;">
      <b id="bulkCountLabel" style="font-size:12px;">0 cameras selected</b>
      <div style="display:flex;gap:4px;">
        <button class="btn" id="btnSelVisible">Select Visible</button>
        <button class="btn" id="btnClearSel">Clear</button>
      </div>
    </div>
    <div class="group-share">
      <span style="color:#8b949e;font-weight:600;">Share Groups:</span>
      <label><input type="checkbox" class="bulk-grp-chk" data-g="1" /> G1</label>
      <label><input type="checkbox" class="bulk-grp-chk" data-g="2" /> G2</label>
      <label><input type="checkbox" class="bulk-grp-chk" data-g="3" /> G3</label>
      <label><input type="checkbox" class="bulk-grp-chk" data-g="4" /> G4</label>
    </div>
    <div style="display:flex;gap:6px;margin-bottom:8px;flex-wrap:wrap;">
      <button class="btn btn-primary" id="btnRegenSelected" style="flex:1;">Regenerate Selected (0)</button>
      <button class="btn" id="btnBulkResolveSwap" style="display:none;border-color:#f85149;color:#ff7b72;">Auto-Resolve Swap Risks</button>
      <button class="btn" id="btnBulkDel" style="color:#f85149;">Delete Selected</button>
      <button class="btn" id="btnBulkRestore">Restore</button>
    </div>
    <div class="fp-box">
      <b style="font-size:11px;display:block;margin-bottom:6px;">Batch Edit Selected Properties</b>
      <div class="row2">
        <div class="field"><label>Type</label>
          <select id="bkType"><option value="">(Keep)</option><option value="TrackingCam">TrackingCam</option><option value="StaticCam">StaticCam</option></select>
        </div>
        <div class="field"><label>FOV (deg)</label><input type="number" step="1" id="bkFov" placeholder="(Keep)" /></div>
      </div>
      <div class="row3">
        <div class="field"><label>Auto Zoom</label>
          <select id="bkZoom"><option value="">(Keep)</option><option value="1">Enable (+1)</option><option value="0">Disable</option></select>
        </div>
        <div class="field"><label>Min FOV (deg)</label><input type="number" step="0.5" id="bkMinFov" placeholder="(Keep)" /></div>
        <div class="field"><label>Max Zoom</label><input type="number" step="0.01" id="bkMaxZoom" placeholder="(Keep)" /></div>
      </div>
      <div class="row3">
        <div class="field"><label>Motion Flags</label>
          <select id="bkFlags"><option value="">(Keep)</option><option value="0">0 — Fixed</option><option value="4">4 — Shake</option><option value="8">8 — Handheld</option><option value="12">12 — Handheld+Shake</option></select>
        </div>
        <div class="field"><label>Chase Path</label>
          <select id="bkChase"><option value="">(Keep)</option><option value="2">Enable (+2)</option><option value="0">Disable</option></select>
        </div>
        <div class="field"><label>Add Height dY (m)</label><input type="number" step="0.5" id="bkDy" value="0" /></div>
      </div>
      <div class="row2">
        <div class="field"><label>Distance Culling (m)</label><input type="number" step="100" min="100" max="1000000" id="bkClipFar" placeholder="(Keep)" /></div>
        <div></div>
      </div>
      <div style="display:flex;gap:6px;margin-top:4px;">
        <button class="btn btn-primary" id="btnApplyBulk" style="flex:1;">Apply Batch Edits</button>
        <button class="btn" id="btnBulkClearFp" style="color:#f85149;">Clear Flightpaths</button>
      </div>
    </div>
  </div>
  <div id="inspectorFooter" class="footer-actions" style="display:none;">
    <div style="display:flex; gap:6px; align-items:center; flex-wrap:wrap;">
      <button class="btn btn-save" id="btnSaveDraft" style="flex:1;" title="Save studio edits draft without writing .CAM/.MAS (Ctrl+S)">Save Studio Edits</button>
      <button class="btn btn-primary" id="btnApplyCam" style="flex:1;">Apply &amp; Save .CAM</button>
    </div>
    <div style="display:flex; gap:6px; align-items:center; flex-wrap:wrap; margin-top:5px;">
      <button class="btn" id="btnDiscardDraft" style="display:none;color:#f85149;" title="Discard unsaved edits and saved draft for the currently selected group">Discard Group</button>
      <button class="btn" id="btnDiscardAll" style="display:none;color:#f85149;" title="Discard all unsaved edits and saved drafts across every group (1-4)">Discard All</button>
      <button class="btn" id="btnDownloadOv" style="flex:1;">Export overrides.json</button>
    </div>
    <div id="ovCount" class="stats" style="margin-top:5px;">0 overrides queued</div>
  </div>
</div>

<div id="trackModal" class="modal-bg">
  <div class="modal">
    <div class="modal-hdr">
      <div>
        <b style="font-size:14px;">Select rFactor 2 Track Folder</b>
        <div class="stats">Scan ModDev &amp; Installed .MAS folders, or choose a custom track folder to open</div>
      </div>
      <button class="btn" id="btnCloseTrackModal">Close</button>
    </div>
    <div class="modal-body">
      <div>
        <label style="display:block;font-size:11px;color:#8b949e;margin-bottom:4px;">rFactor 2 Install Root or Track Folder Path</label>
        <div class="modal-row">
          <input id="tpPath" type="text" placeholder="Select a track below, browse a folder, or enter rFactor 2 root..." />
          <button class="btn" id="btnBrowseFolder">Browse Folder...</button>
          <button class="btn" id="btnScanRf2">Scan rF2 Tracks</button>
          <button class="btn btn-primary" id="btnOpenTrack">Open Selected</button>
        </div>
      </div>
      <div id="tpSetupBanner" style="display:none;background:#161b22;border:1px solid #1f6feb;border-radius:6px;padding:10px;">
        <div style="font-size:12px;font-weight:600;color:#e6edf3;margin-bottom:4px;">Locate your rFactor 2 Installation</div>
        <div id="tpSetupDesc" class="stats" style="margin-bottom:8px;">Choose your rFactor 2 root folder (the folder containing ModDev/Locations or Installed/Locations). Saved for future launches.</div>
        <div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;">
          <input id="tpSetupInput" type="text" placeholder="e.g. D:/SteamLibrary/steamapps/common/rFactor 2" style="flex:1;min-width:220px;padding:5px 8px;background:#0d1117;border:1px solid #30363d;border-radius:5px;color:#e6edf3;font-size:11px;" />
          <button class="btn" id="btnSetupBrowseRf2">Browse rF2 Folder...</button>
          <button class="btn btn-primary" id="btnSetupSaveRf2">Save &amp; Scan</button>
          <button class="btn" id="btnAutoDetectRf2">Auto-detect rF2</button>
        </div>
      </div>
      <div id="tpRootBar" style="display:none;justify-content:space-between;align-items:center;gap:8px;background:#0d1117;border:1px solid #30363d;border-radius:6px;padding:6px 9px;">
        <div style="font-size:11px;color:#8b949e;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">rF2 Folder: <b id="tpRootLabel" style="color:#e6edf3;"></b></div>
        <button class="btn" id="btnChangeRf2Root" style="flex-shrink:0;">Change rF2 Folder</button>
      </div>
      <div id="tpLayoutsWrap" style="display:none;background:#0d1117;border:1px solid #30363d;border-radius:6px;padding:9px;">
        <div style="font-size:11px;font-weight:600;margin-bottom:6px;">Select Track Layout (click to choose, double-click or click Open Selected)</div>
        <div id="tpLayoutsList" style="display:flex;flex-wrap:wrap;gap:6px;"></div>
      </div>
      <div id="tpCachedWrap" style="display:none;">
        <div style="font-size:11px;color:#8b949e;margin-bottom:4px;">Cached Tracks (ready immediately — click to select, double-click to open)</div>
        <div id="tpCachedList" class="track-list" style="max-height:130px;"></div>
      </div>
      <div id="tpRecentWrap" style="display:none;">
        <div style="font-size:11px;color:#8b949e;margin-bottom:4px;">Recent Tracks</div>
        <div id="tpRecentList" style="display:flex;flex-wrap:wrap;gap:5px;"></div>
      </div>
      <div>
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;gap:8px;">
          <span style="font-size:11px;color:#8b949e;">Detected rF2 Tracks (ModDev + Installed) — click to select, double-click to open</span>
          <input id="tpFilter" type="text" placeholder="Filter tracks..." style="padding:3px 7px;background:#0d1117;border:1px solid #30363d;border-radius:4px;color:#e6edf3;font-size:11px;width:190px;" />
        </div>
        <div id="tpTrackList" class="track-list"><div class="stats" style="padding:8px;">Set your rFactor 2 folder above or pick a cached track to begin.</div></div>
      </div>
      <div id="tpProgWrap" class="modal-prog-wrap">
        <div class="prog-track">
          <div id="tpProgFill" class="prog-fill"></div>
          <div id="tpProgLine" class="prog-line">Loading track...</div>
        </div>
      </div>
      <div id="tpStatus" class="stats" style="min-height:16px;color:#58a6ff;"></div>
    </div>
  </div>
</div>

<div id="regenModal" class="modal-bg">
  <div class="modal">
    <div class="modal-hdr">
      <div>
        <b style="font-size:14px;">Camera Generation Wizard</b>
        <div id="wizScopeLabel" class="stats">Full Lap · Active Group</div>
      </div>
      <button class="btn" id="btnCloseRegenModal">Close</button>
    </div>
    <div class="modal-body">
      <div class="wiz-steps">
        <div class="wiz-step active" data-step="1">1. Style &amp; Scope</div>
        <div class="wiz-step" data-step="2">2. Tune Parameters</div>
        <div class="wiz-step" data-step="3">3. Review &amp; Generate</div>
      </div>
      <div id="wizStep1">
        <div id="wizGroupWrap" style="margin-bottom:10px;">
          <div style="font-size:11px;color:#8b949e;margin-bottom:4px;">Target Camera Group</div>
          <div id="wizGroupRow" class="group-tabs">
            {wiz_gbtn_html}
          </div>
        </div>
        <div style="font-size:11px;color:#8b949e;margin-bottom:6px;">Choose Camera Preset</div>
        <div class="preset-grid">
          <div class="preset-card sel" data-preset="tv">
            <b>TV Cameras</b>
            <span>Elevated cranes (4.5–9 m), prolonged straight shots with dynamic Auto-Zoom, plus tracking/static mix.</span>
          </div>
          <div class="preset-card" data-preset="spectator">
            <b>Spectator Eye-Level</b>
            <span>Ground crowd &amp; embankment viewpoints framed at trackside human eye height with dolly/crane motion.</span>
          </div>
          <div class="preset-card" data-preset="helicam">
            <b>Helicam</b>
            <span>Aerial helicopter sweeps (25–45 m altitude) spanning prolonged sections via smooth MovementPath splines.</span>
          </div>
          <div class="preset-card" data-preset="tv_helicam">
            <b>TV + Helicam</b>
            <span>Elevated TV broadcast cranes on corners paired with sweeping Helicam passes on long open sections.</span>
          </div>
        </div>
        <div style="display:flex;justify-content:space-between;gap:8px;margin-top:12px;">
          <button class="btn" id="btnWizCancel1">Cancel</button>
          <div style="display:flex;gap:6px;">
            <button class="btn" id="btnWizQuick">Quick Generate (Defaults)</button>
            <button class="btn btn-primary" id="btnWizNext1">Next: Tune Parameters &rarr;</button>
          </div>
        </div>
      </div>
      <div id="wizStep2" style="display:none;">
        <div class="regen-grid">
          <div><label>Target Cameras</label><input type="number" id="wzCount" min="2" step="1" /></div>
          <div><label>Avg Spacing (m)</label><input type="number" id="wzSpacing" min="30" step="10" /></div>
          <div id="wzEyeWrap"><label>Crane / Eye Height (m)</label><input type="number" id="wzEye" step="0.2" value="6.5" /></div>
          <div id="wzStaticWrap"><label>Static Ratio (0..0.8)</label><input type="number" id="wzStatic" step="0.02" min="0" max="0.8" value="0.18" /></div>
          <div id="wzZoomWrap"><label>Auto-Zoom Ratio (0..1)</label><input type="number" id="wzZoom" step="0.05" min="0" max="1" value="0.50" /></div>
          <div id="wzFpRatioWrap"><label>Flightpath Ratio (0..0.8)</label><input type="number" id="wzFpRatio" step="0.02" min="0" max="0.8" value="0.10" /></div>
          <div id="wzFpStyleWrap"><label>Flightpath Style</label>
            <select id="wzFpStyle">
              <option value="crane">crane (rising)</option>
              <option value="dolly">dolly (eye-level)</option>
              <option value="mixed">mixed</option>
              <option value="off">off</option>
            </select>
          </div>
          <div id="wzHeliShareWrap"><label>Helicam Share (0..0.7)</label><input type="number" id="wzHeliRatio" step="0.05" min="0" max="0.7" value="0.30" /></div>
          <div id="wzHeliAltWrap"><label>Helicam Altitude (m)</label><input type="number" id="wzHeliAlt" step="2" min="15" max="120" value="35" /></div>
          <div id="wzHeliOffWrap"><label>Helicam Lateral Offset (m)</label><input type="number" id="wzHeliOff" step="2" min="8" max="80" value="24" /></div>
          <div id="wzHeliZoomWrap" style="display:flex;align-items:flex-end;padding-bottom:4px;">
            <label style="display:flex;align-items:center;gap:5px;cursor:pointer;margin:0;color:#e6edf3;font-size:11px;">
              <input type="checkbox" id="wzHeliZoom" style="width:auto;" checked /> Helicam Light Auto-Zoom
            </label>
          </div>
          <div id="wzPathModeWrap"><label>Path Move Mode</label>
            <select id="wzPathMode">
              <option value="chase">chase (car-paced Flags1 +2)</option>
              <option value="fixed_mps">fixed_mps (absolute m/s)</option>
            </select>
          </div>
          <div><label>Distance Culling (m)</label><input type="number" id="wzClipFar" min="100" max="1000000" step="100" value="10000" /></div>
        </div>
        <div style="display:flex;justify-content:space-between;gap:8px;margin-top:12px;">
          <button class="btn" id="btnWizBack2">&larr; Back</button>
          <button class="btn btn-primary" id="btnWizNext2">Next: Review &rarr;</button>
        </div>
      </div>
      <div id="wizStep3" style="display:none;">
        <div id="wzSummary" class="kv" style="grid-template-columns:1fr 1fr;gap:8px;"></div>
        <div id="wzProgWrap" class="modal-prog-wrap" style="margin-top:8px;">
          <div class="prog-track">
            <div id="wzProgFill" class="prog-fill"></div>
            <div id="wzProgLine" class="prog-line">Evaluating LOS...</div>
          </div>
        </div>
        <div id="wzStatus" class="stats" style="min-height:16px;color:#58a6ff;margin:6px 0;"></div>
        <div style="display:flex;justify-content:space-between;gap:8px;margin-top:8px;">
          <button class="btn" id="btnWizBack3">&larr; Back</button>
          <button class="btn btn-primary" id="btnWizRun">Generate Cameras</button>
        </div>
      </div>
    </div>
  </div>
</div>

<script>
function buildDraftMetaFromPayload(payload, activeGroup) {{
  const out = {{}};
  const byGrp = payload?.draft_meta_by_group;
  if (byGrp && typeof byGrp === "object") {{
    for (const g of [1, 2, 3, 4]) {{
      const k = String(g);
      if (byGrp[k]) {{
        out[k] = {{
          has_draft: Boolean(byGrp[k].has_draft),
          saved_at: byGrp[k].saved_at || "",
        }};
      }}
    }}
  }}
  const actKey = String(activeGroup);
  if (!out[actKey]) {{
    out[actKey] = {{
      has_draft: Boolean(payload?.has_draft),
      saved_at: payload?.draft_saved_at || "",
    }};
  }}
  return out;
}}

function initGroupsFromPayload(payload) {{
  const gc = {{}};
  const go = {{}};
  const rawGroups = payload?.groups;
  if (rawGroups && typeof rawGroups === "object") {{
    for (const g of [1, 2, 3, 4]) {{
      const k = String(g);
      const entry = rawGroups[k];
      if (entry && Array.isArray(entry.cams)) {{
        gc[k] = entry.cams;
        go[k] = {{ ...(entry.overrides || {{}}) }};
      }}
    }}
  }}
  const actKey = String(payload?.active_group || 1);
  if (!Object.prototype.hasOwnProperty.call(gc, actKey)) {{
    gc[actKey] = Array.isArray(payload?.cams) ? payload.cams : [];
    go[actKey] = {{ ...(payload?.overrides || {{}}) }};
  }}
  return {{ gc, go }};
}}

let DATA = {data_json};
let ACTIVE_GROUP = DATA.active_group || 1;
let {{ gc: groupCams, go: groupOverrides }} = initGroupsFromPayload(DATA);
let cams = groupCams[String(ACTIVE_GROUP)] || [];
let N_WP = DATA.n_wp;
let STEP = DATA.step;
let GROUP_COUNTS = DATA.group_counts || {{ "1": groupCams["1"]?.length || 0, "2": groupCams["2"]?.length || 0, "3": groupCams["3"]?.length || 0, "4": groupCams["4"]?.length || 0 }};
let overrides = groupOverrides[String(ACTIVE_GROUP)] || {{}};
let studioHistory = {{ stack: [], index: -1, savedIndex: -1 }};
let draftMeta = buildDraftMetaFromPayload(DATA, ACTIVE_GROUP);
const MAX_HISTORY_STEPS = 80;
const RF2_MAX_TRACKING_CAMS = {int(cam_gen.RF2_MAX_TRACKING_CAMS)};
const RF2_MAX_STATIC_CAMS = {int(cam_gen.RF2_MAX_STATIC_CAMS)};
const RF2_POOL_WARN_FREE = 32;
let filterMode = "all";
let searchQ = "";
let selectedIdx = 0;
let selectedIdxs = new Set([0]);
let lastPivotIdx = 0;
let lastBulkSelKey = "";
let selectedAnchorIdx = -1;
let selectedActivationPointIdx = 0;
let drawMode = false;
let addCameraMode = false;
let lastMeshEye = null;
let meshFetchTimer = null;
let manualWheelFov = false;
let regenHighlight = new Set();

function getCameraWorldPos(c) {{
  if (!c || !c.pos) return [0, 0, 0];
  const ov = overrides[c.name];
  const dx = ov ? (Number(ov.dx) || 0) : 0;
  const dy = ov ? (Number(ov.dy) || 0) : 0;
  const dz = ov ? (Number(ov.dz) || 0) : 0;
  return [c.pos[0] + dx, c.pos[1] + dy, c.pos[2] + dz];
}}

function scheduleGmtMeshRefresh(eyeW, tag = "move") {{
  if (!eyeW) return;
  if (lastMeshEye && Math.hypot(eyeW[0] - lastMeshEye[0], eyeW[1] - lastMeshEye[1], eyeW[2] - lastMeshEye[2]) <= 60.0) {{
    return;
  }}
  clearTimeout(meshFetchTimer);
  meshFetchTimer = setTimeout(() => loadLocalGmtMeshAt([...eyeW], tag), 250);
}}

function updateSelectedMetrics(c) {{
  const el = document.getElementById("selMetrics");
  if (!el || !c) return;
  const ov = overrides[c.name] || {{}};
  const dyOff = Number(ov.dy) || 0;
  const effPos = getCameraWorldPos(c);
  const dyG = (typeof c._live_ground_y === "number")
    ? Number((effPos[1] - c._live_ground_y).toFixed(2))
    : Number(((c.dy_g ?? 0) + dyOff).toFixed(2));
  const dyR = Number(((c.dy_r ?? 0) + dyOff).toFixed(2));
  const pts = getActivationPoints(c);
  const ap = pts[selectedActivationPointIdx] || pts[0] || {{ rad: c.rad, span_m: c.vis_m }};
  const actPos = ap.act || c.act || effPos;
  const hDist = Number(Math.hypot(effPos[0] - actPos[0], effPos[2] - actPos[2]).toFixed(2));
  const visM = Number((ap.span_m ?? c.vis_m ?? 0).toFixed(1));
  const radM = Number((ap.rad ?? c.rad ?? 14).toFixed(2));
  el.innerHTML = `
    <div><span>Eye/Ground</span><b>${{dyG >= 0 ? '+' : ''}}${{dyG}}m</b></div>
    <div><span>Eye/Road</span><b>${{dyR >= 0 ? '+' : ''}}${{dyR}}m</b></div>
    <div><span>Horiz Dist</span><b>${{hDist}}m</b></div>
    <div><span>LOS Span</span><b>${{visM}}m</b></div>
    <div><span>Act Radius</span><b>${{radM}}m</b></div>
    <div><span>Foliage Hints</span><b>${{c.fol_hits ?? 0}}</b></div>
  `;
}}

function stripTransientRiskFromCams(camList) {{
  return (camList || []).map(c => {{
    const cp = JSON.parse(JSON.stringify(c));
    delete cp.has_swap_risk;
    delete cp._live_ground_y;
    if (Array.isArray(cp.activation_points)) {{
      for (const pt of cp.activation_points) delete pt.swap_risk;
    }}
    return cp;
  }});
}}

function cloneOverridesMap(ovMap) {{
  return JSON.parse(JSON.stringify(ovMap || {{}}));
}}

function groupStateSignature(camList, ovMap) {{
  return JSON.stringify({{
    cams: stripTransientRiskFromCams(camList || []),
    overrides: ovMap || {{}},
  }});
}}

function buildHistorySnapshot(label = "Edit", coalesceKey = null) {{
  const groups = {{}};
  for (const g of [1, 2, 3, 4]) {{
    const k = String(g);
    if (!Object.prototype.hasOwnProperty.call(groupCams, k)) continue;
    groups[k] = {{
      cams: stripTransientRiskFromCams(groupCams[k] || []),
      overrides: cloneOverridesMap(groupOverrides[k] || {{}}),
    }};
  }}
  return {{
    label,
    coalesceKey,
    ts: Date.now(),
    activeGroup: ACTIVE_GROUP,
    groups,
    sectors: DATA.sectors ? JSON.parse(JSON.stringify(DATA.sectors)) : null,
    selectedIdx,
    selectedIdxs: Array.from(selectedIdxs),
    selectedActivationPointIdx,
    selectedAnchorIdx,
  }};
}}

function resetGroupHistory(_group = ACTIVE_GROUP, markSaved = true) {{
  const snap = buildHistorySnapshot("Initial", null);
  studioHistory = {{
    stack: [snap],
    index: 0,
    savedIndex: markSaved ? 0 : -1,
  }};
  updateHistoryUI();
}}

function commitHistory(label = "Edit", opts = {{}}) {{
  if (studioHistory.index < 0 || studioHistory.stack.length === 0) {{
    resetGroupHistory(ACTIVE_GROUP, false);
  }}
  const now = Date.now();
  const coalesceKey = opts.coalesceKey || null;
  const coalesceMs = opts.coalesceMs ?? 700;
  const snap = buildHistorySnapshot(label, coalesceKey);
  const cur = studioHistory.stack[studioHistory.index];
  if (
    coalesceKey &&
    cur &&
    cur.coalesceKey === coalesceKey &&
    (now - cur.ts) <= coalesceMs &&
    studioHistory.index !== studioHistory.savedIndex
  ) {{
    studioHistory.stack[studioHistory.index] = snap;
  }} else {{
    if (studioHistory.index < studioHistory.stack.length - 1) {{
      studioHistory.stack.splice(studioHistory.index + 1);
      if (studioHistory.savedIndex > studioHistory.index) studioHistory.savedIndex = -1;
    }}
    studioHistory.stack.push(snap);
    if (studioHistory.stack.length > MAX_HISTORY_STEPS) {{
      studioHistory.stack.shift();
      if (studioHistory.savedIndex >= 0) studioHistory.savedIndex = Math.max(-1, studioHistory.savedIndex - 1);
    }}
    studioHistory.index = studioHistory.stack.length - 1;
  }}
  updateHistoryUI();
}}

function hasGroupUnsavedEdits(group = ACTIVE_GROUP) {{
  const k = String(group);
  if (!Object.prototype.hasOwnProperty.call(groupCams, k)) return false;
  if (studioHistory.index < 0 || studioHistory.stack.length === 0) return false;
  if (studioHistory.savedIndex < 0) return true;
  const savedSnap = studioHistory.stack[studioHistory.savedIndex];
  if (!savedSnap) return true;
  const sg = savedSnap.groups?.[k] || {{ cams: [], overrides: {{}} }};
  return groupStateSignature(groupCams[k], groupOverrides[k]) !== groupStateSignature(sg.cams, sg.overrides);
}}

function hasSectorUnsavedEdits() {{
  if (studioHistory.index < 0 || studioHistory.stack.length === 0) return false;
  if (studioHistory.savedIndex < 0) return true;
  const savedSnap = studioHistory.stack[studioHistory.savedIndex];
  if (!savedSnap) return true;
  const curB = (DATA.sectors && Array.isArray(DATA.sectors.boundaries_wp)) ? DATA.sectors.boundaries_wp : [];
  const savedB = (savedSnap.sectors && Array.isArray(savedSnap.sectors.boundaries_wp)) ? savedSnap.sectors.boundaries_wp : [];
  return JSON.stringify(curB) !== JSON.stringify(savedB);
}}

function hasAnyUnsavedEdits() {{
  return [1, 2, 3, 4].some(g => hasGroupUnsavedEdits(g)) || hasSectorUnsavedEdits();
}}

function syncActiveHistorySnapshot() {{
  if (studioHistory.index >= 0 && studioHistory.stack.length) {{
    const cur = studioHistory.stack[studioHistory.index];
    studioHistory.stack[studioHistory.index] = buildHistorySnapshot(cur.label || "Edit", cur.coalesceKey);
  }}
}}

function getDirtyGroupsList() {{
  return [1, 2, 3, 4].filter(g => hasGroupUnsavedEdits(g));
}}

function getDraftGroupsList() {{
  return [1, 2, 3, 4].filter(g => Boolean(draftMeta[String(g)]?.has_draft));
}}

function getGroupPayloadState(group) {{
  const k = String(group);
  if (!Object.prototype.hasOwnProperty.call(groupCams, k)) return null;
  return {{
    cameras: stripTransientRiskFromCams(groupCams[k] || []),
    overrides: cloneOverridesMap(groupOverrides[k] || {{}}),
  }};
}}

function offlineDraftKey(group = ACTIVE_GROUP) {{
  return `rf2camtool_draft_${{DATA.slug || 'track'}}_g${{group}}`;
}}

function syncOfflineDraftMetaAllGroups() {{
  if (location.protocol !== "file:") return;
  for (const g of [1, 2, 3, 4]) {{
    try {{
      const raw = localStorage.getItem(offlineDraftKey(g));
      if (!raw) continue;
      const parsed = JSON.parse(raw);
      if (parsed && Array.isArray(parsed.cams)) {{
        draftMeta[String(g)] = {{ has_draft: true, saved_at: parsed.saved_at || "" }};
      }}
    }} catch (_e) {{}}
  }}
}}

function restoreOfflineDraftIfAvailable(group = ACTIVE_GROUP) {{
  if (location.protocol !== "file:") return false;
  try {{
    const raw = localStorage.getItem(offlineDraftKey(group));
    if (!raw) return false;
    const parsed = JSON.parse(raw);
    if (!parsed || !Array.isArray(parsed.cams)) return false;
    cams = parsed.cams;
    groupCams[String(group)] = cams;
    overrides = parsed.overrides || {{}};
    if (parsed.sectors && Array.isArray(parsed.sectors.boundaries_wp) && parsed.sectors.boundaries_wp.length === 3) {{
      DATA.sectors = parsed.sectors;
    }}
    draftMeta[String(group)] = {{ has_draft: true, saved_at: parsed.saved_at || "" }};
    return true;
  }} catch (_e) {{
    return false;
  }}
}}

function updateDraftUI() {{
  const meta = draftMeta[String(ACTIVE_GROUP)] || {{ has_draft: false, saved_at: "" }};
  const activeDirty = hasGroupUnsavedEdits(ACTIVE_GROUP) || Boolean(meta.has_draft) || Object.keys(overrides).length > 0;
  const anyDirtyOrDraft = hasAnyUnsavedEdits() || getDraftGroupsList().length > 0 || Object.keys(overrides).length > 0;
  const discardBtn = document.getElementById("btnDiscardDraft");
  if (discardBtn) discardBtn.style.display = (DATA.loaded && activeDirty) ? "inline-block" : "none";
  const discardAllBtn = document.getElementById("btnDiscardAll");
  if (discardAllBtn) discardAllBtn.style.display = (DATA.loaded && anyDirtyOrDraft) ? "inline-block" : "none";
  updateOvCountLabel();
}}

function updateHistoryUI() {{
  const canUndo = studioHistory.index > 0;
  const canRedo = studioHistory.index >= 0 && studioHistory.index < studioHistory.stack.length - 1;
  for (const id of ["btnUndo", "btnUndo3d"]) {{
    const el = document.getElementById(id);
    if (el) el.disabled = !canUndo;
  }}
  for (const id of ["btnRedo", "btnRedo3d"]) {{
    const el = document.getElementById(id);
    if (el) el.disabled = !canRedo;
  }}
  updateDraftUI();
}}

function restoreHistoryEntry(entry) {{
  if (!entry) return;
  discardPending3dEdit(false);
  const curActiveKey = String(ACTIVE_GROUP);
  const prevActiveSig = groupStateSignature(groupCams[curActiveKey], groupOverrides[curActiveKey]);
  for (const g of [1, 2, 3, 4]) {{
    const k = String(g);
    const ge = entry.groups?.[k];
    if (ge) {{
      groupCams[k] = stripTransientRiskFromCams(ge.cams || []);
      groupOverrides[k] = cloneOverridesMap(ge.overrides || {{}});
      updateActivationSegmentsForList(groupCams[k]);
    }}
  }}
  const nextActiveSig = groupStateSignature(groupCams[curActiveKey], groupOverrides[curActiveKey]);
  if (prevActiveSig === nextActiveSig && entry.activeGroup) {{
    ACTIVE_GROUP = entry.activeGroup;
  }}
  cams = groupCams[String(ACTIVE_GROUP)] || [];
  overrides = groupOverrides[String(ACTIVE_GROUP)] || {{}};
  if (entry.sectors) {{
    DATA.sectors = JSON.parse(JSON.stringify(entry.sectors));
    renderCircuitSectorBar();
    updateSectorEditBarUI();
  }}
  recomputeGroupCountsFromClient();
  const clampedIdx = cams.length ? Math.max(0, Math.min(cams.length - 1, entry.selectedIdx || 0)) : -1;
  const nextMulti = new Set((entry.selectedIdxs || []).filter(i => i >= 0 && i < cams.length));
  if (clampedIdx >= 0 && nextMulti.size === 0) nextMulti.add(clampedIdx);
  selectedIdxs = nextMulti;
  lastPivotIdx = clampedIdx >= 0 ? clampedIdx : 0;
  updateSwapRisk();
  refreshHeaderAndSummary();
  selectCam(clampedIdx, false, nextMulti.size > 1);
  if (cams[clampedIdx]) {{
    const pts = getActivationPoints(cams[clampedIdx]);
    selectedActivationPointIdx = Math.max(0, Math.min(pts.length - 1, entry.selectedActivationPointIdx || 0));
    selectedAnchorIdx = entry.selectedAnchorIdx ?? -1;
    updateActivationPointInspector(cams[clampedIdx]);
    renderAnchorTable(cams[clampedIdx]);
    scheduleGmtMeshRefresh(getCameraWorldPos(cams[clampedIdx]), `${{cams[clampedIdx].name}}_hist`);
  }}
  draw();
  renderPeek();
  updateHistoryUI();
}}

function undoStudio() {{
  if (hasPending3dEdit()) {{
    discardPending3dEdit(true);
    return;
  }}
  if (studioHistory.index <= 0) return;
  studioHistory.index--;
  restoreHistoryEntry(studioHistory.stack[studioHistory.index]);
}}

function redoStudio() {{
  if (hasPending3dEdit()) discardPending3dEdit(false);
  if (studioHistory.index < 0 || studioHistory.index >= studioHistory.stack.length - 1) return;
  studioHistory.index++;
  restoreHistoryEntry(studioHistory.stack[studioHistory.index]);
}}

async function saveStudioEdits() {{
  if (!DATA.loaded) return;
  const statusEl = document.getElementById("ovCount");
  syncActiveHistorySnapshot();
  const dirtyGroups = getDirtyGroupsList();
  const targetGroups = dirtyGroups.length ? dirtyGroups : [ACTIVE_GROUP];

  if (location.protocol === "file:") {{
    try {{
      const savedAt = new Date().toISOString().replace("T", " ").slice(0, 19) + " UTC";
      for (const g of targetGroups) {{
        const st = getGroupPayloadState(g);
        if (!st) continue;
        localStorage.setItem(offlineDraftKey(g), JSON.stringify({{
          saved_at: savedAt,
          cams: st.cameras,
          overrides: st.overrides,
          sectors: DATA.sectors || null,
        }}));
        draftMeta[String(g)] = {{ has_draft: true, saved_at: savedAt }};
      }}
      if (studioHistory.index >= 0) studioHistory.savedIndex = studioHistory.index;
      updateHistoryUI();
      const grpLabel = targetGroups.map(g => `G${{g}}`).join(", ");
      statusEl.innerHTML = `<span style="color:#58a6ff;">Draft saved locally (${{grpLabel}}) · ${{savedAt}}</span>`;
    }} catch (err) {{
      statusEl.innerHTML = `<span style="color:#f85149;">Draft save failed: ${{err}}</span>`;
    }}
    return;
  }}

  const groupsPayload = {{}};
  for (const g of targetGroups) {{
    const st = getGroupPayloadState(g);
    if (st) groupsPayload[String(g)] = st;
  }}
  statusEl.textContent = "Saving studio draft(s)...";
  try {{
    const r = await fetch("/api/save-draft", {{
      method: "POST",
      headers: {{ "Content-Type": "application/json" }},
      body: JSON.stringify({{ group: ACTIVE_GROUP, active_group: ACTIVE_GROUP, groups: groupsPayload, sectors: DATA.sectors || null }}),
    }});
    const res = await r.json();
    if (!r.ok || !res.ok) {{
      statusEl.innerHTML = `<span style="color:#f85149;">Draft save error: ${{res.error || r.status}}</span>`;
      return;
    }}
    if (res.sectors) DATA.sectors = res.sectors;
    if (res.aiw_sectors) DATA.aiw_sectors = res.aiw_sectors;
    renderCircuitSectorBar();
    updateSectorEditBarUI();
    const savedGroups = res.saved_groups || targetGroups;
    if (res.groups) {{
      const {{ gc, go }} = initGroupsFromPayload({{ ...res, active_group: ACTIVE_GROUP }});
      groupCams = gc;
      groupOverrides = go;
      cams = groupCams[String(ACTIVE_GROUP)] || cams;
      overrides = groupOverrides[String(ACTIVE_GROUP)] || overrides;
    }}
    if (studioHistory.index >= 0) studioHistory.savedIndex = studioHistory.index;
    draftMeta = buildDraftMetaFromPayload(res, ACTIVE_GROUP);
    if (res.group_counts) GROUP_COUNTS = res.group_counts;
    refreshHeaderAndSummary();
    updateHistoryUI();
    const grpLabel = savedGroups.map(g => `G${{g}}`).join(", ");
    statusEl.innerHTML = `<span style="color:#58a6ff;">Studio draft saved (${{grpLabel}}, without .CAM/.MAS): ${{res.draft_path}}</span>`;
  }} catch (err) {{
    statusEl.innerHTML = `<span style="color:#f85149;">Draft save error: ${{err}}</span>`;
  }}
}}

async function discardStudioDraft() {{
  if (!DATA.loaded) return;
  discardPending3dEdit(false);
  const statusEl = document.getElementById("ovCount");
  try {{ localStorage.removeItem(offlineDraftKey(ACTIVE_GROUP)); }} catch (_e) {{}}
  if (location.protocol === "file:") {{
    const hadDraft = Boolean(draftMeta[String(ACTIVE_GROUP)]?.has_draft);
    draftMeta[String(ACTIVE_GROUP)] = {{ has_draft: false, saved_at: "" }};
    if (studioHistory.stack.length > 0 && studioHistory.index !== 0) {{
      studioHistory.index = 0;
      restoreHistoryEntry(studioHistory.stack[0]);
      resetGroupHistory(ACTIVE_GROUP, true);
    }} else {{
      updateHistoryUI();
    }}
    statusEl.textContent = hadDraft
      ? "Cleared offline draft (reload file if edits were saved before opening)."
      : `Reverted unsaved Group ${{ACTIVE_GROUP}} edits.`;
    return;
  }}
  statusEl.textContent = `Discarding Group ${{ACTIVE_GROUP}} changes...`;
  try {{
    const r = await fetch("/api/discard-draft", {{
      method: "POST",
      headers: {{ "Content-Type": "application/json" }},
      body: JSON.stringify({{ group: ACTIVE_GROUP }}),
    }});
    const res = await r.json();
    if (!r.ok || !res.ok) {{
      statusEl.innerHTML = `<span style="color:#f85149;">Discard error: ${{res.error || r.status}}</span>`;
      return;
    }}
    if (res.groups) {{
      const {{ gc, go }} = initGroupsFromPayload({{ ...res, active_group: ACTIVE_GROUP }});
      groupCams = gc;
      groupOverrides = go;
    }}
    cams = res.cams || groupCams[String(ACTIVE_GROUP)] || [];
    groupCams[String(ACTIVE_GROUP)] = cams;
    if (res.sectors) DATA.sectors = res.sectors;
    if (res.aiw_sectors) DATA.aiw_sectors = res.aiw_sectors;
    renderCircuitSectorBar();
    updateSectorEditBarUI();
    overrides = res.overrides || {{}};
    groupOverrides[String(ACTIVE_GROUP)] = overrides;
    draftMeta = buildDraftMetaFromPayload(res, ACTIVE_GROUP);
    if (res.group_counts) GROUP_COUNTS = res.group_counts;
    updateActivationSegments();
    updateSwapRisk();
    resetGroupHistory(ACTIVE_GROUP, true);
    refreshHeaderAndSummary();
    selectCam(cams.length ? 0 : -1, false);
    loadVisibleGroupOverlays(true);
    statusEl.innerHTML = `<span style="color:#3fb950;">Discarded Group ${{ACTIVE_GROUP}} edits &amp; draft — reverted to on-disk .CAM</span>`;
  }} catch (err) {{
    statusEl.innerHTML = `<span style="color:#f85149;">Discard error: ${{err}}</span>`;
  }}
}}

async function discardAllStudioChanges() {{
  if (!DATA.loaded) return;
  discardPending3dEdit(false);
  if (!confirm("Discard all unsaved studio edits and saved drafts across ALL groups (1–4) and revert to on-disk .CAM?")) return;
  const statusEl = document.getElementById("ovCount");
  for (const g of [1, 2, 3, 4]) {{
    try {{ localStorage.removeItem(offlineDraftKey(g)); }} catch (_e) {{}}
  }}
  if (location.protocol === "file:") {{
    draftMeta = {{}};
    const baseEntry = (studioHistory.stack.length > 0) ? studioHistory.stack[0] : null;
    studioHistory = {{ stack: [], index: -1, savedIndex: -1 }};
    if (baseEntry) restoreHistoryEntry(baseEntry);
    resetGroupHistory(ACTIVE_GROUP, true);
    statusEl.textContent = "Cleared all offline session changes & local drafts.";
    return;
  }}
  statusEl.textContent = "Discarding all session edits & drafts...";
  try {{
    const r = await fetch("/api/discard-draft", {{
      method: "POST",
      headers: {{ "Content-Type": "application/json" }},
      body: JSON.stringify({{ all: true, group: ACTIVE_GROUP }}),
    }});
    const res = await r.json();
    if (!r.ok || !res.ok) {{
      statusEl.innerHTML = `<span style="color:#f85149;">Discard all error: ${{res.error || r.status}}</span>`;
      return;
    }}
    if (res.groups) {{
      const {{ gc, go }} = initGroupsFromPayload({{ ...res, active_group: ACTIVE_GROUP }});
      groupCams = gc;
      groupOverrides = go;
    }} else {{
      groupCams = {{ "1": [], "2": [], "3": [], "4": [], [String(ACTIVE_GROUP)]: res.cams || [] }};
      groupOverrides = {{ "1": {{}}, "2": {{}}, "3": {{}}, "4": {{}}, [String(ACTIVE_GROUP)]: res.overrides || {{}} }};
    }}
    cams = groupCams[String(ACTIVE_GROUP)] || [];
    overrides = groupOverrides[String(ACTIVE_GROUP)] || {{}};
    studioHistory = {{ stack: [], index: -1, savedIndex: -1 }};
    draftMeta = buildDraftMetaFromPayload(res, ACTIVE_GROUP);
    if (res.group_counts) GROUP_COUNTS = res.group_counts;
    updateActivationSegments();
    updateSwapRisk();
    resetGroupHistory(ACTIVE_GROUP, true);
    refreshHeaderAndSummary();
    selectCam(cams.length ? 0 : -1, false);
    loadVisibleGroupOverlays(true);
    statusEl.innerHTML = `<span style="color:#3fb950;">Discarded all session edits &amp; drafts across all groups — reverted to on-disk .CAM</span>`;
  }} catch (err) {{
    statusEl.innerHTML = `<span style="color:#f85149;">Discard all error: ${{err}}</span>`;
  }}
}}

// ======================== CATMULL-ROM FLIGHTPATH INTERPOLATION ========================
function interpolatePathJS(anchors, samplesPerSeg = 4, maxPoints = 32) {{
  if (!anchors || anchors.length < 2) return [];
  if (anchors.length === 2) {{
    const out = [];
    for (let i = 0; i < 6; i++) {{
      const t = i / 5;
      out.push([
        anchors[0][0] + (anchors[1][0] - anchors[0][0]) * t,
        anchors[0][1] + (anchors[1][1] - anchors[0][1]) * t,
        anchors[0][2] + (anchors[1][2] - anchors[0][2]) * t,
      ]);
    }}
    return out;
  }}
  const p0f = [2*anchors[0][0]-anchors[1][0], 2*anchors[0][1]-anchors[1][1], 2*anchors[0][2]-anchors[1][2]];
  const k = anchors.length;
  const pnf = [2*anchors[k-1][0]-anchors[k-2][0], 2*anchors[k-1][1]-anchors[k-2][1], 2*anchors[k-1][2]-anchors[k-2][2]];
  const pExt = [p0f, ...anchors, pnf];
  const dist3 = (a, b) => Math.max(1e-3, Math.hypot(b[0]-a[0], b[1]-a[1], b[2]-a[2]));
  const lerp3 = (a, b, w) => [a[0]*(1-w)+b[0]*w, a[1]*(1-w)+b[1]*w, a[2]*(1-w)+b[2]*w];
  const out = [];
  for (let i = 1; i < pExt.length - 2; i++) {{
    const p0 = pExt[i-1], p1 = pExt[i], p2 = pExt[i+1], p3 = pExt[i+2];
    const t0 = 0;
    const t1 = t0 + Math.sqrt(dist3(p0, p1));
    const t2 = t1 + Math.sqrt(dist3(p1, p2));
    const t3 = t2 + Math.sqrt(dist3(p2, p3));
    for (let s = 0; s < samplesPerSeg; s++) {{
      const t = t1 + (t2 - t1) * (s / samplesPerSeg);
      const A1 = lerp3(p0, p1, (t - t0)/(t1 - t0));
      const A2 = lerp3(p1, p2, (t - t1)/(t2 - t1));
      const A3 = lerp3(p2, p3, (t - t2)/(t3 - t2));
      const B1 = lerp3(A1, A2, (t - t0)/(t2 - t0));
      const B2 = lerp3(A2, A3, (t - t1)/(t3 - t1));
      out.push(lerp3(B1, B2, (t - t1)/(t2 - t1)));
    }}
  }}
  out.push([...anchors[anchors.length - 1]]);
  if (out.length > maxPoints) {{
    const res = [];
    for (let i = 0; i < maxPoints; i++) {{
      res.push(out[Math.round(i * (out.length - 1) / (maxPoints - 1))]);
    }}
    return res;
  }}
  return out;
}}

function computeGlobalCameraPoolCounts() {{
  const seen = new Map();
  const byGroup = {{}};
  for (const g of [1, 2, 3, 4]) {{
    const k = String(g);
    const list = Array.isArray(groupCams[k]) ? groupCams[k] : (g === ACTIVE_GROUP ? cams : []);
    const ovMap = groupOverrides[k] || (g === ACTIVE_GROUP ? overrides : {{}});
    let gTrack = 0;
    let gStatic = 0;
    for (let idx = 0; idx < list.length; idx++) {{
      const c = list[idx];
      if (!c) continue;
      const ov = c.name ? ovMap[c.name] : null;
      if (ov?.delete) continue;
      const effType = ((ov?.type || c.type || "TrackingCam") === "StaticCam") ? "StaticCam" : "TrackingCam";
      if (effType === "StaticCam") gStatic += 1;
      else gTrack += 1;
      const key = c.name || `__anon_${{k}}_${{idx}}`;
      let entry = seen.get(key);
      if (!entry) {{
        entry = {{ type: effType, groups: new Set() }};
        seen.set(key, entry);
      }}
      entry.groups.add(g);
    }}
    byGroup[k] = {{ tracking: gTrack, static: gStatic }};
  }}
  let tracking = 0;
  let staticCams = 0;
  let shared = 0;
  for (const entry of seen.values()) {{
    if (entry.type === "StaticCam") staticCams += 1;
    else tracking += 1;
    if (entry.groups.size >= 2) shared += 1;
  }}
  return {{
    tracking,
    static: staticCams,
    trackingLimit: RF2_MAX_TRACKING_CAMS,
    staticLimit: RF2_MAX_STATIC_CAMS,
    trackingFree: RF2_MAX_TRACKING_CAMS - tracking,
    staticFree: RF2_MAX_STATIC_CAMS - staticCams,
    shared,
    byGroup,
  }};
}}

function refreshPoolCounter() {{
  const bar = document.getElementById("poolCounterBar");
  const trackEl = document.getElementById("poolTrackPill");
  const staticEl = document.getElementById("poolStaticPill");
  if (!bar || !trackEl || !staticEl) return;
  const pool = computeGlobalCameraPoolCounts();
  const fmtPill = (label, used, limit, free) => (
    free >= 0
      ? `${{label}}: ${{used}}/${{limit}} (${{free}} free)`
      : `${{label}}: ${{used}}/${{limit}} (+${{-free}} over)`
  );
  const applyState = (el, used, limit, free) => {{
    el.classList.toggle("over", used >= limit);
    el.classList.toggle("warn", free > 0 && free <= RF2_POOL_WARN_FREE);
  }};
  trackEl.textContent = fmtPill("Tracking", pool.tracking, pool.trackingLimit, pool.trackingFree);
  staticEl.textContent = fmtPill("Static", pool.static, pool.staticLimit, pool.staticFree);
  applyState(trackEl, pool.tracking, pool.trackingLimit, pool.trackingFree);
  applyState(staticEl, pool.static, pool.staticLimit, pool.staticFree);

  const lines = [
    "Global active .cam pools (all 4 groups, shared cameras counted once; flightpath = 1 TrackingCam):",
    `• TrackingCam: ${{pool.tracking}}/${{pool.trackingLimit}} (${{pool.trackingFree >= 0 ? `${{pool.trackingFree}} free` : `${{-pool.trackingFree}} OVER LIMIT`}})`,
    `• StaticCam: ${{pool.static}}/${{pool.staticLimit}} (${{pool.staticFree >= 0 ? `${{pool.staticFree}} free` : `${{-pool.staticFree}} OVER LIMIT`}})`,
    `• Shared active cameras deduplicated: ${{pool.shared}}`,
    "Per-group active breakdown:",
    ...[1, 2, 3, 4].map(g => {{
      const bg = pool.byGroup[String(g)] || {{ tracking: 0, static: 0 }};
      return `  G${{g}}: ${{bg.tracking}} tracking, ${{bg.static}} static`;
    }}),
  ];
  if (pool.trackingFree < 0 || pool.staticFree < 0) {{
    lines.push("WARNING: rFactor 2 silently ignores cameras past the 512 limit in file order!");
  }}
  const tip = lines.join("\\n");
  bar.title = tip;
  trackEl.title = tip;
  staticEl.title = tip;
}}

function confirmCameraPoolLimit(targetType, delta = 1) {{
  if (delta <= 0) return true;
  const pool = computeGlobalCameraPoolCounts();
  const isStatic = targetType === "StaticCam";
  const used = isStatic ? pool.static : pool.tracking;
  const limit = isStatic ? pool.staticLimit : pool.trackingLimit;
  const nextUsed = used + delta;
  if (nextUsed <= limit) return true;
  const over = nextUsed - limit;
  const label = isStatic ? "StaticCam" : "TrackingCam";
  return confirm(
    `${{label}} pool limit reached (${{nextUsed}}/${{limit}}, +${{over}} over rF2's ${{limit}} pool limit).\\n\\n` +
    `rFactor 2 silently ignores cameras past ${{limit}} in file order. Continue anyway?`
  );
}}

function refreshHeaderAndSummary() {{
  const banner = document.getElementById("groupBanner");
  banner.className = `group-banner g${{ACTIVE_GROUP}}`;
  const titleText = (DATA && DATA.loaded && DATA.display_name) ? DATA.display_name : "Track Studio";
  document.getElementById("trackTitle").textContent = titleText;
  document.title = (DATA && DATA.loaded && DATA.display_name) ? `${{DATA.display_name}} — rF2 Camera Studio` : "rF2 Camera Studio";
  const outPathLower = String((DATA && DATA.out_cam_path) || "").replace(/\\\\/g, "/").toLowerCase();
  if (DATA.source_kind === "mas") {{
    document.getElementById("srcPill").textContent = outPathLower.includes("/userdata/cameras/") ? "MAS → UserData\\\\Cameras" : "MAS (Safe Export)";
  }} else {{
    document.getElementById("srcPill").textContent = "Loose (Live + Backup)";
  }}
  document.getElementById("activeGroupBadge").textContent = `ACTIVE: GROUP ${{ACTIVE_GROUP}}`;
  document.getElementById("trackLenSpan").textContent = `${{(DATA.track_len_m / 1000).toFixed(2)}} km`;

  GROUP_COUNTS[String(ACTIVE_GROUP)] = cams.length;
  document.querySelectorAll(".gbtn").forEach(b => {{
    const g = b.dataset.g;
    b.classList.toggle("active", parseInt(g, 10) === ACTIVE_GROUP);
    b.textContent = `G${{g}} (${{GROUP_COUNTS[g] ?? 0}})`;
  }});

  const nStatic = cams.filter(c => c.type === "StaticCam").length;
  const nFp = cams.filter(c => (c.ctrl_pts && c.ctrl_pts.length >= 2) || (c.anchors && c.anchors.length >= 2)).length;
  const nHeli = cams.filter(c => c.tier === "helicam").length;
  const nShared = cams.filter(c => {{
    const m = c.groups_mask || (1 << (ACTIVE_GROUP - 1));
    return (m & (m - 1)) !== 0;
  }}).length;
  const minClr = cams.length ? Math.min(...cams.map(c => c.hp_clr ?? 999)) : 0;
  document.getElementById("summary").innerHTML =
    `<b>${{cams.length}}</b> cams · Static: ${{nStatic}} · Flight: ${{nFp}}` +
    (nHeli ? ` · Heli: ${{nHeli}}` : "") +
    ` · Shared: ${{nShared}}` +
    (cams.length ? ` · MinHP: <b>${{minClr.toFixed(1)}}m</b>` : "");
  refreshPoolCounter();
}}

document.getElementById("btnToggleRegen").addEventListener("click", () => openRegenWizard("full"));

// ======================== 2D MAP (NORTH-UP: +X=East, +Z=North UP) ========================
const canvas = document.getElementById("map");
const ctx = canvas.getContext("2d");
let view = {{ cx: 0, cz: 0, scale: 0.05 }};

function computeBounds() {{
  if (!DATA.track_xyz || !DATA.track_xyz.length) {{
    return {{ minX: -100, maxX: 100, minZ: -100, maxZ: 100 }};
  }}
  let minX=1e9, maxX=-1e9, minZ=1e9, maxZ=-1e9;
  for (const [x,_y,z] of DATA.track_xyz) {{
    if (x<minX) minX=x; if (x>maxX) maxX=x;
    if (z<minZ) minZ=z; if (z>maxZ) maxZ=z;
  }}
  return {{ minX, maxX, minZ, maxZ }};
}}
let BOUNDS = computeBounds();

function fitLap() {{
  const w = canvas.width, h = canvas.height;
  const spanX = Math.max(20, BOUNDS.maxX - BOUNDS.minX), spanZ = Math.max(20, BOUNDS.maxZ - BOUNDS.minZ);
  view.cx = 0.5 * (BOUNDS.minX + BOUNDS.maxX);
  view.cz = 0.5 * (BOUNDS.minZ + BOUNDS.maxZ);
  view.scale = 0.88 * Math.min(w / spanX, h / spanZ);
  draw();
}}

function focusCam(c) {{
  if (!c) return;
  const effPos = getCameraWorldPos(c);
  const pts = getActivationPoints(c);
  const ap = (pts[selectedActivationPointIdx] || pts[0] || {{ act: c.act }}).act || effPos;
  view.cx = 0.5 * (effPos[0] + ap[0]);
  view.cz = 0.5 * (effPos[2] + ap[2]);
  view.scale = Math.max(view.scale, 1.8);
  draw();
}}

function w2s(x, z) {{
  return [(x - view.cx) * view.scale + canvas.width * 0.5, -(z - view.cz) * view.scale + canvas.height * 0.5];
}}
function s2w(sx, sy) {{
  return [(sx - canvas.width * 0.5) / view.scale + view.cx, -(sy - canvas.height * 0.5) / view.scale + view.cz];
}}

function nearestWp(wx, wz) {{
  const points = DATA.track_wp_xyz || DATA.track_xyz;
  const step = points === DATA.track_wp_xyz ? 1 : STEP;
  let bestSub = 0, bestD2 = 1e18;
  for (let i = 0; i < points.length; i++) {{
    const p = points[i];
    const d2 = (p[0] - wx)**2 + (p[2] - wz)**2;
    if (d2 < bestD2) {{ bestD2 = d2; bestSub = i; }}
  }}
  return (bestSub * step) % N_WP;
}}

function getActivationPoints(c) {{
  if (!Array.isArray(c.activation_points) || !c.activation_points.length) {{
    const act = c.act || wpPoint(c.act_wp || 0);
    c.activation_points = [{{
      act: [...act], rad: c.rad, act_wp: c.act_wp || 0, seg_s: c.seg_s, seg_e: c.seg_e
    }}];
  }}
  return c.activation_points;
}}

function syncPrimaryActivationPoint(c) {{
  const first = getActivationPoints(c)[0];
  c.act = [...first.act];
  c.rad = first.rad;
  c.act_wp = first.act_wp;
  c.seg_s = first.seg_s ?? first.act_wp;
  c.seg_e = first.seg_e ?? first.act_wp;
}}

const SWAP_NEAR_MARGIN_M = 2.0;
let swapRiskPointCount = 0;
let swapRiskCamCount = 0;
let _trackLineCache = {{ ptsRef: null, offRef: null, lines: null }};

function getAuditTrackLines() {{
  const pts = DATA.track_wp_xyz;
  if (!pts || !pts.length) return null;
  const offs = DATA.track_wp_lr_off;
  if (_trackLineCache.ptsRef === pts && _trackLineCache.offRef === offs && _trackLineCache.lines) {{
    return _trackLineCache.lines;
  }}
  const n = pts.length;
  const cx = new Float64Array(n), cy = new Float64Array(n), cz = new Float64Array(n);
  const lx = new Float64Array(n), lz = new Float64Array(n);
  const rx = new Float64Array(n), rz = new Float64Array(n);
  const hasOffs = Array.isArray(offs) && offs.length === n;
  for (let i = 0; i < n; i++) {{
    const p = pts[i];
    cx[i] = p[0]; cy[i] = p[1]; cz[i] = p[2];
    if (hasOffs) {{
      const o = offs[i];
      lx[i] = p[0] + o[0]; lz[i] = p[2] + o[1];
      rx[i] = p[0] + o[2]; rz[i] = p[2] + o[3];
    }} else {{
      const pPrev = pts[(i - 1 + n) % n];
      const pNext = pts[(i + 1) % n];
      const tx = pNext[0] - pPrev[0], tz = pNext[2] - pPrev[2];
      const len = Math.hypot(tx, tz) || 1;
      const nx = tz / len, nz = -tx / len;
      lx[i] = p[0] + nx * 4.0; lz[i] = p[2] + nz * 4.0;
      rx[i] = p[0] - nx * 4.0; rz[i] = p[2] - nz * 4.0;
    }}
  }}
  const lines = [
    {{ name: "left", x: lx, y: cy, z: lz }},
    {{ name: "center", x: cx, y: cy, z: cz }},
    {{ name: "right", x: rx, y: cy, z: rz }},
  ];
  _trackLineCache = {{ ptsRef: pts, offRef: offs, lines }};
  return lines;
}}

function refreshSwapFilterBtn() {{
  const btn = document.getElementById("btnFilterSwap");
  if (!btn) return;
  btn.textContent = swapRiskCamCount > 0 ? `Swap Risk (${{swapRiskCamCount}})` : "Swap Risk";
  btn.classList.toggle("btn-swap-alert", swapRiskCamCount > 0);
}}

function updateSwapRisk() {{
  for (const c of cams) {{
    c.has_swap_risk = false;
    for (const pt of getActivationPoints(c)) pt.swap_risk = null;
  }}
  swapRiskPointCount = 0;
  swapRiskCamCount = 0;

  const lines = getAuditTrackLines();
  if (!lines || !DATA.track_s || !DATA.track_s.length) {{
    refreshSwapFilterBtn();
    return;
  }}
  const n = lines[0].x.length;
  const totalLen = DATA.track_len_exact_m || DATA.track_len_m || 1;
  const anchors = [];
  const distinctCams = new Set();
  for (const c of cams) {{
    if (overrides[c.name]?.delete) continue;
    const pts = getActivationPoints(c);
    for (let pointIdx = 0; pointIdx < pts.length; pointIdx++) {{
      const point = pts[pointIdx];
      const wp = ((Math.round(point.act_wp) % n) + n) % n;
      anchors.push({{
        c, point, pointIdx, wp,
        s: DATA.track_s[wp] || 0,
        pos: point.act || wpPoint(wp),
        rad: Number(point.rad) > 0 ? Number(point.rad) : 14.0,
      }});
      distinctCams.add(c.idx);
    }}
  }}
  if (anchors.length < 2 || distinctCams.size < 2) {{
    refreshSwapFilterBtn();
    return;
  }}
  anchors.sort((a, b) => a.s - b.s || a.c.idx - b.c.idx || a.pointIdx - b.pointIdx);
  const m = anchors.length;
  const ax = new Float64Array(m), ay = new Float64Array(m), az = new Float64Array(m);
  const arad = new Float64Array(m), acam = new Int32Array(m), awp = new Int32Array(m);
  const aname = new Array(m);
  const reasonsByIdx = Array.from({{ length: m }}, () => new Set());
  const peersByIdx = Array.from({{ length: m }}, () => new Set());
  const linesByIdx = Array.from({{ length: m }}, () => new Set());

  for (let j = 0; j < m; j++) {{
    const a = anchors[j];
    ax[j] = a.pos[0]; ay[j] = a.pos[1]; az[j] = a.pos[2];
    arad[j] = a.rad; acam[j] = a.c.idx; awp[j] = a.wp; aname[j] = a.c.name;
  }}

  function flagAnchor(idx, reason, lname, peerIdx = -1) {{
    reasonsByIdx[idx].add(reason);
    linesByIdx[idx].add(lname);
    if (peerIdx >= 0 && acam[peerIdx] !== acam[idx]) {{
      peersByIdx[idx].add(aname[peerIdx]);
    }}
  }}

  const winner = new Int32Array(n);
  const winnerCam = new Int32Array(n);
  const bestScores = new Float64Array(n);
  const winCounts = new Int32Array(m);

  for (const line of lines) {{
    const tx = line.x, ty = line.y, tz = line.z;
    winCounts.fill(0);
    let prevW = 0;
    for (let w = 0; w < n; w++) {{
      const px = tx[w], py = ty[w], pz = tz[w];
      let bestJ = prevW;
      let bestS = Math.hypot(px - ax[prevW], py - ay[prevW], pz - az[prevW]) - arad[prevW];
      for (let j = 0; j < m; j++) {{
        if (j === prevW) continue;
        const maxD = bestS + arad[j];
        const dx = px - ax[j];
        if (dx > maxD || dx < -maxD) continue;
        const dz = pz - az[j];
        if (dz > maxD || dz < -maxD) continue;
        const sc = Math.hypot(dx, py - ay[j], dz) - arad[j];
        if (sc < bestS) {{ bestS = sc; bestJ = j; }}
      }}
      winner[w] = bestJ;
      winnerCam[w] = acam[bestJ];
      bestScores[w] = bestS;
      winCounts[bestJ]++;
      prevW = bestJ;
    }}

    // 1. Shadowed / skipped
    for (let j = 0; j < m; j++) {{
      if (winCounts[j] === 0) {{
        const wWin = winner[awp[j]];
        if (acam[wWin] !== acam[j]) flagAnchor(j, "shadowed", line.name, wWin);
      }}
    }}

    // 2. Exact cyclic multi-swap / out-of-order reversal
    const runs = [];
    for (let w = 0; w < n; w++) {{
      const aWin = winner[w];
      const cWin = acam[aWin];
      if (!runs.length || runs[runs.length - 1].camIdx !== cWin) {{
        runs.push({{ camIdx: cWin, startWp: w, endWp: w, firstAnchor: aWin, lastAnchor: aWin, anchors: new Set([aWin]) }});
      }} else {{
        const last = runs[runs.length - 1];
        last.endWp = w;
        last.lastAnchor = aWin;
        last.anchors.add(aWin);
      }}
    }}
    if (runs.length >= 2 && runs[0].camIdx === runs[runs.length - 1].camIdx) {{
      const first = runs[0], last = runs.pop();
      for (const aWin of last.anchors) first.anchors.add(aWin);
      first.startWp = last.startWp;
      first.firstAnchor = last.firstAnchor;
    }}
    if (runs.length >= 3) {{
      if (m === 2) {{
        flagAnchor(0, "swap", line.name, 1);
        flagAnchor(1, "swap", line.name, 0);
      }} else if (m >= 3) {{
        const nRuns = runs.length;
        for (let t = 0; t < nRuns; t++) {{
          const u = runs[t].lastAnchor;
          const v = runs[(t + 1) % nRuns].firstAnchor;
          if (acam[u] !== acam[v] && ((v - u + m) % m) > m * 0.5) {{
            flagAnchor(u, "swap", line.name, v);
            flagAnchor(v, "swap", line.name, u);
          }}
        }}
        const runsForAnchor = Array.from({{ length: m }}, () => []);
        for (let t = 0; t < nRuns; t++) {{
          for (const aWin of runs[t].anchors) runsForAnchor[aWin].push(t);
        }}
        for (let j = 0; j < m; j++) {{
          const rIdxs = runsForAnchor[j];
          if (rIdxs.length < 2) continue;
          const sHome = DATA.track_s[awp[j]] || 0;
          let bestT = rIdxs[0], bestDist = Infinity;
          for (const t of rIdxs) {{
            const s1 = DATA.track_s[runs[t].startWp] || 0;
            const s2 = DATA.track_s[runs[t].endWp] || 0;
            const d1 = Math.min(Math.abs(s1 - sHome), totalLen - Math.abs(s1 - sHome));
            const d2 = Math.min(Math.abs(s2 - sHome), totalLen - Math.abs(s2 - sHome));
            const dm = Math.min(d1, d2);
            if (dm < bestDist) {{ bestDist = dm; bestT = t; }}
          }}
          for (const t of rIdxs) {{
            if (t === bestT) continue;
            const prevA = runs[(t - 1 + nRuns) % nRuns].lastAnchor;
            const nextA = runs[(t + 1) % nRuns].firstAnchor;
            flagAnchor(j, "swap", line.name, prevA);
            flagAnchor(j, "swap", line.name, nextA);
            flagAnchor(prevA, "swap", line.name, j);
            flagAnchor(nextA, "swap", line.name, j);
          }}
        }}
      }}
    }}

    // 3. Near-swap within SWAP_NEAR_MARGIN_M
    const nearLists = Array.from({{ length: m }}, () => []);
    for (let w = 0; w < n; w++) {{
      const px = tx[w], py = ty[w], pz = tz[w];
      const thresh = bestScores[w] + SWAP_NEAR_MARGIN_M;
      for (let j = 0; j < m; j++) {{
        const maxD = thresh + arad[j];
        const dx = px - ax[j];
        if (dx > maxD || dx < -maxD) continue;
        const dz = pz - az[j];
        if (dz > maxD || dz < -maxD) continue;
        const sc = Math.hypot(dx, py - ay[j], dz) - arad[j];
        if (sc <= thresh) nearLists[j].push(w);
      }}
    }}
    function gapAllSameCam(startExcl, endExcl, camId) {{
      for (let k = startExcl; k < endExcl; k++) {{
        if (winnerCam[k] !== camId) return false;
      }}
      return true;
    }}
    for (let j = 0; j < m; j++) {{
      const nw = nearLists[j];
      if (!nw.length || nw.length === n) continue;
      const aCam = acam[j];
      const intervals = [[nw[0]]];
      for (let idx = 1; idx < nw.length; idx++) {{
        const w = nw[idx];
        const lastIv = intervals[intervals.length - 1];
        const wPrev = lastIv[lastIv.length - 1];
        if (w === wPrev + 1 || gapAllSameCam(wPrev + 1, w, aCam)) {{
          lastIv.push(w);
        }} else {{
          intervals.push([w]);
        }}
      }}
      if (intervals.length >= 2) {{
        const firstW = intervals[0][0];
        const lastIv = intervals[intervals.length - 1];
        const lastW = lastIv[lastIv.length - 1];
        if (gapAllSameCam(lastW + 1, n, aCam) && gapAllSameCam(0, firstW, aCam)) {{
          intervals[0] = lastIv.concat(intervals[0]);
          intervals.pop();
        }}
      }}
      if (intervals.length >= 2) {{
        const wHome = awp[j];
        const sHome = DATA.track_s[wHome] || 0;
        let homeIv = 0, bestIvDist = Infinity;
        for (let ivI = 0; ivI < intervals.length; ivI++) {{
          const iv = intervals[ivI];
          let foundHome = false, minD = Infinity;
          for (const w of iv) {{
            if (w === wHome) {{ foundHome = true; break; }}
            const sw = DATA.track_s[w] || 0;
            const d = Math.min(Math.abs(sw - sHome), totalLen - Math.abs(sw - sHome));
            if (d < minD) minD = d;
          }}
          if (foundHome) {{ homeIv = ivI; break; }}
          if (minD < bestIvDist) {{ bestIvDist = minD; homeIv = ivI; }}
        }}
        for (let ivI = 0; ivI < intervals.length; ivI++) {{
          if (ivI === homeIv) continue;
          flagAnchor(j, "near-swap", line.name);
          for (const w of intervals[ivI]) {{
            const bIdx = winner[w];
            if (acam[bIdx] !== aCam) {{
              flagAnchor(j, "near-swap", line.name, bIdx);
              flagAnchor(bIdx, "near-swap", line.name, j);
            }}
          }}
        }}
      }}
    }}
  }}

  const flaggedCams = new Set();
  for (let j = 0; j < m; j++) {{
    if (!reasonsByIdx[j].size) continue;
    anchors[j].point.swap_risk = {{
      reasons: Array.from(reasonsByIdx[j]).sort(),
      peers: Array.from(peersByIdx[j]).sort(),
      lines: Array.from(linesByIdx[j]).sort(),
    }};
    anchors[j].c.has_swap_risk = true;
    swapRiskPointCount++;
    flaggedCams.add(anchors[j].c.idx);
  }}
  swapRiskCamCount = flaggedCams.size;
  refreshSwapFilterBtn();
}}

function updateActivationSegmentsForList(camList) {{
  if (!Array.isArray(camList) || !DATA.track_s || !DATA.track_s.length) return;
  const totalLen = DATA.track_len_exact_m || DATA.track_len_m;
  const anchors = camList.flatMap(c => getActivationPoints(c).map((point, pointIdx) => ({{
    c, point, pointIdx, s: DATA.track_s[Math.round(point.act_wp) % N_WP]
  }}))).sort((a, b) => a.s - b.s || a.c.idx - b.c.idx || a.pointIdx - b.pointIdx);
  if (!anchors.length) return;
  if (anchors.length === 1) {{
    anchors[0].point.seg_s = 0;
    anchors[0].point.seg_e = N_WP - 1;
    anchors[0].point.span_m = totalLen;
  }} else {{
    for (let i = 0; i < anchors.length; i++) {{
      const current = anchors[i];
      const prev = anchors[(i - 1 + anchors.length) % anchors.length];
      const next = anchors[(i + 1) % anchors.length];
      const prevGap = (current.s - prev.s + totalLen) % totalLen;
      const nextGap = (next.s - current.s + totalLen) % totalLen;
      const startS = (current.s - prevGap * 0.5 + totalLen) % totalLen;
      const endS = (current.s + nextGap * 0.5) % totalLen;
      current.point.seg_s = nearestWpAtS(startS);
      current.point.seg_e = nearestWpAtS(endS);
      current.point.span_m = (prevGap + nextGap) * 0.5;
    }}
  }}
  for (const c of camList) {{
    const first = getActivationPoints(c)[0];
    c.act = [...first.act];
    c.rad = first.rad;
    c.act_wp = first.act_wp;
    c.seg_s = first.seg_s ?? first.act_wp;
    c.seg_e = first.seg_e ?? first.act_wp;
    c.vis_m = first.span_m ?? c.vis_m;
    c.km = Number((DATA.track_s[Math.round(first.act_wp) % N_WP] / 1000).toFixed(3));
  }}
}}

function updateActivationSegments() {{
  updateActivationSegmentsForList(cams);
  updateSwapRisk();
}}

function recomputeGroupCountsFromClient() {{
  for (const g of [1, 2, 3, 4]) {{
    const k = String(g);
    if (Array.isArray(groupCams[k])) {{
      GROUP_COUNTS[k] = groupCams[k].length;
    }}
  }}
  document.querySelectorAll(".gbtn").forEach(b => {{
    const g = b.dataset.g;
    b.textContent = `G${{g}} (${{GROUP_COUNTS[g] ?? 0}})`;
  }});
  refreshPoolCounter();
}}

function syncCameraAcrossGroups(camName, sourceGroup = ACTIVE_GROUP) {{
  const srcKey = String(sourceGroup);
  const srcList = groupCams[srcKey] || [];
  const srcCam = srcList.find(x => x.name === camName);
  if (!srcCam) return {{ presentInActive: false, activeIdx: -1 }};
  const srcOv = (groupOverrides[srcKey] || {{}})[camName];
  const mask = Number((srcOv && srcOv.groups_mask !== undefined) ? srcOv.groups_mask : (srcCam.groups_mask || (1 << (sourceGroup - 1))));
  srcCam.groups_mask = mask;

  const cleanCam = JSON.parse(JSON.stringify(srcCam));
  delete cleanCam.has_swap_risk;
  delete cleanCam._live_ground_y;
  if (Array.isArray(cleanCam.activation_points)) {{
    for (const pt of cleanCam.activation_points) delete pt.swap_risk;
  }}
  const cleanOv = srcOv ? JSON.parse(JSON.stringify(srcOv)) : null;

  for (const g of [1, 2, 3, 4]) {{
    const k = String(g);
    const belongs = Boolean(mask & (1 << (g - 1)));
    if (!belongs && !Object.prototype.hasOwnProperty.call(groupCams, k)) {{
      continue;
    }}
    if (!Array.isArray(groupCams[k])) groupCams[k] = [];
    if (!groupOverrides[k]) groupOverrides[k] = {{}};
    const list = groupCams[k];
    const existingIdx = list.findIndex(x => x.name === camName);
    let listChanged = false;

    if (belongs) {{
      if (g !== sourceGroup) {{
        const copy = JSON.parse(JSON.stringify(cleanCam));
        if (existingIdx >= 0) {{
          list[existingIdx] = copy;
        }} else {{
          list.push(copy);
        }}
        list.sort((a, b) => (a.act_wp || 0) - (b.act_wp || 0) || String(a.name).localeCompare(String(b.name)));
        for (let i = 0; i < list.length; i++) list[i].idx = i;
        listChanged = true;
      }} else {{
        srcCam.idx = existingIdx >= 0 ? existingIdx : srcCam.idx;
      }}
      if (cleanOv && Object.keys(cleanOv).length > 0) {{
        groupOverrides[k][camName] = JSON.parse(JSON.stringify(cleanOv));
      }} else {{
        delete groupOverrides[k][camName];
      }}
    }} else {{
      if (existingIdx >= 0) {{
        list.splice(existingIdx, 1);
        for (let i = 0; i < list.length; i++) list[i].idx = i;
        listChanged = true;
      }}
      delete groupOverrides[k][camName];
    }}

    if (listChanged) {{
      updateActivationSegmentsForList(list);
    }}
  }}

  cams = groupCams[String(ACTIVE_GROUP)] || [];
  overrides = groupOverrides[String(ACTIVE_GROUP)] || {{}};
  recomputeGroupCountsFromClient();
  const activeIdx = cams.findIndex(x => x.name === camName);
  return {{ presentInActive: activeIdx >= 0, activeIdx }};
}}

function nearestWpAtS(targetS) {{
  const totalLen = DATA.track_len_exact_m || DATA.track_len_m;
  const target = ((targetS % totalLen) + totalLen) % totalLen;
  let lo = 0, hi = DATA.track_s.length;
  while (lo < hi) {{
    const mid = (lo + hi) >> 1;
    if (DATA.track_s[mid] < target) lo = mid + 1;
    else hi = mid;
  }}
  let bestWp = 0, bestDistance = Infinity;
  for (const i of [Math.max(0, lo - 1), Math.min(DATA.track_s.length - 1, lo)]) {{
    const direct = Math.abs(DATA.track_s[i] - target);
    const distance = Math.min(direct, totalLen - direct);
    if (distance < bestDistance) {{ bestDistance = distance; bestWp = i; }}
  }}
  return bestWp;
}}

function updateActivationPointInspector(c) {{
  const points = getActivationPoints(c);
  selectedActivationPointIdx = Math.max(0, Math.min(points.length - 1, selectedActivationPointIdx));
  const select = document.getElementById("ovActPoint");
  select.innerHTML = points.map((_p, i) => `<option value="${{i}}">Point ${{i + 1}}</option>`).join("");
  select.value = String(selectedActivationPointIdx);
  const point = points[selectedActivationPointIdx];
  document.getElementById("ovActWp").value = point.act_wp;
  document.getElementById("ovActRadius").value = Number(point.rad).toFixed(2);
  const delActBtn = document.getElementById("btnDelActPoint");
  if (delActBtn) {{
    const canDelete = points.length > 1;
    delActBtn.disabled = !canDelete;
    delActBtn.style.opacity = canDelete ? "1" : "0.4";
    delActBtn.style.cursor = canDelete ? "pointer" : "not-allowed";
    delActBtn.title = canDelete
      ? `Delete Point ${{selectedActivationPointIdx + 1}}`
      : "A camera must have at least 1 activation point";
  }}
  const warnEl = document.getElementById("ovSwapWarn");
  if (!warnEl) return;
  const isDel = Boolean(overrides[c.name]?.delete);
  if (isDel) {{
    warnEl.style.display = "none";
    warnEl.textContent = "";
    return;
  }}
  const risk = point.swap_risk;
  const otherRiskPts = [];
  for (let i = 0; i < points.length; i++) {{
    if (i !== selectedActivationPointIdx && points[i].swap_risk) otherRiskPts.push(i + 1);
  }}
  if (!risk && !otherRiskPts.length) {{
    warnEl.style.display = "none";
    warnEl.textContent = "";
    return;
  }}
  const parts = [];
  if (risk) {{
    const reasonText = risk.reasons.map(r => r === "near-swap" ? "near-swap (<=2m)" : r).join(", ");
    const peerText = risk.peers.length ? ` · Peers: ${{risk.peers.join(", ")}}` : "";
    const lineText = risk.lines.length ? ` · Lines: ${{risk.lines.join("/")}}` : "";
    parts.push(`<b>Swap risk (Point ${{selectedActivationPointIdx + 1}}):</b> ${{reasonText}}${{peerText}}${{lineText}}`);
  }}
  if (otherRiskPts.length) {{
    parts.push(`Other flagged point(s) on this camera: ${{otherRiskPts.map(n => "Point " + n).join(", ")}}`);
  }}
  parts.push(`<div style="margin-top:6px;"><button class="btn" id="btnResolveSwap" style="border-color:#f85149;color:#ff7b72;">Auto-Resolve Swap Risk</button></div>`);
  warnEl.innerHTML = parts.join("<br>");
  warnEl.style.display = "block";
  const rBtn = document.getElementById("btnResolveSwap");
  if (rBtn) rBtn.addEventListener("click", () => autoResolveSelectedSwaps([c.name]));
}}

function moveActivationPoint(point, wx, wz) {{
  point.act_wp = Math.round(nearestWp(wx, wz));
  point.act = wpPoint(point.act_wp);
}}

function resize() {{
  const r = canvas.parentElement.getBoundingClientRect();
  canvas.width = r.width;
  canvas.height = r.height;
  draw();
}}
window.addEventListener("resize", resize);

function drawCompass(w) {{
  const cx = w - 34, cy = 36, r = 22;
  ctx.save();
  ctx.fillStyle = "rgba(22,27,34,0.88)";
  ctx.strokeStyle = "#30363d";
  ctx.lineWidth = 1;
  ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
  ctx.fillStyle = "#f85149";
  ctx.beginPath();
  ctx.moveTo(cx, cy - 14); ctx.lineTo(cx - 5, cy + 2); ctx.lineTo(cx, cy - 1); ctx.lineTo(cx + 5, cy + 2);
  ctx.closePath(); ctx.fill();
  ctx.fillStyle = "#e6edf3"; ctx.font = "bold 10px system-ui, sans-serif";
  ctx.textAlign = "center"; ctx.textBaseline = "middle";
  ctx.fillText("N", cx, cy + 11);
  ctx.fillStyle = "#8b949e"; ctx.font = "9px system-ui, sans-serif";
  ctx.fillText("E", cx + 15, cy); ctx.fillText("W", cx - 15, cy);
  ctx.restore();
}}

function draw(now = performance.now()) {{
  const w = canvas.width, h = canvas.height;
  const pulse = 0.5 - 0.5 * Math.cos(((now || performance.now()) / 500) * Math.PI);
  ctx.fillStyle = "#0b0e12";
  ctx.fillRect(0, 0, w, h);
  if (!DATA.track_xyz || !DATA.track_xyz.length) {{
    drawCompass(w);
    return;
  }}

  if (document.getElementById("chkCrowd").checked && DATA.crowd_xz.length) {{
    ctx.fillStyle = "rgba(46,160,67,0.35)";
    for (const [x, z] of DATA.crowd_xz) {{
      const [sx, sz] = w2s(x, z);
      if (sx < -4 || sx > w+4 || sz < -4 || sz > h+4) continue;
      ctx.fillRect(sx-1.5, sz-1.5, 3, 3);
    }}
  }}

  ctx.lineWidth = Math.max(1.5, Math.min(5, view.scale * 4));
  ctx.strokeStyle = "#3b434d";
  ctx.beginPath();
  for (let i = 0; i < DATA.track_xyz.length; i++) {{
    const [sx, sz] = w2s(DATA.track_xyz[i][0], DATA.track_xyz[i][2]);
    if (i === 0) ctx.moveTo(sx, sz); else ctx.lineTo(sx, sz);
  }}
  ctx.closePath(); ctx.stroke();

  if (document.getElementById("chkHP").checked) {{
    ctx.strokeStyle = "#d29922";
    ctx.lineWidth = Math.max(2.2, Math.min(7, view.scale * 5));
    ctx.beginPath();
    let penDown = false;
    for (let i = 0; i < DATA.track_xyz.length; i++) {{
      if (DATA.track_hp[i]) {{
        const [sx, sz] = w2s(DATA.track_xyz[i][0], DATA.track_xyz[i][2]);
        if (!penDown) {{ ctx.moveTo(sx, sz); penDown = true; }} else ctx.lineTo(sx, sz);
      }} else {{
        penDown = false;
      }}
    }}
    ctx.stroke();
  }}

  if (document.getElementById("chkG1").checked) {{
    ctx.fillStyle = "rgba(248,81,73,0.65)";
    for (const [x, z] of DATA.g1_xz) {{
      const [sx, sz] = w2s(x, z);
      if (sx < -6 || sx > w+6 || sz < -6 || sz > h+6) continue;
      ctx.beginPath(); ctx.arc(sx, sz, 3, 0, Math.PI*2); ctx.fill();
    }}
  }}

  const activeGroupVisible = document.getElementById(`chkG${{ACTIVE_GROUP}}`).checked;
  const activeNames = new Set(cams.map(c => c.name));
  const groupColors = {{ 1: "#f85149", 2: "#3fb950", 3: "#58a6ff", 4: "#bc8cff" }};
  for (let group = 1; group <= 4; group++) {{
    if (group === ACTIVE_GROUP || !document.getElementById(`chkG${{group}}`).checked) continue;
    for (const c of (groupCams[String(group)] || [])) {{
      if (activeGroupVisible && activeNames.has(c.name)) continue;
      const [sx, sz] = w2s(c.pos[0], c.pos[2]);
      if (sx < -8 || sx > w + 8 || sz < -8 || sz > h + 8) continue;
      ctx.fillStyle = groupColors[group];
      ctx.beginPath(); ctx.arc(sx, sz, 3.2, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = "#0b0e12"; ctx.lineWidth = 1; ctx.stroke();
    }}
  }}

  const showAct = document.getElementById("chkAct").checked;
  for (const c of (activeGroupVisible ? cams : [])) {{
    const effPos = getCameraWorldPos(c);
    const [cx, cz] = w2s(effPos[0], effPos[2]);
    const points = getActivationPoints(c);
    const isSel = c.idx === selectedIdx;
    const isMulti = selectedIdxs.has(c.idx);
    const isDel = Boolean(overrides[c.name]?.delete);
    const hasPath = (c.ctrl_pts && c.ctrl_pts.length >= 2);
    const pointScreens = points.map(point => w2s(point.act[0], point.act[2]));
    const allOffscreen = pointScreens.every(([px, pz]) => px < -80 || px > w+80 || pz < -80 || pz > h+80);
    if (!isSel && !isMulti && !hasPath && cx < -80 && allOffscreen) continue;
    if (!isSel && !isMulti && !hasPath && cx > w+80 && allOffscreen) continue;
    if (!isSel && !isMulti && !hasPath && cz < -80 && allOffscreen) continue;
    if (!isSel && !isMulti && !hasPath && cz > h+80 && allOffscreen) continue;

    // Flightpath spline + anchors
    if (hasPath) {{
      ctx.strokeStyle = isSel ? "#ffd33d" : (isMulti ? "#f0883e" : (c.tier === "helicam" ? "#2dd4bf" : "#58a6ff"));
      ctx.lineWidth = (isSel || isMulti) ? 2.5 : (c.tier === "helicam" ? 2.0 : 1.5);
      ctx.beginPath();
      for (let i = 0; i < c.ctrl_pts.length; i++) {{
        const [px, pz] = w2s(c.ctrl_pts[i][0], c.ctrl_pts[i][2]);
        if (i === 0) ctx.moveTo(px, pz); else ctx.lineTo(px, pz);
      }}
      ctx.stroke();
    }}

    if (isSel && c.anchors && c.anchors.length > 0) {{
      for (let ai = 0; ai < c.anchors.length; ai++) {{
        const [px, pz] = w2s(c.anchors[ai][0], c.anchors[ai][2]);
        ctx.fillStyle = ai === selectedAnchorIdx ? "#f85149" : "#ffd33d";
        ctx.beginPath(); ctx.arc(px, pz, 5, 0, Math.PI*2); ctx.fill();
        ctx.strokeStyle = "#0d1117"; ctx.lineWidth = 1.5; ctx.stroke();
        // Midpoint insert diamond
        if (drawMode && ai + 1 < c.anchors.length) {{
          const [nx, nz] = w2s(c.anchors[ai+1][0], c.anchors[ai+1][2]);
          const mx = 0.5*(px+nx), mz = 0.5*(pz+nz);
          ctx.fillStyle = "rgba(88,166,255,0.85)";
          ctx.fillRect(mx - 3, mz - 3, 6, 6);
        }}
      }}
    }}

    const hasRiskPoint = !isDel && points.some(pt => Boolean(pt.swap_risk));
    if (showAct && (view.scale > 0.25 || isSel || isMulti || hasRiskPoint)) {{
      for (let pointIdx = 0; pointIdx < points.length; pointIdx++) {{
        const point = points[pointIdx];
        const isRisk = !isDel && Boolean(point.swap_risk);
        if (!isRisk && !(view.scale > 0.25 || isSel || isMulti)) continue;
        const [ax, az] = w2s(point.act[0], point.act[2]);
        const isPointSelected = isSel && pointIdx === selectedActivationPointIdx;
        const rRing = Math.max(2, point.rad * view.scale);
        if (isRisk) {{
          ctx.fillStyle = `rgba(248, 81, 73, ${{(0.08 + 0.24 * pulse).toFixed(3)}})`;
          ctx.beginPath(); ctx.arc(ax, az, Math.max(rRing, 5) + 3 + pulse * 6, 0, Math.PI * 2); ctx.fill();
          ctx.strokeStyle = `rgba(255, 59, 48, ${{(0.35 + 0.65 * pulse).toFixed(3)}})`;
          ctx.lineWidth = isPointSelected ? (2.2 + 1.0 * pulse) : (1.5 + 1.2 * pulse);
          ctx.beginPath(); ctx.arc(ax, az, rRing, 0, Math.PI * 2); ctx.stroke();
          const dotR = (isPointSelected ? 4.8 : 3.4) + pulse * 1.6;
          ctx.fillStyle = `rgba(255, 59, 48, ${{(0.45 + 0.55 * pulse).toFixed(3)}})`;
          ctx.beginPath(); ctx.arc(ax, az, dotR, 0, Math.PI * 2); ctx.fill();
          if (isPointSelected) {{
            ctx.strokeStyle = "#ffffff";
            ctx.lineWidth = 1.5;
            ctx.stroke();
          }}
        }} else {{
          ctx.strokeStyle = isPointSelected ? "#58a6ff" : (isMulti ? "rgba(210,153,34,0.7)" : "rgba(88,166,255,0.28)");
          ctx.lineWidth = isPointSelected || isMulti ? 2 : 1;
          ctx.beginPath(); ctx.arc(ax, az, rRing, 0, Math.PI * 2); ctx.stroke();
          ctx.fillStyle = isPointSelected ? "#ffffff" : (isMulti ? "#d29922" : "rgba(139,148,158,0.7)");
          ctx.beginPath(); ctx.arc(ax, az, isPointSelected ? 4.5 : 3, 0, Math.PI * 2); ctx.fill();
        }}
        if (view.scale > 0.25 || isSel || isMulti) {{
          ctx.strokeStyle = isRisk ? "rgba(248,81,73,0.45)" : (isPointSelected ? "rgba(255,255,255,0.8)" : "rgba(139,148,158,0.22)");
          ctx.lineWidth = 1;
          ctx.beginPath(); ctx.moveTo(cx, cz); ctx.lineTo(ax, az); ctx.stroke();
        }}
      }}
    }}

    const baseCol = isDel ? "rgba(248,81,73,0.45)" : (isSel ? "#ffffff" : (c.tier === "helicam" ? "#2dd4bf" : (hasPath ? "#388bfd" : (c.type === "StaticCam" ? "#a371f7" : (c.tier === "crowd" ? "#3fb950" : "#58a6ff")))));
    ctx.fillStyle = baseCol;
    const rDot = isSel ? 5.5 : (isMulti ? 4.8 : (view.scale > 0.4 ? 3.8 : 2.5));
    ctx.beginPath(); ctx.arc(cx, cz, rDot, 0, Math.PI*2); ctx.fill();
    if (isSel) {{
      ctx.strokeStyle = "#f85149"; ctx.lineWidth = 2; ctx.stroke();
    }} else if (isMulti) {{
      ctx.strokeStyle = "#ffd33d"; ctx.lineWidth = 2; ctx.stroke();
    }}
    if (isDel) {{
      ctx.strokeStyle = "#f85149"; ctx.lineWidth = 1.6;
      ctx.beginPath(); ctx.moveTo(cx-4, cz-4); ctx.lineTo(cx+4, cz+4); ctx.moveTo(cx+4, cz-4); ctx.lineTo(cx-4, cz+4); ctx.stroke();
    }}
  }}

  // AIW Timing Sector boundary markers (S/F, S2, S3)
  if (DATA.loaded && DATA.track_wp_xyz && DATA.track_wp_xyz.length) {{
    const secInfo = getTimingSectors();
    if (secInfo && Array.isArray(secInfo.sectors)) {{
      const secMeta = [
        {{ idx: 0, label: "S/F", col: "#f0f6fc" }},
        {{ idx: 1, label: "S2", col: "#58a6ff" }},
        {{ idx: 2, label: "S3", col: "#d29922" }},
      ];
      ctx.save();
      ctx.font = "bold 10px system-ui, sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      for (const sm of secMeta) {{
        const sec = secInfo.sectors[sm.idx];
        if (!sec) continue;
        const bWp = ((Number(sec.start_wp) || 0) % N_WP + N_WP) % N_WP;
        const p0 = DATA.track_wp_xyz[bWp];
        const p1 = DATA.track_wp_xyz[(bWp + 1) % N_WP];
        if (!p0 || !p1) continue;
        const [bx, bz] = w2s(p0[0], p0[2]);
        if (bx < -30 || bx > w + 30 || bz < -30 || bz > h + 30) continue;
        const [nx, nz] = w2s(p1[0], p1[2]);
        let tx = nx - bx, tz = nz - bz;
        const tl = Math.hypot(tx, tz) || 1;
        tx /= tl; tz /= tl;
        const px = -tz, pz = tx;
        const isEditingThis = editSectorsMode && activeSectorBoundaryIdx === sm.idx;
        const tickLen = isEditingThis ? 14 : (sm.idx === 0 ? 10 : 8);
        if (isEditingThis) {{
          ctx.save();
          ctx.strokeStyle = "rgba(88,166,255,0.45)";
          ctx.lineWidth = 7.0;
          ctx.beginPath();
          ctx.moveTo(bx - px * tickLen, bz - pz * tickLen);
          ctx.lineTo(bx + px * tickLen, bz + pz * tickLen);
          ctx.stroke();
          ctx.restore();
        }}
        ctx.strokeStyle = sm.col;
        ctx.lineWidth = isEditingThis ? 3.2 : (sm.idx === 0 ? 2.5 : 2.0);
        ctx.beginPath();
        ctx.moveTo(bx - px * tickLen, bz - pz * tickLen);
        ctx.lineTo(bx + px * tickLen, bz + pz * tickLen);
        ctx.stroke();
        ctx.fillStyle = sm.col;
        ctx.fillText(sm.label, bx + px * (tickLen + 3), bz + pz * (tickLen + 3));
      }}
      if (editSectorsMode && sectorHoverWp !== null && DATA.track_wp_xyz[sectorHoverWp]) {{
        const hp0 = DATA.track_wp_xyz[sectorHoverWp];
        const hp1 = DATA.track_wp_xyz[(sectorHoverWp + 1) % N_WP] || hp0;
        const [hbx, hbz] = w2s(hp0[0], hp0[2]);
        const [hnx, hnz] = w2s(hp1[0], hp1[2]);
        let htx = hnx - hbx, htz = hnz - hbz;
        const htl = Math.hypot(htx, htz) || 1;
        htx /= htl; htz /= htl;
        const hpx = -htz, hpz = htx;
        const sm = secMeta[activeSectorBoundaryIdx] || secMeta[1];
        ctx.save();
        ctx.setLineDash([4, 3]);
        ctx.strokeStyle = sm.col;
        ctx.lineWidth = 2.0;
        ctx.beginPath();
        ctx.moveTo(hbx - hpx * 13, hbz - hpz * 13);
        ctx.lineTo(hbx + hpx * 13, hbz + hpz * 13);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = sm.col;
        ctx.beginPath();
        ctx.arc(hbx, hbz, 4, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillText(`${{sm.label}} -> WP ${{sectorHoverWp}}`, hbx + hpx * 16, hbz + hpz * 16);
        ctx.restore();
      }}
      ctx.restore();
    }}
  }}

  // Live full-circuit car marker
  if (circuitCarActive && circuitCarWpOverride !== null && DATA.track_wp_xyz && DATA.track_wp_xyz.length) {{
    const cp = carPoint(circuitCarWpOverride);
    const cpAhead = carPoint(circuitCarWpOverride + 1.0);
    const [cx, cz] = w2s(cp[0], cp[2]);
    const [ax, az] = w2s(cpAhead[0], cpAhead[2]);
    let hx = ax - cx, hz = az - cz;
    const hl = Math.hypot(hx, hz) || 1;
    hx /= hl; hz /= hl;
    const rx = -hz, rz = hx;
    ctx.save();
    ctx.fillStyle = "rgba(255,211,61,0.28)";
    ctx.beginPath(); ctx.arc(cx, cz, 10, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = "#ffd33d";
    ctx.strokeStyle = "#0b0e12";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(cx + hx * 8.5, cz + hz * 8.5);
    ctx.lineTo(cx - hx * 5.5 + rx * 5.0, cz - hz * 5.5 + rz * 5.0);
    ctx.lineTo(cx - hx * 5.5 - rx * 5.0, cz - hz * 5.5 - rz * 5.0);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  }}

  drawCompass(w);
}}

// Map Pan, Zoom, Click-to-Select, Camera/Activation Dragging & Flightpath Drawing
let draggingMap = false, dragAnchorIdx = -1, dragActivation = null, dragCamera = null, dragX = 0, dragY = 0, movedMap = false;

async function loadGroupOverlay(group, force = false) {{
  const key = String(group);
  if (!force && Object.prototype.hasOwnProperty.call(groupCams, key)) return groupCams[key];
  if (location.protocol === "file:") return [];
  const r = await fetch(`/api/group-cameras?group=${{group}}`);
  const data = await r.json();
  if (!r.ok) throw new Error(data.error || `Could not load Group ${{group}} cameras`);
  groupCams[key] = data.cams || [];
  return groupCams[key];
}}

function loadVisibleGroupOverlays(force = false) {{
  const visible = [];
  for (let group = 1; group <= 4; group++) {{
    if (document.getElementById(`chkG${{group}}`).checked) {{
      visible.push(loadGroupOverlay(group, force));
    }}
  }}
  Promise.all(visible).then(() => draw()).catch(err => {{
    document.getElementById("mapLegend").textContent = `Group overlay error: ${{err.message}}`;
  }});
}}

document.querySelectorAll(".overlay-bar input[id^='chkG']").forEach(chk => chk.addEventListener("change", () => {{
  const group = parseInt(chk.id.slice(-1), 10);
  if (chk.checked) {{
    loadGroupOverlay(group).then(() => draw()).catch(err => {{
      document.getElementById("mapLegend").textContent = `Group overlay error: ${{err.message}}`;
    }});
  }} else {{
    draw();
  }}
}}));

async function fetchGroundY(wx, wz, refY) {{
  if (location.protocol !== "file:") {{
    try {{
      const r = await fetch(`/api/ground?x=${{wx}}&z=${{wz}}&ref_y=${{refY}}`);
      if (r.ok) {{
        const d = await r.json();
        if (typeof d.y === "number") return d.y;
      }}
    }} catch (_e) {{}}
  }}
  const wp = nearestWp(wx, wz);
  return wpPoint(wp)[1];
}}

function updateMovRateLabel() {{
  const isChase = document.getElementById("ovChasePath").checked;
  const lbl = document.getElementById("ovMovRateLabel");
  if (lbl) lbl.textContent = isChase ? "MovementRate (× car speed)" : "MovementRate (m/s)";
}}

function syncCamFlightpath(c, historyLabel = null) {{
  if (!c.anchors || c.anchors.length < 2) {{
    c.ctrl_pts = [];
    queueOverride(c);
    if (historyLabel) commitHistory(historyLabel);
    updateSelectedMetrics(c);
    renderAnchorTable(c);
    renderList();
    draw();
    renderPeek();
    return;
  }}
  const hadPath = Boolean(c.ctrl_pts && c.ctrl_pts.length >= 2);
  c.ctrl_pts = interpolatePathJS(c.anchors, 4, 32);
  if (c.ctrl_pts.length >= 2) {{
    c.pos = [...c.ctrl_pts[0]];
    if (!hadPath && ((c.flags1 || 0) & 2) === 0) c.flags1 = (c.flags1 || 0) | 2;
    if (!c.mov_rate || c.mov_rate <= 0) c.mov_rate = (c.flags1 & 2) ? 0.20 : 2.5;
    c.type = "TrackingCam";
    document.getElementById("ovType").value = "TrackingCam";
    document.getElementById("ovChasePath").checked = Boolean((c.flags1 || 0) & 2);
    updateMovRateLabel();
    document.getElementById("ovMovRate").value = c.mov_rate;
    document.getElementById("ovDx").value = 0;
    document.getElementById("ovDy").value = 0;
    document.getElementById("ovDz").value = 0;
  }}
  queueOverride(c);
  if (historyLabel) commitHistory(historyLabel);
  updateSelectedMetrics(c);
  renderAnchorTable(c);
  renderList();
  draw();
  renderPeek();
}}

canvas.addEventListener("contextmenu", e => {{
  const c = cams[selectedIdx];
  if (!drawMode || !c || !c.anchors?.length) return;
  const rect = canvas.getBoundingClientRect();
  const sx = e.clientX - rect.left, sy = e.clientY - rect.top;
  for (let i = 0; i < c.anchors.length; i++) {{
    const [ax, az] = w2s(c.anchors[i][0], c.anchors[i][2]);
    if (Math.hypot(ax - sx, az - sy) < 10) {{
      e.preventDefault();
      c.anchors.splice(i, 1);
      selectedAnchorIdx = Math.min(selectedAnchorIdx, c.anchors.length - 1);
      syncCamFlightpath(c, "Delete flightpath point");
      return;
    }}
  }}
}});

canvas.addEventListener("mousedown", e => {{
  if (e.button !== 0) return;
  const rect = canvas.getBoundingClientRect();
  const sx = e.clientX - rect.left, sy = e.clientY - rect.top;
  const c = cams[selectedIdx];
  dragAnchorIdx = -1;
  dragActivation = null;
  dragCamera = null;
  if (!drawMode && !addCameraMode && !editSectorsMode) {{
    const [wx, wz] = s2w(sx, sy);
    if (c) {{
      const effPos = getCameraWorldPos(c);
      const [camSx, camSz] = w2s(effPos[0], effPos[2]);
      const camDist = Math.hypot(camSx - sx, camSz - sy);
      let bestAct = null;
      let bestActDist = Infinity;
      const points = getActivationPoints(c);
      for (let i = 0; i < points.length; i++) {{
        const point = points[i];
        const [px, pz] = w2s(point.act[0], point.act[2]);
        const distance = Math.hypot(px - sx, pz - sy);
        const radiusPx = point.rad * view.scale;
        if (distance < 9 && distance < bestActDist) {{
          bestActDist = distance;
          bestAct = {{ index: i, mode: "position", offsetX: 0, offsetZ: 0, moved: false }};
        }} else if (distance >= 9 && radiusPx >= 6 && Math.abs(distance - radiusPx) < 9 && Math.abs(distance - radiusPx) < bestActDist) {{
          bestActDist = Math.abs(distance - radiusPx);
          bestAct = e.shiftKey
            ? {{ index: i, mode: "radius", offsetX: 0, offsetZ: 0, moved: false }}
            : {{ index: i, mode: "position", offsetX: point.act[0] - wx, offsetZ: point.act[2] - wz, moved: false }};
        }}
      }}
      if (camDist < 9 && (!bestAct || camDist <= bestActDist)) {{
        const effStart = getCameraWorldPos(c);
        const hasKnownGround = typeof c._live_ground_y === "number";
        const startGroundY = hasKnownGround ? c._live_ground_y : (c.pos[1] - (c.dy_g ?? 0));
        const dragObj = {{
          heightAboveGround: effStart[1] - startGroundY,
          moved: false,
          groundBusy: false,
          pendingXZ: null,
        }};
        dragCamera = dragObj;
        if (!hasKnownGround) {{
          fetchGroundY(effStart[0], effStart[2], effStart[1] - (c.dy_g ?? 2.0)).then(gy => {{
            c._live_ground_y = gy;
            if (dragCamera === dragObj && !dragObj.moved) {{
              dragObj.heightAboveGround = effStart[1] - gy;
            }}
          }});
        }}
        return;
      }}
      if (bestAct) {{
        selectedActivationPointIdx = bestAct.index;
        dragActivation = bestAct;
        updateActivationPointInspector(c);
        updateSelectedMetrics(c);
        draw();
        renderPeek();
        return;
      }}
    }}
    const showAct = document.getElementById("chkAct")?.checked;
    const activeGroupVisible = document.getElementById(`chkG${{ACTIVE_GROUP}}`)?.checked;
    if (showAct && activeGroupVisible && !e.ctrlKey && !e.metaKey) {{
      let nearestCamDotDist = Infinity;
      for (const other of cams) {{
        const effPos = getCameraWorldPos(other);
        const [ox, oz] = w2s(effPos[0], effPos[2]);
        const dCam = Math.hypot(ox - sx, oz - sy);
        if (dCam < nearestCamDotDist) nearestCamDotDist = dCam;
      }}
      let bestOther = null;
      let bestOtherDist = Infinity;
      for (const other of cams) {{
        if (c && other.idx === c.idx) continue;
        const isDel = Boolean(overrides[other.name]?.delete);
        const isMulti = selectedIdxs.has(other.idx);
        const pts = getActivationPoints(other);
        for (let i = 0; i < pts.length; i++) {{
          const pt = pts[i];
          const isRisk = !isDel && Boolean(pt.swap_risk);
          if (!(view.scale > 0.25 || isMulti || isRisk)) continue;
          const [px, pz] = w2s(pt.act[0], pt.act[2]);
          const distance = Math.hypot(px - sx, pz - sy);
          const radiusPx = pt.rad * view.scale;
          const rimDist = Math.abs(distance - radiusPx);
          if (distance >= 9 && radiusPx >= 6 && rimDist < 9 && rimDist < bestOtherDist) {{
            bestOtherDist = rimDist;
            bestOther = {{ camIdx: other.idx, pointIdx: i, point: pt }};
          }}
        }}
      }}
      if (bestOther && !(nearestCamDotDist < 9 && nearestCamDotDist <= bestOtherDist)) {{
        selectCam(bestOther.camIdx, false, false, bestOther.pointIdx);
        dragActivation = {{
          index: bestOther.pointIdx,
          mode: e.shiftKey ? "radius" : "position",
          offsetX: e.shiftKey ? 0 : (bestOther.point.act[0] - wx),
          offsetZ: e.shiftKey ? 0 : (bestOther.point.act[2] - wz),
          moved: false,
        }};
        return;
      }}
    }}
  }}
  if (drawMode && c && c.anchors?.length) {{
    for (let i = 0; i < c.anchors.length; i++) {{
      const [ax, az] = w2s(c.anchors[i][0], c.anchors[i][2]);
      if (Math.hypot(ax - sx, az - sy) < 10) {{
        dragAnchorIdx = i;
        selectedAnchorIdx = i;
        renderAnchorTable(c);
        draw();
        return;
      }}
    }}
    // Check midpoint insert diamond
    for (let i = 0; i < c.anchors.length - 1; i++) {{
      const [p0x, p0z] = w2s(c.anchors[i][0], c.anchors[i][2]);
      const [p1x, p1z] = w2s(c.anchors[i+1][0], c.anchors[i+1][2]);
      if (Math.hypot(0.5*(p0x+p1x) - sx, 0.5*(p0z+p1z) - sy) < 9) {{
        const mid = [
          0.5*(c.anchors[i][0] + c.anchors[i+1][0]),
          0.5*(c.anchors[i][1] + c.anchors[i+1][1]),
          0.5*(c.anchors[i][2] + c.anchors[i+1][2]),
        ];
        c.anchors.splice(i + 1, 0, mid);
        dragAnchorIdx = i + 1;
        selectedAnchorIdx = i + 1;
        syncCamFlightpath(c, "Insert flightpath point");
        return;
      }}
    }}
  }}
  draggingMap = true; dragX = e.clientX; dragY = e.clientY; movedMap = false;
}});

async function applyLiveCameraGround(c, wx, wz, dragObj) {{
  dragObj.pendingXZ = [wx, wz];
  if (dragObj.groundBusy) return;
  dragObj.groundBusy = true;
  try {{
    while (dragObj.pendingXZ && dragCamera === dragObj) {{
      const [gx, gz] = dragObj.pendingXZ;
      dragObj.pendingXZ = null;
      const curEff = getCameraWorldPos(c);
      const gy = await fetchGroundY(gx, gz, curEff[1] - dragObj.heightAboveGround);
      if (dragCamera !== dragObj) break;
      c._live_ground_y = gy;
      const targetY = Number((gy + dragObj.heightAboveGround).toFixed(3));
      const latestEff = getCameraWorldPos(c);
      const yDelta = targetY - latestEff[1];
      if (Math.abs(yDelta) > 1e-4) {{
        if (c.anchors && c.anchors.length >= 2) {{
          for (const a of c.anchors) a[1] = Number((a[1] + yDelta).toFixed(3));
          c.ctrl_pts = interpolatePathJS(c.anchors, 4, 32);
          if (c.ctrl_pts.length >= 2) c.pos = [...c.ctrl_pts[0]];
        }} else {{
          document.getElementById("ovDy").value = (targetY - c.pos[1]).toFixed(2);
        }}
        if (document.getElementById("ovType").value === "StaticCam" || document.getElementById("chkFreeLook").checked) {{
          c.aim = [c.aim[0], Number((c.aim[1] + yDelta).toFixed(3)), c.aim[2]];
        }}
        queueOverride(c);
        updateSelectedMetrics(c);
        renderPeek();
        draw();
      }}
    }}
  }} finally {{
    dragObj.groundBusy = false;
  }}
}}

window.addEventListener("mouseup", async e => {{
  if (dragCamera) {{
    const c = cams[selectedIdx];
    const dragObj = dragCamera;
    const wasMoved = dragObj.moved;
    const hGround = dragObj.heightAboveGround;
    dragCamera = null;
    draggingMap = false;
    if (c && wasMoved) {{
      const effPos = getCameraWorldPos(c);
      const gy = await fetchGroundY(effPos[0], effPos[2], effPos[1] - hGround);
      c._live_ground_y = gy;
      const targetY = Number((gy + hGround).toFixed(3));
      const yDelta = targetY - effPos[1];
      if (c.anchors && c.anchors.length >= 2) {{
        for (const a of c.anchors) a[1] = Number((a[1] + yDelta).toFixed(3));
        c.ctrl_pts = interpolatePathJS(c.anchors, 4, 32);
        if (c.ctrl_pts.length >= 2) c.pos = [...c.ctrl_pts[0]];
      }} else {{
        document.getElementById("ovDy").value = (targetY - c.pos[1]).toFixed(2);
      }}
      if (document.getElementById("ovType").value === "StaticCam" || document.getElementById("chkFreeLook").checked) {{
        c.aim = [c.aim[0], Number((c.aim[1] + yDelta).toFixed(3)), c.aim[2]];
      }}
      queueOverride(c);
      commitHistory("Move camera");
      updateSelectedMetrics(c);
      renderAnchorTable(c);
      renderList();
      draw();
      renderPeek();
      scheduleGmtMeshRefresh(getCameraWorldPos(c), `${{c.name}}_drag`);
    }}
    return;
  }}
  if (dragActivation) {{
    const c = cams[selectedIdx];
    if (c && dragActivation.moved) {{
      queueOverride(c);
      commitHistory(dragActivation.mode === "position" ? "Move activation point" : "Resize activation radius");
      updateSelectedMetrics(c);
      renderList();
      document.getElementById("selSub").textContent = `${{c.type}} · km ${{c.km.toFixed(3)}} · ${{c.tier}} · Group ${{ACTIVE_GROUP}}`;
    }}
    dragActivation = null;
    draggingMap = false;
    return;
  }}
  if (dragAnchorIdx >= 0) {{
    const c = cams[selectedIdx];
    const pt = c.anchors[dragAnchorIdx];
    const hOff = parseFloat(document.getElementById("fpHeightOff").value) || 2.0;
    const gy = await fetchGroundY(pt[0], pt[2], pt[1] - hOff);
    pt[1] = Number((gy + hOff).toFixed(3));
    dragAnchorIdx = -1;
    syncCamFlightpath(c, "Move flightpath point");
    return;
  }}
  if (editSectorsMode && draggingMap && !movedMap) {{
    const rect = canvas.getBoundingClientRect();
    const [wx, wz] = s2w(e.clientX - rect.left, e.clientY - rect.top);
    const snapped = findClosestValidSectorWp(wx, wz, activeSectorBoundaryIdx, getSectorBoundariesWp());
    if (snapped !== null) {{
      const bLabels = ["S/F", "S2", "S3"];
      setTimingSectorBoundary(activeSectorBoundaryIdx, snapped, `Move ${{bLabels[activeSectorBoundaryIdx] || "sector"}} boundary`);
    }}
    draggingMap = false;
    return;
  }}
  if (addCameraMode && draggingMap && !movedMap) {{
    const rect = canvas.getBoundingClientRect();
    const [wx, wz] = s2w(e.clientX - rect.left, e.clientY - rect.top);
    toggleAddCameraMode(false);
    await createCameraAt(wx, wz);
    draggingMap = false;
    return;
  }}
  if (draggingMap && !movedMap) {{
    const rect = canvas.getBoundingClientRect();
    const sx = e.clientX - rect.left, sy = e.clientY - rect.top;
    const [wx, wz] = s2w(sx, sy);
    if (drawMode && cams[selectedIdx]) {{
      const c = cams[selectedIdx];
      const refY = c.anchors?.length ? c.anchors[c.anchors.length - 1][1] : getCameraWorldPos(c)[1];
      const hOff = parseFloat(document.getElementById("fpHeightOff").value) || 2.0;
      const gy = await fetchGroundY(wx, wz, refY - hOff);
      c.anchors = c.anchors || [];
      c.anchors.push([Number(wx.toFixed(2)), Number((gy + hOff).toFixed(2)), Number(wz.toFixed(2))]);
      selectedAnchorIdx = c.anchors.length - 1;
      syncCamFlightpath(c, "Add flightpath point");
    }} else {{
      let best = -1, bestD = 1e9;
      for (const c of cams) {{
        const eff = getCameraWorldPos(c);
        const d = Math.hypot(eff[0] - wx, eff[2] - wz);
        if (d < bestD) {{ bestD = d; best = c.idx; }}
      }}
      if (best >= 0 && bestD * view.scale < 25) handleCamClick(best, e, false);
    }}
  }}
  draggingMap = false;
}});

window.addEventListener("mousemove", e => {{
  if (dragCamera && cams[selectedIdx]) {{
    const rect = canvas.getBoundingClientRect();
    const [wx, wz] = s2w(e.clientX - rect.left, e.clientY - rect.top);
    const c = cams[selectedIdx];
    const prevEff = getCameraWorldPos(c);
    const dxDelta = wx - prevEff[0];
    const dzDelta = wz - prevEff[2];
    if (Math.hypot(dxDelta, dzDelta) > 1e-3) dragCamera.moved = true;
    if (c.anchors && c.anchors.length >= 2) {{
      for (const a of c.anchors) {{
        a[0] = Number((a[0] + dxDelta).toFixed(3));
        a[2] = Number((a[2] + dzDelta).toFixed(3));
      }}
      c.ctrl_pts = interpolatePathJS(c.anchors, 4, 32);
      if (c.ctrl_pts.length >= 2) c.pos = [...c.ctrl_pts[0]];
      document.getElementById("ovDx").value = 0;
      document.getElementById("ovDz").value = 0;
    }} else {{
      document.getElementById("ovDx").value = (wx - c.pos[0]).toFixed(2);
      document.getElementById("ovDz").value = (wz - c.pos[2]).toFixed(2);
    }}
    if (document.getElementById("ovType").value === "StaticCam" || document.getElementById("chkFreeLook").checked) {{
      c.aim = [Number((c.aim[0] + dxDelta).toFixed(3)), c.aim[1], Number((c.aim[2] + dzDelta).toFixed(3))];
    }}
    queueOverride(c);
    updateSelectedMetrics(c);
    draw();
    renderPeek();
    applyLiveCameraGround(c, wx, wz, dragCamera);
    scheduleGmtMeshRefresh(getCameraWorldPos(c), `${{c.name}}_drag`);
    return;
  }}
  if (dragActivation && cams[selectedIdx]) {{
    const rect = canvas.getBoundingClientRect();
    const [wx, wz] = s2w(e.clientX - rect.left, e.clientY - rect.top);
    const c = cams[selectedIdx];
    const point = getActivationPoints(c)[dragActivation.index];
    if (dragActivation.mode === "position") {{
      const prevWp = point.act_wp;
      moveActivationPoint(point, wx + (dragActivation.offsetX || 0), wz + (dragActivation.offsetZ || 0));
      if (point.act_wp !== prevWp) dragActivation.moved = true;
      updateActivationSegments();
      syncPrimaryActivationPoint(c);
      updateActivationPointInspector(c);
      queueOverride(c);
    }} else {{
      const nextRad = Math.max(0.1, Number((Math.hypot(wx - point.act[0], wz - point.act[2])).toFixed(2)));
      if (Math.abs(nextRad - point.rad) > 1e-6) dragActivation.moved = true;
      point.rad = nextRad;
      syncPrimaryActivationPoint(c);
      updateSwapRisk();
      updateActivationPointInspector(c);
      queueOverride(c);
    }}
    updateSelectedMetrics(c);
    draw();
    renderPeek();
    return;
  }}
  if (dragAnchorIdx >= 0 && cams[selectedIdx]) {{
    const rect = canvas.getBoundingClientRect();
    const [wx, wz] = s2w(e.clientX - rect.left, e.clientY - rect.top);
    cams[selectedIdx].anchors[dragAnchorIdx][0] = Number(wx.toFixed(2));
    cams[selectedIdx].anchors[dragAnchorIdx][2] = Number(wz.toFixed(2));
    syncCamFlightpath(cams[selectedIdx]);
    return;
  }}
  if (!draggingMap) {{
    if (editSectorsMode && e.target === canvas && DATA.loaded && DATA.track_wp_xyz?.length) {{
      const rect = canvas.getBoundingClientRect();
      const [wx, wz] = s2w(e.clientX - rect.left, e.clientY - rect.top);
      const nextWp = findClosestValidSectorWp(wx, wz, activeSectorBoundaryIdx, getSectorBoundariesWp());
      if (nextWp !== sectorHoverWp) {{
        sectorHoverWp = nextWp;
        draw();
      }}
    }}
    return;
  }}
  const dx = e.clientX - dragX, dy = e.clientY - dragY;
  if (Math.hypot(dx, dy) > 3) movedMap = true;
  dragX = e.clientX; dragY = e.clientY;
  view.cx -= dx / view.scale;
  view.cz += dy / view.scale;
  draw();
}});

canvas.addEventListener("wheel", e => {{
  e.preventDefault();
  const rect = canvas.getBoundingClientRect();
  const mx = e.clientX - rect.left, my = e.clientY - rect.top;
  const [wx, wz] = s2w(mx, my);
  const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
  view.scale = Math.max(0.015, Math.min(25, view.scale * factor));
  view.cx = wx - (mx - canvas.width * 0.5) / view.scale;
  view.cz = wz + (my - canvas.height * 0.5) / view.scale;
  draw();
}}, {{ passive: false }});

// ======================== WEBGL 3D GMT PEEK & WASD/Q/E EDITOR ========================
const peekWrap = document.getElementById("peekContainer");
const glCanvas = document.getElementById("glPeek");
const gl = glCanvas.getContext("webgl", {{ antialias: true }});
let glProg = null, locPos = -1, locCol = -1, locMvp = null, locAlpha = null;
let locEye = null, locFogColor = null, locFogStart = null, locFogEnd = null;
let gmtBuf = null, gmtOpaqueVerts = 0, fenceBuf = null, gmtFenceVerts = 0, treeBuf = null, gmtTreeVerts = 0, dynBuf = null;
let currentMeshRadius = 1400.0;
const MESH_QUALITY_RADII = {{ low: 750, med: 1100, high: 1400 }};
const MESH_QUALITY_KEY = "rf2cam_mesh_quality";
function getMeshQuality() {{
  const el = document.getElementById("meshQuality");
  const stored = (typeof localStorage !== "undefined" && localStorage.getItem(MESH_QUALITY_KEY)) || "high";
  const q = (el ? el.value : stored).toLowerCase();
  return MESH_QUALITY_RADII[q] ? q : "high";
}}
function parseMeshPayload(ab) {{
  const dv = new DataView(ab);
  const opaqueCnt = dv.getUint32(4, true);
  const fenceCnt = dv.getUint32(8, true);
  const treeCnt = dv.getUint32(12, true);
  const bytes = new Uint8Array(ab, 16);
  return {{ opaqueCnt, fenceCnt, treeCnt, bytes }};
}}
const meshCache = new Map();
const MAX_MESH_CACHE = 64;
const CIRCUIT_BASE_SPEED_MPS = 45.0;
let playTimer = null;
let circuitPlaying = false;
let circuitLapFrac = 0.0;
let circuitCarActive = false;
let circuitCarWpOverride = null;
let circuitCamFracOverride = null;
let selectingFromCircuitPlayback = false;
let activeMeshReqSeq = 0;
const meshPrefetchInFlight = new Set();

let editSectorsMode = false;
let activeSectorBoundaryIdx = 1;
let sectorHoverWp = null;

function getSectorBoundariesWp(secInfo = getTimingSectors()) {{
  if (secInfo && Array.isArray(secInfo.boundaries_wp) && secInfo.boundaries_wp.length === 3 && N_WP > 0) {{
    return secInfo.boundaries_wp.map(v => ((Math.round(Number(v) || 0) % N_WP) + N_WP) % N_WP);
  }}
  if (secInfo && Array.isArray(secInfo.sectors) && secInfo.sectors.length === 3 && N_WP > 0) {{
    return secInfo.sectors.map(s => ((Math.round(Number(s.start_wp) || 0) % N_WP) + N_WP) % N_WP);
  }}
  return [0, 0, 0];
}}

function buildTimingSectorsFromBoundaries(boundariesWp, source = "custom") {{
  const totalLen = Math.max(1e-3, DATA.track_len_exact_m || DATA.track_len_m || 0);
  if (!N_WP || !DATA.track_s || DATA.track_s.length < 3 || !Array.isArray(boundariesWp) || boundariesWp.length !== 3) {{
    return getTimingSectors();
  }}
  const sfWp = ((Math.round(boundariesWp[0]) % N_WP) + N_WP) % N_WP;
  const s2Wp = ((Math.round(boundariesWp[1]) % N_WP) + N_WP) % N_WP;
  const s3Wp = ((Math.round(boundariesWp[2]) % N_WP) + N_WP) % N_WP;
  const sfS = Number(DATA.track_s[sfWp]) || 0;
  let d2 = (((Number(DATA.track_s[s2Wp]) || 0) - sfS) % totalLen + totalLen) % totalLen;
  let d3 = (((Number(DATA.track_s[s3Wp]) || 0) - sfS) % totalLen + totalLen) % totalLen;
  if (d2 <= 0) d2 = totalLen / 3.0;
  if (d3 <= d2) d3 = (2.0 * totalLen) / 3.0;
  const edges = [
    [1, "S1", sfWp, s2Wp, 0.0, d2],
    [2, "S2", s2Wp, s3Wp, d2, d3],
    [3, "S3", s3Wp, sfWp, d3, totalLen],
  ];
  const sectors = edges.map(([id, label, w0, w1, m0, m1]) => {{
    const segLen = Math.max(0.0, m1 - m0);
    return {{
      id,
      label,
      start_wp: w0,
      end_wp: w1,
      start_lap_m: Number(m0.toFixed(3)),
      end_lap_m: Number(m1.toFixed(3)),
      len_m: Number(segLen.toFixed(3)),
      frac: Number((segLen / totalLen).toFixed(6)),
    }};
  }});
  return {{
    source,
    sf_wp: sfWp,
    boundaries_wp: [sfWp, s2Wp, s3Wp],
    sectors,
  }};
}}

function findClosestValidSectorWp(wx, wz, boundaryIdx, curBoundaries = getSectorBoundariesWp()) {{
  if (!DATA.track_wp_xyz || !DATA.track_wp_xyz.length || !DATA.track_s || DATA.track_s.length < 3 || !N_WP) {{
    return null;
  }}
  const totalLen = Math.max(1e-3, DATA.track_len_exact_m || DATA.track_len_m || 0);
  const minSecM = Math.min(10.0, totalLen * 0.05);
  const base = curBoundaries.map(v => ((Math.round(Number(v) || 0) % N_WP) + N_WP) % N_WP);
  let bestWp = null;
  let bestDist2 = Infinity;
  for (let i = 0; i < N_WP; i++) {{
    const cand = [...base];
    cand[boundaryIdx] = i;
    if (cand[0] === cand[1] || cand[1] === cand[2] || cand[0] === cand[2]) continue;
    const sfS = Number(DATA.track_s[cand[0]]) || 0;
    const d2 = (((Number(DATA.track_s[cand[1]]) || 0) - sfS) % totalLen + totalLen) % totalLen;
    const d3 = (((Number(DATA.track_s[cand[2]]) || 0) - sfS) % totalLen + totalLen) % totalLen;
    if (d2 < minSecM || (d3 - d2) < minSecM || (totalLen - d3) < minSecM) continue;
    const p = DATA.track_wp_xyz[i];
    if (!p) continue;
    const ddx = p[0] - wx;
    const ddz = p[2] - wz;
    const dist2 = ddx * ddx + ddz * ddz;
    if (dist2 < bestDist2) {{
      bestDist2 = dist2;
      bestWp = i;
    }}
  }}
  return bestWp;
}}

function updateSectorEditBarUI() {{
  const bar = document.getElementById("sectorEditBar");
  const btn = document.getElementById("btnEditSectors");
  if (btn) btn.classList.toggle("active", editSectorsMode);
  if (bar) bar.classList.toggle("open", editSectorsMode);
  document.querySelectorAll(".sec-boundary-btn").forEach(b => {{
    b.classList.toggle("active", parseInt(b.dataset.secIdx, 10) === activeSectorBoundaryIdx);
  }});
  const names = ["S/F (Lap Start)", "S2 (Split 1)", "S3 (Split 2)"];
  const hint = document.getElementById("sectorEditHint");
  if (hint) {{
    const secInfo = getTimingSectors();
    const bWp = getSectorBoundariesWp(secInfo)[activeSectorBoundaryIdx] ?? 0;
    hint.textContent = `Click track map to snap ${{names[activeSectorBoundaryIdx] || "boundary"}} (WP ${{bWp}})`;
  }}
  const writeBtn = document.getElementById("btnWriteAiwSectors");
  if (writeBtn) writeBtn.style.display = location.protocol === "file:" ? "none" : "";
  const resetBtn = document.getElementById("btnResetSectors");
  if (resetBtn) resetBtn.disabled = !Boolean(DATA.aiw_sectors && Array.isArray(DATA.aiw_sectors.sectors) && DATA.aiw_sectors.sectors.length === 3);
}}

function setTimingSectorBoundary(boundaryIdx, wpIdx, historyLabel = null) {{
  if (!DATA.loaded || !DATA.track_s || DATA.track_s.length < 3 || !N_WP) return false;
  const next = getSectorBoundariesWp();
  const normWp = ((Math.round(wpIdx) % N_WP) + N_WP) % N_WP;
  next[boundaryIdx] = normWp;
  const totalLen = Math.max(1e-3, DATA.track_len_exact_m || DATA.track_len_m || 0);
  const minSecM = Math.min(10.0, totalLen * 0.05);
  if (next[0] === next[1] || next[1] === next[2] || next[0] === next[2]) return false;
  const sfS = Number(DATA.track_s[next[0]]) || 0;
  const d2 = (((Number(DATA.track_s[next[1]]) || 0) - sfS) % totalLen + totalLen) % totalLen;
  const d3 = (((Number(DATA.track_s[next[2]]) || 0) - sfS) % totalLen + totalLen) % totalLen;
  if (d2 < minSecM || (d3 - d2) < minSecM || (totalLen - d3) < minSecM) return false;

  DATA.sectors = buildTimingSectorsFromBoundaries(next, "custom");
  renderCircuitSectorBar();
  const curSt = getCircuitStateAtFrac(circuitLapFrac);
  updateCircuitBarVisuals(curSt, resolveCircuitActiveCamera(curSt.carPos));
  updateSectorEditBarUI();
  if (historyLabel) commitHistory(historyLabel);
  else updateHistoryUI();
  draw();
  renderPeek();
  return true;
}}

function resetTimingSectorsToAiw() {{
  if (!DATA.aiw_sectors || !Array.isArray(DATA.aiw_sectors.sectors) || DATA.aiw_sectors.sectors.length !== 3) return;
  DATA.sectors = JSON.parse(JSON.stringify(DATA.aiw_sectors));
  renderCircuitSectorBar();
  const curSt = getCircuitStateAtFrac(circuitLapFrac);
  updateCircuitBarVisuals(curSt, resolveCircuitActiveCamera(curSt.carPos));
  updateSectorEditBarUI();
  commitHistory("Reset timing sectors");
  draw();
  renderPeek();
}}

function setEditSectorsMode(on) {{
  editSectorsMode = Boolean(on) && Boolean(DATA.loaded);
  if (editSectorsMode) {{
    if (drawMode) setDrawMode(false);
    if (addCameraMode) toggleAddCameraMode(false);
  }} else {{
    sectorHoverWp = null;
  }}
  canvas.classList.toggle("edit-sectors-mode", editSectorsMode);
  updateSectorEditBarUI();
  document.getElementById("mapLegend").textContent = editSectorsMode
    ? "Click near the track centerline to snap the selected timing sector boundary · Esc or Done to exit"
    : "Wheel: Zoom · Drag: Pan · Drag Selected Cam/Act Pt · Click/Ctrl+Click: Select (Multi) · Green=Crowd · Purple=StaticCam · Blue=Flightpath · Teal=Helicam · Cyan=Tracking · Pulsing Red=Swap Risk";
  draw();
}}

async function writeAiwSectors() {{
  if (!DATA.loaded || location.protocol === "file:") return;
  const secInfo = getTimingSectors();
  const b = getSectorBoundariesWp(secInfo);
  const summary = (secInfo.sectors || []).map(s => `${{s.label}}=${{(Number(s.len_m) / 1000).toFixed(3)}}km`).join(" · ");
  const aiwLabel = DATA.aiw_path || "track .AIW";
  if (!confirm(`Write timing sectors to:\n${{aiwLabel}}\nand matching xsector GMT files in the track GMT folder.\n\n${{summary}}\n\n.bak backups will be created if not already present.`)) {{
    return;
  }}
  const statusEl = document.getElementById("ovCount");
  statusEl.textContent = "Writing timing sectors to .AIW & xsector GMTs...";
  try {{
    const r = await fetch("/api/write-aiw-sectors", {{
      method: "POST",
      headers: {{ "Content-Type": "application/json" }},
      body: JSON.stringify({{ boundaries_wp: b }}),
    }});
    const res = await r.json();
    if (!r.ok || !res.ok) {{
      statusEl.innerHTML = `<span style="color:#f85149;">Write .AIW error: ${{res.error || r.status}}</span>`;
      return;
    }}
    DATA.sectors = res.sectors;
    DATA.aiw_sectors = res.aiw_sectors || res.sectors;
    renderCircuitSectorBar();
    updateSectorEditBarUI();
    syncActiveHistorySnapshot();
    updateHistoryUI();
    const masNote = res.source_kind === "mas" ? " (extracted cache .AIW/GMT updated; repack .MAS if distributing)" : "";
    const gmtNames = (res.gmt_updated || []).map(g => g.filename || g.object).filter(Boolean);
    const gmtNote = gmtNames.length
      ? ` + ${{gmtNames.length}} GMT(s): ${{gmtNames.join(", ")}}`
      : " (no matching xsector GMTs found)";
    const warnNote = (res.gmt_warnings && res.gmt_warnings.length)
      ? ` · <span style="color:#d29922;">GMT warnings: ${{res.gmt_warnings.join("; ")}}</span>`
      : "";
    statusEl.innerHTML = `<span style="color:#3fb950;">Saved timing sectors to .AIW${{gmtNote}}${{masNote}}: ${{res.aiw_path}}</span>${{warnNote}}`;
  }} catch (err) {{
    statusEl.innerHTML = `<span style="color:#f85149;">Write .AIW error: ${{err}}</span>`;
  }}
}}

function getTimingSectors() {{
  const totalLen = DATA.track_len_exact_m || DATA.track_len_m || 0;
  if (DATA.sectors && Array.isArray(DATA.sectors.sectors) && DATA.sectors.sectors.length === 3) {{
    return DATA.sectors;
  }}
  if (totalLen <= 0 || !N_WP) {{
    return {{ source: "fallback", sf_wp: 0, boundaries_wp: [0, 0, 0], sectors: [] }};
  }}
  const s1End = totalLen / 3.0;
  const s2End = (2.0 * totalLen) / 3.0;
  const s2Wp = DATA.track_s && DATA.track_s.length ? nearestWpAtS(s1End) : Math.floor(N_WP / 3);
  const s3Wp = DATA.track_s && DATA.track_s.length ? nearestWpAtS(s2End) : Math.floor((2 * N_WP) / 3);
  return {{
    source: "fallback",
    sf_wp: 0,
    boundaries_wp: [0, s2Wp, s3Wp],
    sectors: [
      {{ id: 1, label: "S1", start_wp: 0, end_wp: s2Wp, start_lap_m: 0, end_lap_m: s1End, len_m: s1End, frac: 1 / 3 }},
      {{ id: 2, label: "S2", start_wp: s2Wp, end_wp: s3Wp, start_lap_m: s1End, end_lap_m: s2End, len_m: s2End - s1End, frac: 1 / 3 }},
      {{ id: 3, label: "S3", start_wp: s3Wp, end_wp: 0, start_lap_m: s2End, end_lap_m: totalLen, len_m: totalLen - s2End, frac: 1 / 3 }},
    ],
  }};
}}

function renderCircuitSectorBar() {{
  const secHost = document.getElementById("lapScrubSectors");
  const playBtn = document.getElementById("btnLapPlay");
  const resetBtn = document.getElementById("btnLapReset");
  const scrubEl = document.getElementById("lapScrub");
  const canPlay = Boolean(DATA.loaded && DATA.track_s && DATA.track_s.length);
  if (playBtn) playBtn.disabled = !canPlay;
  if (resetBtn) resetBtn.disabled = !canPlay;
  if (scrubEl) scrubEl.disabled = !canPlay;
  if (!secHost) return;
  const secInfo = getTimingSectors();
  if (!canPlay || !secInfo.sectors.length) {{
    secHost.innerHTML = `<div class="cp-sec cp-s1" style="flex:1 0 0%;border-right:none;color:#8b949e;">No Track Loaded</div>`;
    return;
  }}
  secHost.innerHTML = secInfo.sectors.map((sec, idx) => {{
    const lenKm = (Number(sec.len_m) / 1000).toFixed(2);
    return `<div class="cp-sec cp-s${{idx + 1}}" data-sector-id="${{sec.id}}" style="flex:${{Math.max(1, Number(sec.len_m) || 1)}} 0 0%;" title="${{sec.label}}: ${{lenKm}} km (${{Math.round(Number(sec.start_lap_m) || 0)}}m - ${{Math.round(Number(sec.end_lap_m) || 0)}}m)">${{sec.label}} · ${{lenKm}}km</div>`;
  }}).join("");
}}

function wpFloatAtS(targetS) {{
  if (!DATA.track_s || !DATA.track_s.length || !N_WP) return 0;
  const n = DATA.track_s.length;
  const totalLen = DATA.track_len_exact_m || DATA.track_len_m || 1;
  const target = ((targetS % totalLen) + totalLen) % totalLen;
  let lo = 0, hi = n;
  while (lo < hi) {{
    const mid = (lo + hi) >> 1;
    if (DATA.track_s[mid] <= target) lo = mid + 1;
    else hi = mid;
  }}
  const i0 = (lo - 1 + n) % n;
  const i1 = (i0 + 1) % n;
  const s0 = DATA.track_s[i0];
  const s1 = i1 === 0 ? totalLen : DATA.track_s[i1];
  const span = Math.max(1e-4, i1 === 0 ? (totalLen - s0) : (s1 - s0));
  let delta = target - s0;
  if (i1 === 0 && target < s0) delta = (totalLen - s0) + target;
  const frac = Math.max(0, Math.min(1, delta / span));
  return (i0 + frac) % n;
}}

function getCircuitStateAtFrac(rawFrac) {{
  const totalLen = Math.max(1e-3, DATA.track_len_exact_m || DATA.track_len_m || 1);
  const lapFrac = Math.max(0, Math.min(0.999999, Number(rawFrac) || 0));
  const lapDistM = lapFrac * totalLen;
  const secInfo = getTimingSectors();
  const sfWp = ((Number(secInfo.sf_wp) || 0) % Math.max(1, N_WP) + Math.max(1, N_WP)) % Math.max(1, N_WP);
  const sfOffsetS = (DATA.track_s && DATA.track_s.length) ? (DATA.track_s[sfWp] || 0) : 0;
  const trackS = (sfOffsetS + lapDistM) % totalLen;
  const wpFloat = wpFloatAtS(trackS);
  const carPos = wpPoint(wpFloat);
  let sector = secInfo.sectors[0] || {{ id: 1, label: "S1", start_lap_m: 0, end_lap_m: totalLen, len_m: totalLen }};
  for (const sec of secInfo.sectors) {{
    if (lapDistM >= (sec.start_lap_m - 1e-4)) sector = sec;
  }}
  return {{ lapFrac, lapDistM, totalLen, trackS, wpFloat, carPos, sector }};
}}

function getSortedNonDeletedAnchors() {{
  if (!DATA.track_s || !DATA.track_s.length) return [];
  const anchors = [];
  for (const c of cams) {{
    if (overrides[c.name]?.delete) continue;
    const pts = getActivationPoints(c);
    for (let pointIdx = 0; pointIdx < pts.length; pointIdx++) {{
      const point = pts[pointIdx];
      const wp = ((Math.round(point.act_wp) % N_WP) + N_WP) % N_WP;
      anchors.push({{
        c,
        point,
        pointIdx,
        wp,
        s: DATA.track_s[wp] || 0,
        rad: Number(point.rad) > 0 ? Number(point.rad) : 14.0,
      }});
    }}
  }}
  anchors.sort((a, b) => a.s - b.s || a.c.idx - b.c.idx || a.pointIdx - b.pointIdx);
  return anchors;
}}

function resolveCircuitActiveCamera(carPos) {{
  if (!cams.length || !carPos) return null;
  let best = null;
  let bestScore = Infinity;
  let curScore = Infinity;
  let curEntry = null;
  for (const c of cams) {{
    if (overrides[c.name]?.delete) continue;
    const pts = getActivationPoints(c);
    for (let pointIdx = 0; pointIdx < pts.length; pointIdx++) {{
      const point = pts[pointIdx];
      const rad = Number(point.rad) > 0 ? Number(point.rad) : 14.0;
      const act = point.act || c.act || [0, 0, 0];
      const score = Math.hypot(carPos[0] - act[0], carPos[1] - act[1], carPos[2] - act[2]) - rad;
      const isCur = c.idx === selectedIdx && pointIdx === selectedActivationPointIdx;
      if (isCur) {{
        curScore = score;
        curEntry = {{ camIdx: c.idx, pointIdx, cam: c, point, score }};
      }}
      if (score < bestScore - 1e-9) {{
        bestScore = score;
        best = {{ camIdx: c.idx, pointIdx, cam: c, point, score }};
      }}
    }}
  }}
  if (curEntry && curScore <= bestScore + 1e-9) return curEntry;
  return best;
}}

function getContiguousCameraSegment(cam, pointIdx = 0) {{
  const pts = cam ? getActivationPoints(cam) : [];
  const ap = pts[pointIdx] || pts[0] || {{}};
  const fallback = {{ segS: ap.seg_s ?? cam?.seg_s ?? 0, segE: ap.seg_e ?? cam?.seg_e ?? 0 }};
  if (!cam) return fallback;
  const anchors = getSortedNonDeletedAnchors();
  const L = anchors.length;
  if (!L) return fallback;
  const posIdx = anchors.findIndex(a => a.c.idx === cam.idx && a.pointIdx === pointIdx);
  if (posIdx < 0) return fallback;
  let lo = posIdx;
  let steps = 0;
  while (steps < L - 1) {{
    const prev = (lo - 1 + L) % L;
    if (prev === posIdx || anchors[prev].c.idx !== cam.idx) break;
    lo = prev;
    steps += 1;
  }}
  let hi = posIdx;
  while (steps < L - 1) {{
    const next = (hi + 1) % L;
    if (next === lo || anchors[next].c.idx !== cam.idx) break;
    hi = next;
    steps += 1;
  }}
  const loPt = getActivationPoints(anchors[lo].c)[anchors[lo].pointIdx];
  const hiPt = getActivationPoints(anchors[hi].c)[anchors[hi].pointIdx];
  return {{
    segS: loPt?.seg_s ?? fallback.segS,
    segE: hiPt?.seg_e ?? fallback.segE,
  }};
}}

function prefetchNextCameraMesh(activeCamIdx, activePointIdx) {{
  if (location.protocol === "file:") return;
  const anchors = getSortedNonDeletedAnchors();
  if (anchors.length < 2) return;
  const posIdx = anchors.findIndex(a => a.c.idx === activeCamIdx && a.pointIdx === activePointIdx);
  if (posIdx < 0) return;
  for (let offset = 1; offset < anchors.length; offset++) {{
    const nextCam = anchors[(posIdx + offset) % anchors.length].c;
    if (nextCam.idx !== activeCamIdx) {{
      prefetchGmtMeshForCam(nextCam);
      break;
    }}
  }}
}}

async function prefetchGmtMeshForCam(c) {{
  if (!c || location.protocol === "file:") return;
  const useTrees = document.getElementById("chkTrees").checked ? 1 : 0;
  const useProps = document.getElementById("chkProps")?.checked ? 1 : 0;
  const usePeople = document.getElementById("chkPeople")?.checked ? 1 : 0;
  const quality = getMeshQuality();
  const fullKey = `${{c.name}}_t${{useTrees}}_p${{useProps}}_c${{usePeople}}_q${{quality}}`;
  if (meshCache.has(fullKey) || meshPrefetchInFlight.has(fullKey)) return;
  meshPrefetchInFlight.add(fullKey);
  try {{
    const pos = getCameraWorldPos(c);
    const baseR = MESH_QUALITY_RADII[quality] || 1400;
    const meshR = (c.dy_r || 0) > 14 ? Math.min(1600, baseR + 120) : baseR;
    const url = `/api/mesh?x=${{pos[0]}}&y=${{pos[1]}}&z=${{pos[2]}}&r=${{meshR}}&trees=${{useTrees}}&props=${{useProps}}&crowds=${{usePeople}}&quality=${{quality}}`;
    const resp = await fetch(url);
    if (!resp.ok) return;
    const ab = await resp.arrayBuffer();
    const entry = parseMeshPayload(ab);
    entry.radius = meshR;
    if (meshCache.size >= MAX_MESH_CACHE) meshCache.delete(meshCache.keys().next().value);
    meshCache.set(fullKey, entry);
  }} catch (_err) {{
  }} finally {{
    meshPrefetchInFlight.delete(fullKey);
  }}
}}

function stopPerCamPlay() {{
  if (playTimer) {{
    clearInterval(playTimer);
    playTimer = null;
  }}
  const btn = document.getElementById("btnPlay");
  if (btn) btn.textContent = "Play";
}}

function stopCircuitPlayback() {{
  circuitPlaying = false;
  const btn = document.getElementById("btnLapPlay");
  if (btn) btn.textContent = "Play Lap";
}}

function updateCircuitBarVisuals(state, win = null) {{
  const pct = (state.lapFrac * 100).toFixed(2) + "%";
  const scrubEl = document.getElementById("lapScrub");
  const fillEl = document.getElementById("lapScrubFill");
  const thumbEl = document.getElementById("lapScrubThumb");
  const hudEl = document.getElementById("lapHud");
  if (scrubEl) scrubEl.value = String(Math.round(state.lapFrac * 1000));
  if (fillEl) fillEl.style.width = pct;
  if (thumbEl) thumbEl.style.left = pct;
  if (hudEl) {{
    if (!DATA.loaded || !DATA.track_s?.length) {{
      hudEl.textContent = "Load a track to enable lap playback";
    }} else {{
      const distKm = (state.lapDistM / 1000).toFixed(2);
      const totalKm = (state.totalLen / 1000).toFixed(2);
      const camLabel = win?.cam ? ` · ${{win.cam.name}} (${{win.cam.type === "StaticCam" ? "Static" : (win.cam.tier === "helicam" ? "Heli" : "Track")}})` : (cams.length ? "" : " · No cameras");
      hudEl.textContent = `${{state.sector.label}} · ${{distKm}} / ${{totalKm}} km${{camLabel}}`;
    }}
  }}
}}

function applyCircuitLapPosition(rawFrac, {{ wrap = false, now = performance.now(), followCamera = true }} = {{}}) {{
  if (!DATA.loaded || !DATA.track_s || !DATA.track_s.length) return false;
  const f = wrap ? (((Number(rawFrac) || 0) % 1.0) + 1.0) % 1.0 : Math.max(0, Math.min(0.9999, Number(rawFrac) || 0));
  circuitLapFrac = f;
  circuitCarActive = true;
  const state = getCircuitStateAtFrac(f);
  circuitCarWpOverride = state.wpFloat;
  const win = resolveCircuitActiveCamera(state.carPos);

  if (followCamera && win) {{
    if (win.camIdx !== selectedIdx || win.pointIdx !== selectedActivationPointIdx || selectedIdxs.size > 1) {{
      selectingFromCircuitPlayback = true;
      try {{
        selectCam(win.camIdx, false, false, win.pointIdx);
      }} finally {{
        selectingFromCircuitPlayback = false;
      }}
      prefetchNextCameraMesh(win.camIdx, win.pointIdx);
    }}
    const {{ segS, segE }} = getContiguousCameraSegment(win.cam, win.pointIdx);
    const spanWps = ((segE - segS) % N_WP + N_WP) % N_WP;
    const deltaWps = ((state.wpFloat - segS) % N_WP + N_WP) % N_WP;
    const camFrac = Math.max(0, Math.min(1, deltaWps / Math.max(spanWps, 8)));
    circuitCamFracOverride = camFrac;
    const carScrubEl = document.getElementById("carScrub");
    if (carScrubEl) carScrubEl.value = String(Math.round(camFrac * 100));
  }} else {{
    circuitCamFracOverride = null;
  }}

  updateCircuitBarVisuals(state, win);
  draw(now);
  renderPeek(now);
  return true;
}}

function stepCircuitPlayback(dtSec, now = performance.now()) {{
  if (!circuitPlaying || !DATA.loaded || !DATA.track_s || !DATA.track_s.length) return false;
  const speedMult = parseFloat(document.getElementById("lapSpeed")?.value) || 1.0;
  const totalLen = Math.max(1.0, DATA.track_len_exact_m || DATA.track_len_m || 1.0);
  const deltaFrac = (CIRCUIT_BASE_SPEED_MPS * speedMult * Math.max(0, dtSec)) / totalLen;
  return applyCircuitLapPosition(circuitLapFrac + deltaFrac, {{ wrap: true, now, followCamera: true }});
}}

if (gl) {{
  const vsSrc = `
    attribute vec3 a_pos;
    attribute vec3 a_col;
    uniform mat4 u_mvp;
    uniform vec3 u_eye;
    varying vec3 v_col;
    varying float v_dist;
    void main() {{
      vec3 p = vec3(a_pos.x, a_pos.y, -a_pos.z);
      gl_Position = u_mvp * vec4(p, 1.0);
      v_col = a_col;
      v_dist = length(p - u_eye);
    }}
  `;
  const fsSrc = `
    precision mediump float;
    uniform float u_alpha;
    uniform vec3 u_fog_color;
    uniform float u_fog_start;
    uniform float u_fog_end;
    varying vec3 v_col;
    varying float v_dist;
    void main() {{
      float fog = smoothstep(u_fog_start, u_fog_end, v_dist);
      vec3 rgb = mix(v_col, u_fog_color, fog);
      gl_FragColor = vec4(rgb, u_alpha);
    }}
  `;
  const compile = (type, src) => {{
    const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); return s;
  }};
  glProg = gl.createProgram();
  gl.attachShader(glProg, compile(gl.VERTEX_SHADER, vsSrc));
  gl.attachShader(glProg, compile(gl.FRAGMENT_SHADER, fsSrc));
  gl.linkProgram(glProg);
  gl.useProgram(glProg);
  locPos = gl.getAttribLocation(glProg, "a_pos");
  locCol = gl.getAttribLocation(glProg, "a_col");
  locMvp = gl.getUniformLocation(glProg, "u_mvp");
  locAlpha = gl.getUniformLocation(glProg, "u_alpha");
  locEye = gl.getUniformLocation(glProg, "u_eye");
  locFogColor = gl.getUniformLocation(glProg, "u_fog_color");
  locFogStart = gl.getUniformLocation(glProg, "u_fog_start");
  locFogEnd = gl.getUniformLocation(glProg, "u_fog_end");
  gmtBuf = gl.createBuffer();
  fenceBuf = gl.createBuffer();
  treeBuf = gl.createBuffer();
  dynBuf = gl.createBuffer();
  gl.enable(gl.DEPTH_TEST);
  gl.disable(gl.CULL_FACE);
}}

function mat4Mul(a, b) {{
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++)
    o[c*4+r] = a[r]*b[c*4] + a[4+r]*b[c*4+1] + a[8+r]*b[c*4+2] + a[12+r]*b[c*4+3];
  return o;
}}
function mat4Persp(fovDeg, aspect, near, far) {{
  const f = 1.0 / Math.tan((fovDeg * Math.PI / 180) * 0.5);
  const nf = 1.0 / (near - far);
  return new Float32Array([f/aspect,0,0,0, 0,f,0,0, 0,0,(far+near)*nf,-1, 0,0,(2*far*near)*nf,0]);
}}
function mat4LookAt(eye, tgt) {{
  let fx = tgt[0]-eye[0], fy = tgt[1]-eye[1], fz = tgt[2]-eye[2];
  const fl = Math.hypot(fx, fy, fz) || 1;
  fx /= fl; fy /= fl; fz /= fl;
  let rx = -fz, ry = 0, rz = fx;
  const rl = Math.hypot(rx, ry, rz) || 1;
  rx /= rl; rz /= rl;
  const ux = ry*fz - rz*fy, uy = rz*fx - rx*fz, uz = rx*fy - ry*fx;
  return new Float32Array([
    rx, ux, -fx, 0, ry, uy, -fy, 0, rz, uz, -fz, 0,
    -(rx*eye[0]+ry*eye[1]+rz*eye[2]), -(ux*eye[0]+uy*eye[1]+uz*eye[2]), (fx*eye[0]+fy*eye[1]+fz*eye[2]), 1
  ]);
}}

function wpPoint(wpFloat) {{
  if (DATA.track_wp_xyz && DATA.track_wp_xyz.length) {{
    const subF = ((wpFloat % N_WP) + N_WP) % N_WP;
    const i0 = Math.floor(subF) % N_WP;
    const i1 = (i0 + 1) % N_WP;
    const t = subF - Math.floor(subF);
    const p0 = DATA.track_wp_xyz[i0], p1 = DATA.track_wp_xyz[i1];
    return [p0[0]+(p1[0]-p0[0])*t, p0[1]+(p1[1]-p0[1])*t, p0[2]+(p1[2]-p0[2])*t];
  }}
  const nSub = DATA.track_xyz.length;
  if (!nSub) return [0, 0, 0];
  const subF = ((wpFloat % N_WP) + N_WP) % N_WP / STEP;
  const i0 = Math.floor(subF) % nSub;
  const i1 = (i0 + 1) % nSub;
  const t = subF - Math.floor(subF);
  const p0 = DATA.track_xyz[i0], p1 = DATA.track_xyz[i1];
  return [p0[0]+(p1[0]-p0[0])*t, p0[1]+(p1[1]-p0[1])*t, p0[2]+(p1[2]-p0[2])*t];
}}

function carPoint(wpFloat) {{
  if (DATA.track_fast_xyz && DATA.track_fast_xyz.length === N_WP && N_WP > 0) {{
    const subF = ((wpFloat % N_WP) + N_WP) % N_WP;
    const i0 = Math.floor(subF) % N_WP;
    const i1 = (i0 + 1) % N_WP;
    const t = subF - Math.floor(subF);
    const p0 = DATA.track_fast_xyz[i0], p1 = DATA.track_fast_xyz[i1];
    return [p0[0]+(p1[0]-p0[0])*t, p0[1]+(p1[1]-p0[1])*t, p0[2]+(p1[2]-p0[2])*t];
  }}
  return wpPoint(wpFloat);
}}

function pushQuad(out, a, b, c, d, col) {{
  for (const p of [a, b, c, a, c, d]) out.push(p[0], p[1], p[2], col[0], col[1], col[2]);
}}

function pushBox(out, center, h, col) {{
  const [x, y, z] = center;
  const v = [
    [x-h,y-h,z-h],[x+h,y-h,z-h],[x+h,y+h,z-h],[x-h,y+h,z-h],
    [x-h,y-h,z+h],[x+h,y-h,z+h],[x+h,y+h,z+h],[x-h,y+h,z+h],
  ];
  pushQuad(out, v[0], v[1], v[2], v[3], col);
  pushQuad(out, v[5], v[4], v[7], v[6], col);
  pushQuad(out, v[4], v[0], v[3], v[7], col);
  pushQuad(out, v[1], v[5], v[6], v[2], col);
  pushQuad(out, v[3], v[2], v[6], v[7], col);
}}

function samplePathAt(pts, tNorm) {{
  if (!pts || pts.length < 2) return null;
  const f = Math.max(0, Math.min(1, tNorm)) * (pts.length - 1);
  const i0 = Math.floor(f), i1 = Math.min(pts.length - 1, i0 + 1);
  const t = f - i0;
  return [
    pts[i0][0] + (pts[i1][0] - pts[i0][0]) * t,
    pts[i0][1] + (pts[i1][1] - pts[i0][1]) * t,
    pts[i0][2] + (pts[i1][2] - pts[i0][2]) * t,
  ];
}}

function drawRing3D(out, ap, rad, col, thickness = 0.30, yOff = 0.15) {{
  const r1 = Math.max(0.6, rad);
  const r0 = Math.max(0.3, r1 - thickness);
  for (let a = 0; a < 16; a++) {{
    const t0 = (a / 16) * Math.PI * 2, t1 = ((a + 1) / 16) * Math.PI * 2;
    pushQuad(
      out,
      [ap[0] + Math.cos(t0) * r0, ap[1] + yOff, ap[2] + Math.sin(t0) * r0],
      [ap[0] + Math.cos(t0) * r1, ap[1] + yOff, ap[2] + Math.sin(t0) * r1],
      [ap[0] + Math.cos(t1) * r1, ap[1] + yOff, ap[2] + Math.sin(t1) * r1],
      [ap[0] + Math.cos(t1) * r0, ap[1] + yOff, ap[2] + Math.sin(t1) * r0],
      col
    );
  }}
}}

function hasNearby3dSwapRisk(c) {{
  if (!c || swapRiskPointCount <= 0 || !DATA.loaded) return false;
  const eyeW = getCameraWorldPos(c);
  const pts = getActivationPoints(c);
  if (!overrides[c.name]?.delete && pts.some(pt => Boolean(pt.swap_risk))) return true;
  for (const peer of cams) {{
    if (peer.idx === c.idx || overrides[peer.name]?.delete) continue;
    if (!peer.has_swap_risk) continue;
    const pPos = getCameraWorldPos(peer);
    if (Math.hypot(pPos[0] - eyeW[0], pPos[1] - eyeW[1], pPos[2] - eyeW[2]) <= 350.0) return true;
    for (const ppt of getActivationPoints(peer)) {{
      if (ppt.swap_risk && Math.hypot(ppt.act[0] - eyeW[0], ppt.act[1] - eyeW[1], ppt.act[2] - eyeW[2]) <= 350.0) return true;
    }}
  }}
  return false;
}}

function buildRoadAndCarMesh(c, carWp, eyeW = null, pulse = 0.0) {{
  const out = [];
  if (!DATA.track_xyz || !DATA.track_xyz.length) return new Float32Array(0);
  const wstep = DATA.wp_step_m || 5.0;
  const activationPoint = getActivationPoints(c)[selectedActivationPointIdx] || getActivationPoints(c)[0];
  const midWp = activationPoint.act_wp;
  const hasTrueWidth = Boolean(
    DATA.track_wp_xyz &&
    DATA.track_wp_lr_off &&
    DATA.track_wp_xyz.length === DATA.track_wp_lr_off.length &&
    DATA.track_wp_xyz.length >= 3
  );

  const drawAiw3d = gmtOpaqueVerts === 0 || Boolean(document.getElementById("chkAiw3d")?.checked);
  if (drawAiw3d && hasTrueWidth) {{
    const wpPts = DATA.track_wp_xyz;
    const lrOff = DATA.track_wp_lr_off;
    const nW = wpPts.length;
    const wpStepStride = wstep < 3.0 ? 2 : 1;
    const maxHalfWps = Math.max(1, Math.floor((nW - 2) / 2));
    const halfWps = Math.min(maxHalfWps, Math.floor(1450.0 / Math.max(0.5, wstep)));
    const dy = gmtOpaqueVerts === 0 ? 0.07 : 0.14;
    const edgePt = (idx, isLeft, extraM) => {{
      const p = wpPts[idx];
      const o = lrOff[idx];
      const ox = isLeft ? o[0] : o[2];
      const oz = isLeft ? o[1] : o[3];
      const len = Math.hypot(ox, oz);
      const sc = len > 1e-4 ? (len + extraM) / len : 1.0;
      return [p[0] + ox * sc, p[1] + dy, p[2] + oz * sc];
    }};
    for (let k = -halfWps; k < halfWps + 12; k += wpStepStride) {{
      const i0 = ((midWp + k) % nW + nW) % nW;
      const i1 = (i0 + wpStepStride) % nW;
      const aL = edgePt(i0, true, 0.5), aR = edgePt(i0, false, 0.5);
      const bL = edgePt(i1, true, 0.5), bR = edgePt(i1, false, 0.5);
      if (gmtOpaqueVerts === 0) {{
        pushQuad(out, aL, aR, bR, bL, [0.22, 0.23, 0.25]);
        const wL0 = edgePt(i0, true, 0.78), wL1 = edgePt(i1, true, 0.78);
        wL0[1] += 0.02; wL1[1] += 0.02;
        pushQuad(out, aL, wL0, wL1, bL, [0.86, 0.86, 0.86]);
        const wR0 = edgePt(i0, false, 0.78), wR1 = edgePt(i1, false, 0.78);
        wR0[1] += 0.02; wR1[1] += 0.02;
        pushQuad(out, wR0, aR, bR, wR1, [0.86, 0.86, 0.86]);
      }} else {{
        // Subtle AIW edge lines + centerline overlay on top of real GMT geometry
        const wL0 = edgePt(i0, true, 0.68), wL1 = edgePt(i1, true, 0.68);
        pushQuad(out, aL, wL0, wL1, bL, [0.92, 0.88, 0.35]);
        const wR0 = edgePt(i0, false, 0.68), wR1 = edgePt(i1, false, 0.68);
        pushQuad(out, wR0, aR, bR, wR1, [0.92, 0.88, 0.35]);
        const c0 = wpPts[i0], c1 = wpPts[i1];
        const tx = c1[0] - c0[0], tz = c1[2] - c0[2];
        const tl = Math.hypot(tx, tz) || 1;
        const nx = (tz / tl) * 0.11, nz = (-tx / tl) * 0.11;
        pushQuad(
          out,
          [c0[0] + nx, c0[1] + dy, c0[2] + nz],
          [c0[0] - nx, c0[1] + dy, c0[2] - nz],
          [c1[0] - nx, c1[1] + dy, c1[2] - nz],
          [c1[0] + nx, c1[1] + dy, c1[2] + nz],
          [0.25, 0.78, 0.98]
        );
      }}
    }}
  }} else if (drawAiw3d) {{
    const nSub = DATA.track_xyz.length;
    const maxHalfSub = Math.max(1, Math.floor((nSub - 2) / 2));
    const halfSub = Math.min(maxHalfSub, Math.floor(1260 / (wstep * STEP)));
    const baseSub = Math.floor(midWp / STEP);

    for (let k = -halfSub; k < halfSub + 12; k++) {{
      const i0 = ((baseSub + k) % nSub + nSub) % nSub;
      const i1 = (i0 + 1) % nSub;
      const p0 = DATA.track_xyz[i0], p1 = DATA.track_xyz[i1];
      const tx = p1[0] - p0[0], tz = p1[2] - p0[2];
      const tl = Math.hypot(tx, tz) || 1;
      const lx = tz / tl, lz = -tx / tl;
      const rw = 3.6, ew = 3.85, dy = gmtOpaqueVerts === 0 ? 0.06 : 0.14;
      const aL=[p0[0]+lx*rw,p0[1]+dy,p0[2]+lz*rw], aR=[p0[0]-lx*rw,p0[1]+dy,p0[2]-lz*rw];
      const bL=[p1[0]+lx*rw,p1[1]+dy,p1[2]+lz*rw], bR=[p1[0]-lx*rw,p1[1]+dy,p1[2]-lz*rw];
      if (gmtOpaqueVerts === 0) {{
        pushQuad(out, aL, aR, bR, bL, [0.22, 0.23, 0.25]);
      }}
      const wL0=[p0[0]+lx*ew,p0[1]+dy+0.02,p0[2]+lz*ew], wL1=[p1[0]+lx*ew,p1[1]+dy+0.02,p1[2]+lz*ew];
      pushQuad(out, aL, wL0, wL1, bL, gmtOpaqueVerts === 0 ? [0.85, 0.85, 0.85] : [0.92, 0.88, 0.35]);
      const wR0=[p0[0]-lx*ew,p0[1]+dy+0.02,p0[2]-lz*ew], wR1=[p1[0]-lx*ew,p1[1]+dy+0.02,p1[2]-lz*ew];
      pushQuad(out, wR0, aR, bR, wR1, gmtOpaqueVerts === 0 ? [0.85, 0.85, 0.85] : [0.92, 0.88, 0.35]);
    }}
  }}

  const cp = carPoint(carWp);
  const cpAhead = carPoint(carWp + 1.0);
  let fx = cpAhead[0]-cp[0], fy = cpAhead[1]-cp[1], fz = cpAhead[2]-cp[2];
  const fl = Math.hypot(fx, fy, fz) || 1;
  fx /= fl; fy /= fl; fz /= fl;
  const lx = fz, lz = -fx;
  const hw = 0.92, hl = 2.05, hh = 1.15;
  const pt = (f, l, h) => [cp[0]+fx*f+lx*l, cp[1]+h+0.12, cp[2]+fz*f+lz*l];
  const c000=pt(-hl,-hw,0), c100=pt(hl,-hw,0), c110=pt(hl,hw,0), c010=pt(-hl,hw,0);
  const c001=pt(-hl,-hw,hh), c101=pt(hl,-hw,hh), c111=pt(hl,hw,hh), c011=pt(-hl,hw,hh);
  pushQuad(out, c001, c101, c111, c011, [0.95, 0.22, 0.22]);
  pushQuad(out, c000, c100, c101, c001, [0.82, 0.14, 0.14]);
  pushQuad(out, c110, c010, c011, c111, [0.82, 0.14, 0.14]);
  pushQuad(out, c100, c110, c111, c101, [0.98, 0.85, 0.35]);
  pushQuad(out, c010, c000, c001, c011, [0.55, 0.08, 0.08]);

  const isDel = Boolean(overrides[c.name]?.delete);
  const selPts = getActivationPoints(c);
  for (let pi = 0; pi < selPts.length; pi++) {{
    const apt = selPts[pi];
    const isRisk = !isDel && Boolean(apt.swap_risk);
    const isSelPt = pi === selectedActivationPointIdx;
    const col = isRisk
      ? [0.65 + 0.35 * pulse, 0.12 + 0.10 * pulse, 0.12 + 0.08 * pulse]
      : (isSelPt ? [0.95, 0.82, 0.15] : [0.82, 0.58, 0.18]);
    drawRing3D(out, apt.act, apt.rad, col, isSelPt ? 0.35 : 0.22, 0.15);
    pushBox(out, [apt.act[0], apt.act[1] + 0.45, apt.act[2]], isRisk ? (0.28 + 0.14 * pulse) : (isSelPt ? 0.28 : 0.20), col);
  }}

  // Nearby non-deleted peer cameras and their activation rings in 3D
  const refEye = eyeW || getCameraWorldPos(c);
  const nearbyPeers = [];
  for (const peer of cams) {{
    if (peer.idx === c.idx || overrides[peer.name]?.delete) continue;
    const pPos = getCameraWorldPos(peer);
    const dist = Math.hypot(pPos[0] - refEye[0], pPos[1] - refEye[1], pPos[2] - refEye[2]);
    if (dist <= 1350.0) nearbyPeers.push({{ peer, pPos, dist }});
  }}
  nearbyPeers.sort((a, b) => a.dist - b.dist);
  const peerLimit = Math.min(24, nearbyPeers.length);
  for (let k = 0; k < peerLimit; k++) {{
    const {{ peer, pPos }} = nearbyPeers[k];
    const camCol = peer.type === "StaticCam"
      ? [0.64, 0.44, 0.97]
      : (peer.tier === "helicam" ? [0.18, 0.83, 0.75] : (peer.tier === "crowd" ? [0.25, 0.73, 0.31] : [0.35, 0.65, 1.0]));
    pushBox(out, pPos, 0.32, camCol);
    for (const ppt of getActivationPoints(peer)) {{
      if (Math.hypot(ppt.act[0] - refEye[0], ppt.act[1] - refEye[1], ppt.act[2] - refEye[2]) > 1350.0) continue;
      const pRisk = Boolean(ppt.swap_risk);
      const pCol = pRisk
        ? [0.65 + 0.35 * pulse, 0.12 + 0.10 * pulse, 0.12 + 0.08 * pulse]
        : [0.28, 0.62, 0.96];
      drawRing3D(out, ppt.act, ppt.rad, pCol, pRisk ? (0.26 + 0.12 * pulse) : 0.20, 0.13);
      pushBox(out, [ppt.act[0], ppt.act[1] + 0.35, ppt.act[2]], pRisk ? (0.24 + 0.10 * pulse) : 0.18, pCol);
    }}
  }}

  // 3D Flightpath ribbon & anchor markers
  if (c.ctrl_pts && c.ctrl_pts.length >= 2) {{
    for (let i = 0; i < c.ctrl_pts.length - 1; i++) {{
      const p0 = c.ctrl_pts[i], p1 = c.ctrl_pts[i+1];
      pushQuad(
        out,
        [p0[0], p0[1]-0.08, p0[2]], [p0[0], p0[1]+0.08, p0[2]],
        [p1[0], p1[1]+0.08, p1[2]], [p1[0], p1[1]-0.08, p1[2]],
        [0.2, 0.72, 1.0]
      );
    }}
  }}
  if (c.anchors && c.anchors.length) {{
    for (let i = 0; i < c.anchors.length; i++) {{
      pushBox(out, c.anchors[i], i === selectedAnchorIdx ? 0.35 : 0.22, i === selectedAnchorIdx ? [1.0, 0.25, 0.25] : [1.0, 0.84, 0.2]);
    }}
  }}
  return new Float32Array(out);
}}

function computeEyeAndTarget(c) {{
  const p3d = (pending3dEdit && c && pending3dEdit.camName === c.name) ? pending3dEdit : null;
  const ov = overrides[c.name] || {{}};
  const dx = p3d ? p3d.dx : (Number(ov.dx !== undefined ? ov.dx : document.getElementById("ovDx").value) || 0);
  const dy = p3d ? p3d.dy : (Number(ov.dy !== undefined ? ov.dy : document.getElementById("ovDy").value) || 0);
  const dz = p3d ? p3d.dz : (Number(ov.dz !== undefined ? ov.dz : document.getElementById("ovDz").value) || 0);
  const pts = getActivationPoints(c);
  const ap = pts[selectedActivationPointIdx] || pts[0] || {{ seg_s: c.seg_s, seg_e: c.seg_e }};
  const hasFlightpath = Boolean(c.ctrl_pts && c.ctrl_pts.length >= 2);
  const segBounds = hasFlightpath
    ? getContiguousCameraSegment(c, selectedActivationPointIdx)
    : {{ segS: ap.seg_s ?? c.seg_s, segE: ap.seg_e ?? c.seg_e }};
  const segS = segBounds.segS;
  const segE = segBounds.segE;
  const spanWps = ((segE - segS) % N_WP + N_WP) % N_WP;
  const frac = (parseFloat(document.getElementById("carScrub").value) || 0) / 100.0;
  const carWp = circuitCarWpOverride !== null
    ? circuitCarWpOverride
    : (segS + frac * Math.max(spanWps, 8)) % N_WP;
  const carPos = carPoint(carWp);
  const cType = document.getElementById("ovType").value;

  const pathFrac = (circuitCarWpOverride !== null && circuitCamFracOverride !== null)
    ? circuitCamFracOverride
    : frac;
  let baseEye = c.pos;
  if (c.ctrl_pts && c.ctrl_pts.length >= 2 && (parseFloat(document.getElementById("ovMovRate").value) || 0) > 0 && !isNudgedOrFree(c)) {{
    baseEye = samplePathAt(c.ctrl_pts, pathFrac) || c.pos;
  }}
  const eyeW = [baseEye[0] + dx, baseEye[1] + dy, baseEye[2] + dz];
  let tgtW;
  if (cType === "StaticCam" || document.getElementById("chkFreeLook").checked) {{
    tgtW = p3d ? p3d.aim : c.aim;
  }} else {{
    tgtW = [carPos[0], carPos[1] + 0.85, carPos[2]];
  }}
  return {{ eyeW, tgtW, carWp, carPos }};
}}

function isNudgedOrFree(c = cams[selectedIdx]) {{
  const p3d = (pending3dEdit && c && pending3dEdit.camName === c.name) ? pending3dEdit : null;
  const ov = (c && overrides[c.name]) || {{}};
  const dx = p3d ? p3d.dx : (Number(ov.dx !== undefined ? ov.dx : document.getElementById("ovDx").value) || 0);
  const dy = p3d ? p3d.dy : (Number(ov.dy !== undefined ? ov.dy : document.getElementById("ovDy").value) || 0);
  const dz = p3d ? p3d.dz : (Number(ov.dz !== undefined ? ov.dz : document.getElementById("ovDz").value) || 0);
  return Math.abs(dx) > 1e-3 || Math.abs(dy) > 1e-3 || Math.abs(dz) > 1e-3;
}}

function renderPeek(now = performance.now()) {{
  if (!gl || !glProg) return;
  const pulse = 0.5 - 0.5 * Math.cos(((now || performance.now()) / 500) * Math.PI);
  const dw = glCanvas.clientWidth || 640, dh = glCanvas.clientHeight || 360;
  if (glCanvas.width !== dw || glCanvas.height !== dh) {{
    glCanvas.width = dw; glCanvas.height = dh;
  }}
  let c = cams[selectedIdx];
  if (!c) {{
    if (!DATA.track_xyz || !DATA.track_xyz.length) {{
      gl.viewport(0, 0, glCanvas.width, glCanvas.height);
      gl.clearColor(0.07, 0.10, 0.14, 1.0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      return;
    }}
    const p0 = DATA.track_xyz[0];
    const p1 = DATA.track_xyz[Math.min(2, DATA.track_xyz.length - 1)];
    c = {{ name: "PREVIEW", type: "StaticCam", pos: [p0[0] + 8, p0[1] + 2.5, p0[2] + 8], aim: [p1[0], p1[1] + 1.0, p1[2]], act_wp: 0, seg_s: 0, seg_e: 10, rad: 12, fov: 42 }};
  }}

  const p3dPeek = (pending3dEdit && c && pending3dEdit.camName === c.name) ? pending3dEdit : null;
  const rawFov = p3dPeek ? p3dPeek.fov : (parseFloat(document.getElementById("ovFov").value) || c.fov);
  const baseFov = Math.max(10, Math.min(110, rawFov));
  const {{ eyeW, tgtW, carWp, carPos }} = computeEyeAndTarget(c);
  const autoZoomOn = document.getElementById("ovAutoZoom").checked && document.getElementById("ovType").value === "TrackingCam" && !manualWheelFov && !(p3dPeek && p3dPeek.manualWheelFov);
  let fov = baseFov;
  if (autoZoomOn) {{
    const minFov = Math.max(2, Math.min(baseFov, parseFloat(document.getElementById("ovMinFov").value) || c.min_fov || 5));
    const carDist = Math.hypot(carPos[0] - eyeW[0], carPos[1] - eyeW[1], carPos[2] - eyeW[2]);
    fov = Math.max(minFov, Math.min(baseFov, baseFov * (45.0 / Math.max(carDist, 18.0))));
  }}

  const camLblEl = document.getElementById("fsCamLabel");
  const nextCamLbl = `${{c.name}} (G${{ACTIVE_GROUP}})`;
  if (camLblEl.textContent !== nextCamLbl) camLblEl.textContent = nextCamLbl;
  const posLblEl = document.getElementById("fsPosLabel");
  const nextPosLbl = `(${{eyeW[0].toFixed(1)}}, ${{eyeW[1].toFixed(1)}}, ${{eyeW[2].toFixed(1)}}) FOV ${{fov.toFixed(0)}}°${{autoZoomOn ? ' ZOOM' : ''}}`;
  if (posLblEl.textContent !== nextPosLbl) posLblEl.textContent = nextPosLbl;

  const eyeGL = [eyeW[0], eyeW[1], -eyeW[2]];
  const tgtGL = [tgtW[0], tgtW[1], -tgtW[2]];
  const proj = mat4Persp(fov, glCanvas.width / glCanvas.height, 0.5, 3600.0);
  const vm = mat4LookAt(eyeGL, tgtGL);
  const mvp = mat4Mul(proj, vm);

  gl.viewport(0, 0, glCanvas.width, glCanvas.height);
  gl.clearColor(0.56, 0.72, 0.87, 1.0);
  gl.depthMask(true);
  gl.disable(gl.BLEND);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  gl.useProgram(glProg);
  gl.uniformMatrix4fv(locMvp, false, mvp);
  gl.uniform1f(locAlpha, 1.0);
  if (locEye) gl.uniform3f(locEye, eyeGL[0], eyeGL[1], eyeGL[2]);
  if (locFogColor) gl.uniform3f(locFogColor, 0.56, 0.72, 0.87);
  const fogEnd = Math.max(300.0, currentMeshRadius * 1.02);
  const fogStart = fogEnd * 0.50;
  if (locFogStart) gl.uniform1f(locFogStart, fogStart);
  if (locFogEnd) gl.uniform1f(locFogEnd, fogEnd);

  const drawBuf = (buf, nVerts) => {{
    if (!nVerts) return;
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.enableVertexAttribArray(locPos);
    gl.vertexAttribPointer(locPos, 3, gl.FLOAT, false, 24, 0);
    gl.enableVertexAttribArray(locCol);
    gl.vertexAttribPointer(locCol, 3, gl.FLOAT, false, 24, 12);
    gl.drawArrays(gl.TRIANGLES, 0, nVerts);
  }};

  const drawPackedBuf = (buf, nVerts) => {{
    if (!nVerts) return;
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.enableVertexAttribArray(locPos);
    gl.vertexAttribPointer(locPos, 3, gl.FLOAT, false, 16, 0);
    gl.enableVertexAttribArray(locCol);
    gl.vertexAttribPointer(locCol, 3, gl.UNSIGNED_BYTE, true, 16, 12);
    gl.drawArrays(gl.TRIANGLES, 0, nVerts);
  }};

  if (gmtOpaqueVerts > 0) drawPackedBuf(gmtBuf, gmtOpaqueVerts);
  const dyn = buildRoadAndCarMesh(c, carWp, eyeW, pulse);
  gl.bindBuffer(gl.ARRAY_BUFFER, dynBuf);
  gl.bufferData(gl.ARRAY_BUFFER, dyn, gl.DYNAMIC_DRAW);
  drawBuf(dynBuf, dyn.length / 6);

  const treeAlpha = (parseFloat(document.getElementById("treeOpacity").value) || 0) / 100.0;
  const hasFences = gmtFenceVerts > 0;
  const hasTrees = document.getElementById("chkTrees").checked && treeAlpha > 0 && gmtTreeVerts > 0;
  if (hasFences || hasTrees) {{
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.depthMask(false);
    if (hasFences) {{
      gl.uniform1f(locAlpha, 0.25);
      drawPackedBuf(fenceBuf, gmtFenceVerts);
    }}
    if (hasTrees) {{
      gl.uniform1f(locAlpha, treeAlpha);
      drawPackedBuf(treeBuf, gmtTreeVerts);
    }}
    gl.depthMask(true);
    gl.disable(gl.BLEND);
  }}
}}

function formatMeshStatus(entry) {{
  const total = entry.opaqueCnt + entry.fenceCnt + entry.treeCnt;
  const parts = [`${{entry.treeCnt.toLocaleString()}} trees`];
  if (entry.fenceCnt > 0) parts.push(`${{entry.fenceCnt.toLocaleString()}} fences`);
  return `3D GMT: ${{total.toLocaleString()}} tris (${{parts.join(", ")}})`;
}}

async function loadLocalGmtMeshAt(pos, cacheKey) {{
  const statusEl = document.getElementById("meshStatus");
  const reqSeq = ++activeMeshReqSeq;
  if (location.protocol === "file:") {{
    gmtOpaqueVerts = 0; gmtFenceVerts = 0; gmtTreeVerts = 0;
    statusEl.textContent = "Road+car preview (use --serve for GMTs)";
    renderPeek();
    return;
  }}
  const useTrees = document.getElementById("chkTrees").checked ? 1 : 0;
  const useProps = document.getElementById("chkProps")?.checked ? 1 : 0;
  const usePeople = document.getElementById("chkPeople")?.checked ? 1 : 0;
  const quality = getMeshQuality();
  const fullKey = `${{cacheKey}}_t${{useTrees}}_p${{useProps}}_c${{usePeople}}_q${{quality}}`;
  if (meshCache.has(fullKey)) {{
    const entry = meshCache.get(fullKey);
    currentMeshRadius = entry.radius || MESH_QUALITY_RADII[quality] || 1400;
    uploadGmt(entry);
    lastMeshEye = [...pos];
    statusEl.textContent = formatMeshStatus(entry);
    renderPeek();
    return;
  }}
  statusEl.textContent = "Loading 3D GMT...";
  try {{
    const baseR = MESH_QUALITY_RADII[quality] || 1400;
    const meshR = (cams[selectedIdx]?.dy_r || 0) > 14 ? Math.min(1600, baseR + 120) : baseR;
    const url = `/api/mesh?x=${{pos[0]}}&y=${{pos[1]}}&z=${{pos[2]}}&r=${{meshR}}&trees=${{useTrees}}&props=${{useProps}}&crowds=${{usePeople}}&quality=${{quality}}`;
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(resp.status);
    const ab = await resp.arrayBuffer();
    const entry = parseMeshPayload(ab);
    entry.radius = meshR;
    if (meshCache.size >= MAX_MESH_CACHE) meshCache.delete(meshCache.keys().next().value);
    meshCache.set(fullKey, entry);
    if (reqSeq !== activeMeshReqSeq) return;
    currentMeshRadius = meshR;
    uploadGmt(entry);
    lastMeshEye = [...pos];
    statusEl.textContent = formatMeshStatus(entry);
  }} catch (_err) {{
    if (reqSeq !== activeMeshReqSeq) return;
    gmtOpaqueVerts = 0; gmtFenceVerts = 0; gmtTreeVerts = 0;
    statusEl.textContent = "Road+car preview (mesh API offline)";
  }}
  renderPeek();
}}

function uploadGmt(entry) {{
  if (!gl) return;
  const {{ opaqueCnt, fenceCnt, treeCnt, bytes }} = entry;
  const fenceStart = opaqueCnt * 48;
  const treeStart = fenceStart + fenceCnt * 48;
  gmtOpaqueVerts = opaqueCnt * 3;
  gmtFenceVerts = fenceCnt * 3;
  gmtTreeVerts = treeCnt * 3;
  gl.bindBuffer(gl.ARRAY_BUFFER, gmtBuf);
  gl.bufferData(gl.ARRAY_BUFFER, bytes.subarray(0, fenceStart), gl.STATIC_DRAW);
  gl.bindBuffer(gl.ARRAY_BUFFER, fenceBuf);
  gl.bufferData(gl.ARRAY_BUFFER, bytes.subarray(fenceStart, treeStart), gl.STATIC_DRAW);
  gl.bindBuffer(gl.ARRAY_BUFFER, treeBuf);
  gl.bufferData(gl.ARRAY_BUFFER, bytes.subarray(treeStart), gl.STATIC_DRAW);
}}

// Fullscreen + WASD + Q/E + Shift/Ctrl Free-Cam Loop
const keysDown = new Set();
let pending3dEdit = null;
let peekHovered = false;
let lookDragging = false, lookDragged = false, lookStartX = 0, lookStartY = 0, lookX = 0, lookY = 0;
let lastFrameT = performance.now();

function hasPending3dEdit(c = cams[selectedIdx]) {{
  return Boolean(
    pending3dEdit &&
    (!c || pending3dEdit.camName === c.name) &&
    (pending3dEdit.dirtyPos || pending3dEdit.dirtyAim || pending3dEdit.dirtyFov)
  );
}}

function ensurePending3dEdit(c) {{
  if (pending3dEdit && pending3dEdit.camName === c.name) return pending3dEdit;
  const ov = overrides[c.name] || {{}};
  const dx = Number(ov.dx !== undefined ? ov.dx : document.getElementById("ovDx").value) || 0;
  const dy = Number(ov.dy !== undefined ? ov.dy : document.getElementById("ovDy").value) || 0;
  const dz = Number(ov.dz !== undefined ? ov.dz : document.getElementById("ovDz").value) || 0;
  const fov = parseFloat(document.getElementById("ovFov").value) || c.fov || 34;
  const aim = Array.isArray(c.aim) && c.aim.length >= 3 ? [...c.aim] : [0, 0, 0];
  pending3dEdit = {{
    camName: c.name,
    dx, dy, dz,
    aim,
    fov,
    manualWheelFov: Boolean(manualWheelFov),
    dirtyPos: false,
    dirtyAim: false,
    dirtyFov: false,
  }};
  return pending3dEdit;
}}

function updatePending3dBar() {{
  const bar = document.getElementById("peekPendingBar");
  const info = document.getElementById("peekPendingInfo");
  if (!bar) return;
  const active = hasPending3dEdit();
  const nextDisp = active ? "flex" : "none";
  if (bar.style.display !== nextDisp) bar.style.display = nextDisp;
  if (active && info) {{
    const p = pending3dEdit;
    const parts = [];
    if (p.dirtyPos) parts.push(`d(${{p.dx.toFixed(1)}}, ${{p.dy.toFixed(1)}}, ${{p.dz.toFixed(1)}})`);
    if (p.dirtyAim) parts.push("aim");
    if (p.dirtyFov) parts.push(`FOV ${{p.fov.toFixed(1)}}°`);
    const nextTxt = `3D Preview: ${{parts.join(" · ")}}`;
    if (info.textContent !== nextTxt) info.textContent = nextTxt;
  }}
}}

function discardPending3dEdit(rerender = true) {{
  if (!pending3dEdit) return false;
  pending3dEdit = null;
  manualWheelFov = false;
  keysDown.clear();
  lookDragging = false;
  lookDragged = false;
  updatePending3dBar();
  if (rerender) {{
    const c = cams[selectedIdx];
    renderPeek();
    if (c) scheduleGmtMeshRefresh(getCameraWorldPos(c), `${{c.name}}_discard3d`);
  }}
  return true;
}}

function applyPending3dEdit() {{
  if (!hasPending3dEdit()) return false;
  const c = cams.find(x => x.name === pending3dEdit.camName) || cams[selectedIdx];
  if (!c) {{
    discardPending3dEdit(false);
    return false;
  }}
  const p = pending3dEdit;
  pending3dEdit = null;
  document.getElementById("ovDx").value = p.dx.toFixed(2);
  document.getElementById("ovDy").value = p.dy.toFixed(2);
  document.getElementById("ovDz").value = p.dz.toFixed(2);
  document.getElementById("ovFov").value = p.fov.toFixed(1);
  c.aim = p.aim.map(v => Number(v.toFixed(3)));
  c.fov = Number(p.fov.toFixed(1));
  manualWheelFov = Boolean(p.manualWheelFov);
  queueOverride(c);
  commitHistory("Apply 3D viewport edit");
  updateSelectedMetrics(c);
  updatePending3dBar();
  draw();
  renderPeek();
  scheduleGmtMeshRefresh(getCameraWorldPos(c), `${{c.name}}_apply3d`);
  return true;
}}

function setFreeLook(on) {{
  document.getElementById("chkFreeLook").checked = !!on;
  document.getElementById("chkFreeLookBar").checked = !!on;
  renderPeek();
}}
document.getElementById("chkFreeLook").addEventListener("change", e => setFreeLook(e.target.checked));
document.getElementById("chkFreeLookBar").addEventListener("change", e => setFreeLook(e.target.checked));

function pushUndo(c) {{
  if (!c) return;
  undoStack.push({{
    name: c.name,
    dx: parseFloat(document.getElementById("ovDx").value) || 0,
    dy: parseFloat(document.getElementById("ovDy").value) || 0,
    dz: parseFloat(document.getElementById("ovDz").value) || 0,
    aim: [...c.aim],
    fov: parseFloat(document.getElementById("ovFov").value) || c.fov,
  }});
  if (undoStack.length > 40) undoStack.shift();
}}

function isInputFocused() {{
  const el = document.activeElement;
  return el && (el.tagName === "INPUT" || el.tagName === "SELECT" || el.tagName === "TEXTAREA");
}}

function previewActive() {{
  return document.fullscreenElement === peekWrap || document.activeElement === glCanvas || peekHovered;
}}

async function toggleFullscreen() {{
  if (document.fullscreenElement === peekWrap) {{
    await document.exitFullscreen();
    return;
  }}
  await peekWrap.requestFullscreen();
  glCanvas.focus();
  if (navigator.keyboard && navigator.keyboard.lock) {{
    try {{
      await navigator.keyboard.lock(["KeyW", "KeyA", "KeyS", "KeyD", "KeyQ", "KeyE", "ShiftLeft", "ControlLeft"]);
    }} catch (_e) {{}}
  }}
}}

document.addEventListener("fullscreenchange", () => {{
  if (!document.fullscreenElement) {{
    if (navigator.keyboard && navigator.keyboard.unlock) {{
      try {{ navigator.keyboard.unlock(); }} catch (_e) {{}}
    }}
    keysDown.clear();
    lookDragging = false;
    lookDragged = false;
    setFreeLook(false);
    return;
  }}
  renderPeek();
}});

glCanvas.addEventListener("mouseenter", () => {{ peekHovered = true; }});
glCanvas.addEventListener("mouseleave", () => {{ peekHovered = false; }});
glCanvas.addEventListener("mousedown", e => {{
  glCanvas.focus();
  if (e.button === 0 && cams[selectedIdx]) {{
    lookDragging = true;
    lookDragged = false;
    lookStartX = e.clientX;
    lookStartY = e.clientY;
    lookX = e.clientX;
    lookY = e.clientY;
  }}
}});
window.addEventListener("mouseup", () => {{
  lookDragging = false;
  lookDragged = false;
}});
window.addEventListener("mousemove", e => {{
  if (!lookDragging || !cams[selectedIdx]) return;
  const c = cams[selectedIdx];
  const p3d = ensurePending3dEdit(c);
  if (!lookDragged) {{
    if (Math.hypot(e.clientX - lookStartX, e.clientY - lookStartY) <= 4) return;
    lookDragged = true;
    const cType = document.getElementById("ovType").value;
    if (cType !== "StaticCam" && !document.getElementById("chkFreeLook").checked) {{
      // Seed pending3dEdit.aim from the current car tracking target so entering Free-Look never jumps
      p3d.aim = [...computeEyeAndTarget(c).tgtW];
      setFreeLook(true);
    }}
  }}
  const dx = e.clientX - lookX, dy = e.clientY - lookY;
  lookX = e.clientX; lookY = e.clientY;
  const {{ eyeW }} = computeEyeAndTarget(c);
  const v = [p3d.aim[0] - eyeW[0], p3d.aim[1] - eyeW[1], p3d.aim[2] - eyeW[2]];
  const dist = Math.max(10.0, Math.hypot(v[0], v[1], v[2]));
  let theta = Math.atan2(v[0], v[2]);
  let pitch = Math.asin(Math.max(-0.98, Math.min(0.98, v[1] / dist)));
  theta += dx * 0.005;
  pitch = Math.max(-1.45, Math.min(1.45, pitch - dy * 0.005));
  p3d.aim = [
    Number((eyeW[0] + Math.sin(theta) * Math.cos(pitch) * dist).toFixed(3)),
    Number((eyeW[1] + Math.sin(pitch) * dist).toFixed(3)),
    Number((eyeW[2] + Math.cos(theta) * Math.cos(pitch) * dist).toFixed(3)),
  ];
  p3d.dirtyAim = true;
  updatePending3dBar();
  renderPeek();
}});

glCanvas.addEventListener("wheel", e => {{
  if (!previewActive()) return;
  e.preventDefault();
  const c = cams[selectedIdx];
  if (c) {{
    const p3d = ensurePending3dEdit(c);
    const next = Math.max(8, Math.min(100, (Number(p3d.fov) || 34) + (e.deltaY > 0 ? 1.5 : -1.5)));
    p3d.fov = Number(next.toFixed(1));
    p3d.manualWheelFov = true;
    p3d.dirtyFov = true;
    updatePending3dBar();
  }}
  renderPeek();
}}, {{ passive: false }});

window.addEventListener("keydown", e => {{
  if ((e.ctrlKey || e.metaKey) && !e.altKey) {{
    const k = e.key.toLowerCase();
    if (k === "s") {{
      e.preventDefault();
      saveStudioEdits();
      return;
    }}
    if (k === "z" && !isInputFocused()) {{
      e.preventDefault();
      if (e.shiftKey) redoStudio();
      else undoStudio();
      return;
    }}
    if (k === "y" && !isInputFocused()) {{
      e.preventDefault();
      redoStudio();
      return;
    }}
  }}
  if (isInputFocused()) return;
  if (e.code === "KeyF" && (previewActive() || document.activeElement === document.body)) {{
    e.preventDefault();
    toggleFullscreen();
    return;
  }}
  if (!previewActive()) return;
  if (["KeyW","KeyA","KeyS","KeyD","KeyQ","KeyE","ShiftLeft","ControlLeft"].includes(e.code)) {{
    e.preventDefault();
    keysDown.add(e.code);
  }}
}});
window.addEventListener("keyup", e => {{ keysDown.delete(e.code); }});
window.addEventListener("blur", () => {{
  keysDown.clear();
  lookDragging = false;
  lookDragged = false;
}});

function freeCamTick(now) {{
  const dt = Math.max(0, Math.min(0.05, (now - lastFrameT) / 1000.0));
  lastFrameT = now;
  let drewMapThisTick = false;
  const moveActive = ["KeyW","KeyA","KeyS","KeyD","KeyQ","KeyE"].some(k => keysDown.has(k));
  const speedEl = document.getElementById("fsSpeedLabel");
  if (moveActive && previewActive() && cams[selectedIdx]) {{
    const c = cams[selectedIdx];
    const fast = keysDown.has("ShiftLeft");
    const slow = keysDown.has("ControlLeft");
    const speed = fast ? 32.0 : (slow ? 1.6 : 8.0);
    const nextSpeedLbl = fast ? "FAST 32m/s" : (slow ? "SLOW 1.6m/s" : "NORMAL 8m/s");
    if (speedEl.textContent !== nextSpeedLbl) speedEl.textContent = nextSpeedLbl;

    const {{ eyeW, tgtW }} = computeEyeAndTarget(c);
    let fx = tgtW[0] - eyeW[0], fz = tgtW[2] - eyeW[2];
    const fl = Math.hypot(fx, fz) || 1;
    fx /= fl; fz /= fl;
    // Verified Direct3D LH -> WebGL RH parity: looking (fx, 0, fz), RIGHT is (fz, 0, -fx)
    const rx = fz, rz = -fx;

    let mx = 0, my = 0, mz = 0;
    if (keysDown.has("KeyW")) {{ mx += fx; mz += fz; }}
    if (keysDown.has("KeyS")) {{ mx -= fx; mz -= fz; }}
    if (keysDown.has("KeyD")) {{ mx += rx; mz += rz; }}
    if (keysDown.has("KeyA")) {{ mx -= rx; mz -= rz; }}
    if (keysDown.has("KeyQ")) {{ my += 1; }}
    if (keysDown.has("KeyE")) {{ my -= 1; }}
    const ml = Math.hypot(mx, my, mz);
    if (ml > 0) {{
      const step = speed * dt / ml;
      const sx = mx * step, sy = my * step, sz = mz * step;
      const p3d = ensurePending3dEdit(c);
      p3d.dx += sx;
      p3d.dy += sy;
      p3d.dz += sz;
      p3d.dirtyPos = true;
      if (document.getElementById("ovType").value === "StaticCam" || document.getElementById("chkFreeLook").checked) {{
        p3d.aim = [p3d.aim[0] + sx, p3d.aim[1] + sy, p3d.aim[2] + sz];
        p3d.dirtyAim = true;
      }}
      updatePending3dBar();
      renderPeek(now);
      scheduleGmtMeshRefresh(computeEyeAndTarget(c).eyeW, `${{c.name}}_fly`);
    }}
  }} else {{
    const idleSpeedLbl = keysDown.has("ShiftLeft") ? "FAST" : (keysDown.has("ControlLeft") ? "SLOW" : "NORMAL");
    if (speedEl.textContent !== idleSpeedLbl) speedEl.textContent = idleSpeedLbl;
  }}
  let drewPeekThisTick = moveActive && previewActive() && Boolean(cams[selectedIdx]);
  if (circuitPlaying && !document.hidden) {{
    if (stepCircuitPlayback(dt, now)) {{
      drewMapThisTick = true;
      drewPeekThisTick = true;
    }}
  }}
  if (
    !moveActive &&
    !drewMapThisTick &&
    swapRiskPointCount > 0 &&
    !document.hidden &&
    document.getElementById("chkAct")?.checked &&
    document.getElementById(`chkG${{ACTIVE_GROUP}}`)?.checked
  ) {{
    draw(now);
  }}
  if (!drewPeekThisTick && cams[selectedIdx] && !document.hidden && hasNearby3dSwapRisk(cams[selectedIdx])) {{
    renderPeek(now);
  }}
  requestAnimationFrame(freeCamTick);
}}
requestAnimationFrame(freeCamTick);

// ======================== LIST, GROUPS, FLIGHTPATH INSPECTOR & API ========================
function renderAnchorTable(c) {{
  const el = document.getElementById("anchorList");
  const pts = c.anchors || [];
  if (!pts.length) {{
    el.innerHTML = `<div class="stats" style="margin-top:4px;">No flightpath points. Toggle <b>Draw on Map</b> and click map to place &gt;2 smooth points.</div>`;
    return;
  }}
  el.innerHTML = pts.map((p, i) => `
    <div class="anchor-row ${{i === selectedAnchorIdx ? 'active-pt' : ''}}">
      <span>#${{i+1}}</span>
      <input type="number" step="0.5" value="${{p[0].toFixed(1)}}" onchange="editAnchor(${{i}},0,this.value)" />
      <input type="number" step="0.2" value="${{p[1].toFixed(2)}}" onchange="editAnchor(${{i}},1,this.value)" />
      <input type="number" step="0.5" value="${{p[2].toFixed(1)}}" onchange="editAnchor(${{i}},2,this.value)" />
      <button class="btn" onclick="selectAnchor(${{i}})">Pick</button>
      <button class="btn" onclick="delAnchor(${{i}})" style="color:#f85149;">×</button>
    </div>
  `).join("");
}}

window.selectAnchor = i => {{ selectedAnchorIdx = i; renderAnchorTable(cams[selectedIdx]); draw(); renderPeek(); }};
window.editAnchor = (i, ax, val) => {{
  const c = cams[selectedIdx];
  c.anchors[i][ax] = parseFloat(val) || 0;
  syncCamFlightpath(c, "Edit flightpath point");
}};
window.delAnchor = i => {{
  const c = cams[selectedIdx];
  c.anchors.splice(i, 1);
  selectedAnchorIdx = Math.min(selectedAnchorIdx, c.anchors.length - 1);
  syncCamFlightpath(c, "Delete flightpath point");
}};

function formatMaskLabel(mask) {{
  const parts = [];
  for (let g = 1; g <= 4; g++) if (mask & (1 << (g - 1))) parts.push(`G${{g}}`);
  return `Groups=${{mask}} (${{parts.join("+") || "none"}})`;
}}

function updateOvCountLabel() {{
  const el = document.getElementById("ovCount");
  if (!el) return;
  const ovCnt = Object.keys(overrides).length;
  const isDirty = hasGroupUnsavedEdits(ACTIVE_GROUP);
  const otherDirty = getDirtyGroupsList().filter(g => g !== ACTIVE_GROUP);
  const meta = draftMeta[String(ACTIVE_GROUP)] || {{ has_draft: false, saved_at: "" }};
  const otherDrafts = getDraftGroupsList().filter(g => g !== ACTIVE_GROUP);
  const parts = [];
  if (isDirty) parts.push(`<span class="dirty-dot">● Unsaved studio edits</span>`);
  else if (otherDirty.length) parts.push(`<span class="dirty-dot">● Unsaved edits (${{otherDirty.map(g => 'G' + g).join(', ')}})</span>`);
  parts.push(`${{ovCnt}} override(s)`);
  if (isDirty && otherDirty.length) parts.push(`Also unsaved: ${{otherDirty.map(g => 'G' + g).join(', ')}}`);
  if (meta.has_draft) parts.push(`Draft saved${{meta.saved_at ? ' (' + meta.saved_at + ')' : ''}}`);
  if (otherDrafts.length) parts.push(`Drafts: ${{otherDrafts.map(g => 'G' + g).join(', ')}}`);
  el.innerHTML = parts.join(" · ");
}}

function queueOverride(c) {{
  if (!c) return;
  updateActivationSegments();
  syncPrimaryActivationPoint(c);
  const motionFlags = parseInt(document.getElementById("ovFlags").value, 10) || 0;
  const autoZoomBit = document.getElementById("ovAutoZoom").checked ? 1 : 0;
  const chaseBit = document.getElementById("ovChasePath").checked ? 2 : 0;
  const flags1Val = (motionFlags & ~3) | autoZoomBit | chaseBit;
  const fovVal = parseFloat(document.getElementById("ovFov").value) || c.fov;
  const minFovVal = parseFloat(document.getElementById("ovMinFov").value) || c.min_fov || 5.0;
  const maxZoomVal = parseFloat(document.getElementById("ovMaxZoom").value);
  const clipFarVal = parseFloat(document.getElementById("ovClipFar").value);
  if (!Number.isFinite(clipFarVal) || clipFarVal < 100 || clipFarVal > 1000000) {{
    document.getElementById("ovClipFar").setCustomValidity("Enter a distance between 100 and 1,000,000 meters.");
    document.getElementById("ovClipFar").reportValidity();
    return;
  }}
  document.getElementById("ovClipFar").setCustomValidity("");
  c.fov = fovVal;
  c.min_fov = minFovVal;
  c.max_zoom = Number.isNaN(maxZoomVal) ? (c.max_zoom ?? 0.10) : maxZoomVal;
  c.clip_far = clipFarVal;
  c.flags1 = flags1Val;
  c.type = document.getElementById("ovType").value;
  const ov = {{
    dx: parseFloat(document.getElementById("ovDx").value) || 0,
    dy: parseFloat(document.getElementById("ovDy").value) || 0,
    dz: parseFloat(document.getElementById("ovDz").value) || 0,
    fov: fovVal,
    min_fov: minFovVal,
    max_zoom: c.max_zoom,
    clip_far: clipFarVal,
    type: c.type,
    flags1: flags1Val,
    groups_mask: c.groups_mask || (1 << (ACTIVE_GROUP - 1)),
    act_wp: c.act_wp,
    activation_points: getActivationPoints(c).map(point => ({{
      act: [...point.act], rad: point.rad, act_wp: point.act_wp
    }})),
    aim: c.aim,
    movement_rate: parseFloat(document.getElementById("ovMovRate").value) || 0,
    flightpath_anchors: c.anchors || [],
  }};
  overrides[c.name] = {{ ...(overrides[c.name] || {{}}), ...ov }};
  syncCameraAcrossGroups(c.name, ACTIVE_GROUP);
  updateOvCountLabel();
}}

function getFilteredRows() {{
  const q = searchQ.toLowerCase();
  let rows = cams.filter(c => {{
    const hasFp = (c.ctrl_pts && c.ctrl_pts.length >= 2) || (c.anchors && c.anchors.length >= 2);
    const mask = c.groups_mask || (1 << (ACTIVE_GROUP - 1));
    const isShared = (mask & (mask - 1)) !== 0;
    if (filterMode === "hp" && !c.is_hp) return false;
    if (filterMode === "static" && c.type !== "StaticCam") return false;
    if (filterMode === "fp" && !hasFp) return false;
    if (filterMode === "heli" && c.tier !== "helicam") return false;
    if (filterMode === "shared" && !isShared) return false;
    if (filterMode === "crowd" && c.tier !== "crowd") return false;
    if (filterMode === "swap" && !c.has_swap_risk) return false;
    if (q && !(c.name.toLowerCase().includes(q) || String(c.km).includes(q) || (c.tier || "").toLowerCase().includes(q))) return false;
    return true;
  }});
  if (filterMode === "tight") rows = [...rows].sort((a,b) => a.hp_clr - b.hp_clr);
  return rows;
}}

function renderList() {{
  const el = document.getElementById("camList");
  const rows = getFilteredRows();

  el.innerHTML = rows.map(c => {{
    const hasFp = (c.ctrl_pts && c.ctrl_pts.length >= 2);
    const isHeli = c.tier === "helicam";
    const isZoom = (c.flags1 & 1) !== 0;
    const isChase = (c.flags1 & 2) !== 0;
    const isDel = Boolean(overrides[c.name]?.delete);
    const mask = c.groups_mask || (1 << (ACTIVE_GROUP - 1));
    const isShared = (mask & (mask - 1)) !== 0;
    const gNames = [1,2,3,4].filter(g => mask & (1<<(g-1))).map(g => `G${{g}}`).join("+");
    const isPrim = c.idx === selectedIdx;
    const isMulti = selectedIdxs.has(c.idx) && !isPrim;
    const motionF = c.flags1 & ~3;
    return `
    <div class="item ${{isPrim ? 'sel' : (isMulti ? 'multi-sel' : '')}} ${{isDel ? 'is-del' : ''}}" data-camera-idx="${{c.idx}}" tabindex="${{isPrim ? 0 : -1}}" onclick="handleSidebarCamClick(${{c.idx}}, event)" onkeydown="handleSidebarCamKeydown(${{c.idx}}, event)">
      <div class="top">
        <span>${{c.name}} <span style="color:#8b949e;font-weight:400;">km ${{c.km.toFixed(2)}}</span></span>
        <span>
          ${{isDel ? '<span class="badge b-del">DEL</span>' : ''}}
          ${{!isDel && c.has_swap_risk ? '<span class="badge b-swap" title="Activation swap risk">SWAP</span>' : ''}}
          ${{c.type === "StaticCam" ? '<span class="badge b-static">STATIC</span>' : ''}}
          ${{isHeli ? '<span class="badge b-heli">HELI</span>' : (hasFp ? '<span class="badge b-fp">FLIGHT</span>' : '')}}
          ${{hasFp && isChase ? '<span class="badge b-zoom">CHASE</span>' : ''}}
          ${{isZoom ? '<span class="badge b-zoom">ZOOM</span>' : ''}}
          ${{isShared ? `<span class="badge b-shared">${{gNames}}</span>` : ''}}
          ${{c.is_hp ? '<span class="badge b-hp">HP</span>' : ''}}
          ${{c.tier === "crowd" ? '<span class="badge b-crowd">CROWD</span>' : ''}}
          ${{motionF ? `<span class="badge b-flag">F=${{motionF}}</span>` : ''}}
        </span>
      </div>
      <div class="sub">dy_g=${{c.dy_g >= 0 ? '+' : ''}}${{c.dy_g}}m · lat=${{c.h_dist}}m · FOV=${{c.fov}}° · actR=${{c.rad}}m · fol=${{c.fol_hits ?? 0}}</div>
    </div>`;
  }}).join("");
}}

function handleCamClick(idx, ev = null, doFocus = true) {{
  if (!selectingFromCircuitPlayback) {{
    stopCircuitPlayback();
    circuitCarWpOverride = null;
    circuitCamFracOverride = null;
  }}
  if (!cams.length || idx < 0 || idx >= cams.length) {{
    selectedIdxs = new Set();
    selectCam(-1, false);
    return;
  }}
  const ctrl = ev && (ev.ctrlKey || ev.metaKey);
  const shift = ev && ev.shiftKey;
  if (ctrl) {{
    if (selectedIdxs.has(idx)) {{
      if (selectedIdxs.size > 1) {{
        selectedIdxs.delete(idx);
        if (selectedIdx === idx) idx = [...selectedIdxs][selectedIdxs.size - 1];
        else idx = selectedIdx;
      }}
    }} else {{
      selectedIdxs.add(idx);
    }}
    lastPivotIdx = idx;
    selectCam(idx, false, true);
  }} else if (shift && cams.length) {{
    const rows = getFilteredRows().map(r => r.idx);
    const a = rows.indexOf(lastPivotIdx);
    const b = rows.indexOf(idx);
    if (a >= 0 && b >= 0) {{
      const lo = Math.min(a, b), hi = Math.max(a, b);
      selectedIdxs = new Set(rows.slice(lo, hi + 1));
    }} else {{
      selectedIdxs.add(idx);
    }}
    selectCam(idx, false, true);
  }} else {{
    selectedIdxs = new Set([idx]);
    lastPivotIdx = idx;
    selectCam(idx, doFocus, false);
  }}
}}
window.handleCamClick = handleCamClick;

function focusCameraRow(idx) {{
  const row = document.querySelector(`#camList .item[data-camera-idx="${{idx}}"]`);
  if (row) row.focus();
}}

function handleSidebarCamClick(idx, ev) {{
  handleCamClick(idx, ev, true);
  focusCameraRow(idx);
}}

function handleSidebarCamKeydown(idx, ev) {{
  if (ev.key === "Enter" || ev.key === " ") {{
    ev.preventDefault();
    handleCamClick(idx, ev, true);
    focusCameraRow(idx);
    return;
  }}
  if (!ev.shiftKey || (ev.key !== "ArrowUp" && ev.key !== "ArrowDown")) return;
  const rows = getFilteredRows().map(c => c.idx);
  const currentPos = rows.indexOf(idx);
  if (currentPos < 0 || !rows.length) return;
  ev.preventDefault();
  ev.stopPropagation();

  let anchorPos = rows.indexOf(lastPivotIdx);
  if (anchorPos < 0) {{
    lastPivotIdx = idx;
    anchorPos = currentPos;
  }}
  const nextPos = Math.max(0, Math.min(rows.length - 1, currentPos + (ev.key === "ArrowDown" ? 1 : -1)));
  if (nextPos === currentPos) return;

  const lo = Math.min(anchorPos, nextPos);
  const hi = Math.max(anchorPos, nextPos);
  selectedIdxs = new Set(rows.slice(lo, hi + 1));
  const nextIdx = rows[nextPos];
  selectCam(nextIdx, false, true);
  focusCameraRow(nextIdx);
}}

function renderBulkInspector() {{
  const selCams = [...selectedIdxs].map(i => cams[i]).filter(Boolean);
  document.getElementById("bulkCountLabel").textContent = `${{selCams.length}} cameras selected`;
  document.getElementById("btnRegenSelected").textContent = `Regenerate Selected (${{selCams.length}})`;
  const bulkSwapBtn = document.getElementById("btnBulkResolveSwap");
  if (bulkSwapBtn) {{
    const riskCams = selCams.filter(c => !overrides[c.name]?.delete && c.has_swap_risk);
    bulkSwapBtn.style.display = riskCams.length > 0 ? "inline-block" : "none";
    bulkSwapBtn.textContent = `Auto-Resolve Swap Risks (${{riskCams.length}})`;
  }}
  document.querySelectorAll(".bulk-grp-chk").forEach(chk => {{
    const g = parseInt(chk.dataset.g, 10);
    const bit = 1 << (g - 1);
    const cnt = selCams.filter(c => ((c.groups_mask || (1 << (ACTIVE_GROUP - 1))) & bit) !== 0).length;
    chk.checked = cnt === selCams.length;
    chk.indeterminate = cnt > 0 && cnt < selCams.length;
  }});
  const bkClipFarEl = document.getElementById("bkClipFar");
  if (bkClipFarEl) {{
    if (!selCams.length) {{
      bkClipFarEl.placeholder = "(Keep)";
    }} else {{
      const clipVals = new Set(selCams.map(c => Number(overrides[c.name]?.clip_far ?? c.clip_far ?? 10000)));
      if (clipVals.size === 1) {{
        const [onlyVal] = clipVals;
        bkClipFarEl.placeholder = `${{Number.isFinite(onlyVal) ? onlyVal : 10000}} (Keep)`;
      }} else {{
        bkClipFarEl.placeholder = "Mixed (Keep)";
      }}
    }}
  }}
}}

function resetBulkClipFarInput() {{
  const bkClipFarEl = document.getElementById("bkClipFar");
  if (bkClipFarEl) {{
    bkClipFarEl.value = "";
    bkClipFarEl.setCustomValidity("");
  }}
}}

function selectCam(idx, doFocus, preserveMulti = false, actPointIdx = 0) {{
  if (pending3dEdit && cams[idx]?.name !== pending3dEdit.camName) {{
    discardPending3dEdit(false);
  }}
  lookDragging = false;
  lookDragged = false;
  manualWheelFov = false;
  setFreeLook(false);
  const footer = document.getElementById("inspectorFooter");
  footer.style.display = DATA.loaded ? "block" : "none";

  if (!cams.length || idx < 0 || idx >= cams.length) {{
    selectedIdxs = new Set();
    lastBulkSelKey = "";
    resetBulkClipFarInput();
    document.getElementById("inspectorBody").style.display = "none";
    document.getElementById("bulkInspectorBody").style.display = "none";
    document.getElementById("selTitle").textContent = DATA.loaded ? "No Cameras in Group" : "Select a Track";
    document.getElementById("selSub").textContent = DATA.loaded ? "Click Regenerate... or + New Flightpath Cam" : "Use the Track Picker modal to open any track";
    renderList(); draw();
    if (DATA.track_xyz && DATA.track_xyz.length) {{
      loadLocalGmtMeshAt(DATA.track_xyz[0], `${{DATA.slug || 'track'}}_wp0`);
    }} else {{
      renderPeek();
    }}
    return;
  }}

  selectedIdx = idx;
  selectedActivationPointIdx = Math.max(0, Number(actPointIdx) || 0);
  if (!preserveMulti) {{
    selectedIdxs = new Set([idx]);
    lastPivotIdx = idx;
  }} else if (!selectedIdxs.has(idx)) {{
    selectedIdxs.add(idx);
  }}
  selectedAnchorIdx = -1;
  const c = cams[idx];

  if (selectedIdxs.size > 1) {{
    const bulkSelKey = `${{ACTIVE_GROUP}}:${{[...selectedIdxs].map(i => cams[i]?.name ?? i).sort().join(",")}}`;
    if (bulkSelKey !== lastBulkSelKey) {{
      lastBulkSelKey = bulkSelKey;
      resetBulkClipFarInput();
    }}
    document.getElementById("inspectorBody").style.display = "none";
    document.getElementById("bulkInspectorBody").style.display = "block";
    document.getElementById("selTitle").textContent = `${{selectedIdxs.size}} Cameras Selected`;
    document.getElementById("selSub").textContent = `Previewing ${{c.name}} · LCtrl+Click to toggle selection`;
    renderBulkInspector();
  }} else {{
    lastBulkSelKey = "";
    resetBulkClipFarInput();
    document.getElementById("bulkInspectorBody").style.display = "none";
    document.getElementById("inspectorBody").style.display = "block";
    document.getElementById("selTitle").textContent = c.name;
    document.getElementById("selSub").textContent = `${{c.type}} · km ${{c.km.toFixed(3)}} · ${{c.tier}} · Group ${{ACTIVE_GROUP}}`;
  }}

  updateSelectedMetrics(c);
  const ov = overrides[c.name] || {{}};
  if (typeof c._live_ground_y !== "number") {{
    if (Math.abs(ov.dx || 0) < 1e-3 && Math.abs(ov.dz || 0) < 1e-3) {{
      c._live_ground_y = Number((c.pos[1] - (c.dy_g ?? 0)).toFixed(3));
    }} else {{
      const effP = getCameraWorldPos(c);
      fetchGroundY(effP[0], effP[2], effP[1] - (c.dy_g ?? 2.0)).then(gy => {{
        c._live_ground_y = gy;
        if (cams[selectedIdx]?.name === c.name) updateSelectedMetrics(c);
      }});
    }}
  }}
  const f1 = ov.flags1 ?? c.flags1 ?? 0;
  document.getElementById("ovDx").value = ov.dx ?? 0;
  document.getElementById("ovDy").value = ov.dy ?? 0;
  document.getElementById("ovDz").value = ov.dz ?? 0;
  document.getElementById("ovFov").value = ov.fov ?? c.fov;
  document.getElementById("ovMinFov").value = ov.min_fov ?? c.min_fov ?? 5.0;
  document.getElementById("ovMaxZoom").value = ov.max_zoom ?? c.max_zoom ?? 0.10;
  document.getElementById("ovClipFar").value = ov.clip_far ?? c.clip_far ?? 10000;
  document.getElementById("ovType").value = ov.type ?? c.type;
  document.getElementById("ovFlags").value = String(f1 & ~3);
  document.getElementById("ovAutoZoom").checked = Boolean(f1 & 1);
  document.getElementById("ovChasePath").checked = Boolean(f1 & 2);
  updateMovRateLabel();
  updateActivationPointInspector(c);
  document.getElementById("ovMovRate").value = ov.movement_rate ?? c.mov_rate ?? 0;

  const mask = ov.groups_mask ?? c.groups_mask ?? (1 << (ACTIVE_GROUP - 1));
  c.groups_mask = mask;
  document.querySelectorAll(".grp-chk").forEach(chk => {{
    const g = parseInt(chk.dataset.g, 10);
    chk.checked = Boolean(mask & (1 << (g - 1)));
  }});
  document.getElementById("grpMaskLabel").textContent = formatMaskLabel(mask);
  renderAnchorTable(c);
  renderList();
  if (doFocus) focusCam(c); else draw();
  loadLocalGmtMeshAt(getCameraWorldPos(c), c.name);
}}

// Group sharing checkboxes (single cam)
document.querySelectorAll(".grp-chk").forEach(chk => chk.addEventListener("change", () => {{
  const c = cams[selectedIdx];
  if (!c) return;
  const prevIdx = selectedIdx;
  const camName = c.name;
  let mask = 0;
  document.querySelectorAll(".grp-chk").forEach(x => {{
    if (x.checked) mask |= (1 << (parseInt(x.dataset.g, 10) - 1));
  }});
  if (mask === 0) {{
    mask = 1 << (ACTIVE_GROUP - 1);
    chk.checked = true;
  }}
  c.groups_mask = mask;
  document.getElementById("grpMaskLabel").textContent = formatMaskLabel(mask);
  queueOverride(c);
  const stillInActive = Boolean(mask & (1 << (ACTIVE_GROUP - 1)));
  updateSwapRisk();
  commitHistory("Share camera groups");
  refreshHeaderAndSummary();
  if (!stillInActive) {{
    const nextIdx = cams.length ? Math.min(prevIdx, cams.length - 1) : -1;
    selectCam(nextIdx, false);
  }} else {{
    const curIdx = cams.findIndex(x => x.name === camName);
    if (curIdx >= 0) selectedIdx = curIdx;
    renderList();
    draw();
  }}
  renderPeek();
}}));

// Bulk inspector actions
document.querySelectorAll(".bulk-grp-chk").forEach(chk => chk.addEventListener("change", () => {{
  const g = parseInt(chk.dataset.g, 10);
  const bit = 1 << (g - 1);
  const turnOn = chk.checked;
  const selNames = [...selectedIdxs].map(i => cams[i]?.name).filter(Boolean);
  for (const name of selNames) {{
    const c = cams.find(x => x.name === name);
    if (!c) continue;
    let mask = c.groups_mask || (1 << (ACTIVE_GROUP - 1));
    mask = turnOn ? (mask | bit) : (mask & ~bit);
    if (mask === 0) mask = 1 << (ACTIVE_GROUP - 1);
    c.groups_mask = mask;
    overrides[c.name] = {{ ...(overrides[c.name] || {{}}), groups_mask: mask }};
    syncCameraAcrossGroups(c.name, ACTIVE_GROUP);
  }}
  const remainingIdxs = new Set();
  for (const name of selNames) {{
    const idx = cams.findIndex(x => x.name === name);
    if (idx >= 0) remainingIdxs.add(idx);
  }}
  selectedIdxs = remainingIdxs;
  if (selectedIdxs.size === 0 && cams.length) {{
    selectedIdxs = new Set([0]);
  }}
  updateSwapRisk();
  commitHistory("Bulk share groups");
  updateOvCountLabel();
  if (selectedIdxs.size > 1) {{
    renderBulkInspector();
  }} else {{
    selectCam(cams.length ? (remainingIdxs.size ? [...remainingIdxs][0] : 0) : -1, false);
  }}
  refreshHeaderAndSummary();
  renderList();
  draw();
  renderPeek();
}}));

document.getElementById("btnSelVisible").addEventListener("click", () => {{
  const rows = getFilteredRows();
  if (!rows.length) return;
  selectedIdxs = new Set(rows.map(r => r.idx));
  selectCam(rows[0].idx, false, true);
}});
document.getElementById("btnSelectAll").addEventListener("click", () => {{
  if (!cams.length) return;
  selectedIdxs = new Set(cams.map(c => c.idx));
  lastPivotIdx = cams[0].idx;
  selectCam(cams[0].idx, false, true);
}});
document.getElementById("btnClearSel").addEventListener("click", () => {{
  if (cams.length) selectCam(selectedIdx >= 0 && selectedIdx < cams.length ? selectedIdx : 0, false, false);
}});
document.getElementById("btnBulkDel").addEventListener("click", () => {{
  for (const idx of selectedIdxs) {{
    const c = cams[idx];
    if (c) {{
      overrides[c.name] = {{ ...(overrides[c.name] || {{}}), delete: true }};
      syncCameraAcrossGroups(c.name, ACTIVE_GROUP);
    }}
  }}
  updateSwapRisk();
  commitHistory("Bulk delete cameras");
  refreshHeaderAndSummary();
  if (cams[selectedIdx]) updateActivationPointInspector(cams[selectedIdx]);
  renderList();
  draw();
  renderPeek();
}});
document.getElementById("btnBulkRestore").addEventListener("click", () => {{
  const seenNames = new Set();
  let addTrack = 0;
  let addStatic = 0;
  for (const idx of selectedIdxs) {{
    const c = cams[idx];
    if (!c || !overrides[c.name]?.delete || seenNames.has(c.name)) continue;
    seenNames.add(c.name);
    const effType = (overrides[c.name]?.type || c.type || "TrackingCam") === "StaticCam" ? "StaticCam" : "TrackingCam";
    if (effType === "StaticCam") addStatic += 1;
    else addTrack += 1;
  }}
  if (addTrack > 0 && !confirmCameraPoolLimit("TrackingCam", addTrack)) return;
  if (addStatic > 0 && !confirmCameraPoolLimit("StaticCam", addStatic)) return;
  for (const idx of selectedIdxs) {{
    const c = cams[idx];
    if (c && overrides[c.name]) {{
      overrides[c.name].delete = false;
      syncCameraAcrossGroups(c.name, ACTIVE_GROUP);
    }}
  }}
  updateSwapRisk();
  commitHistory("Bulk restore cameras");
  refreshHeaderAndSummary();
  if (cams[selectedIdx]) updateActivationPointInspector(cams[selectedIdx]);
  renderList();
  draw();
  renderPeek();
}});
document.getElementById("btnBulkClearFp").addEventListener("click", () => {{
  for (const idx of selectedIdxs) {{
    const c = cams[idx];
    if (!c) continue;
    c.anchors = [];
    c.ctrl_pts = [];
    c.mov_rate = 0;
    overrides[c.name] = {{ ...(overrides[c.name] || {{}}), flightpath_anchors: [], movement_rate: 0 }};
    syncCameraAcrossGroups(c.name, ACTIVE_GROUP);
  }}
  commitHistory("Bulk clear flightpaths");
  refreshHeaderAndSummary();
  renderList();
  draw();
  renderPeek();
}});
document.getElementById("bkClipFar").addEventListener("input", e => e.target.setCustomValidity(""));
document.getElementById("btnApplyBulk").addEventListener("click", () => {{
  const bkType = document.getElementById("bkType").value;
  const bkFovRaw = document.getElementById("bkFov").value.trim();
  const bkZoom = document.getElementById("bkZoom").value;
  const bkMinFovRaw = document.getElementById("bkMinFov").value.trim();
  const bkMaxZoomRaw = document.getElementById("bkMaxZoom").value.trim();
  const bkFlagsRaw = document.getElementById("bkFlags").value;
  const bkChase = document.getElementById("bkChase").value;
  const bkDy = parseFloat(document.getElementById("bkDy").value) || 0;
  const bkClipFarEl = document.getElementById("bkClipFar");
  if (bkClipFarEl && bkClipFarEl.validity && bkClipFarEl.validity.badInput) {{
    bkClipFarEl.setCustomValidity("Enter a distance between 100 and 1,000,000 meters.");
    bkClipFarEl.reportValidity();
    return;
  }}
  const bkClipFarRaw = bkClipFarEl ? bkClipFarEl.value.trim() : "";
  let bkClipFarVal = null;
  if (bkClipFarRaw !== "") {{
    bkClipFarVal = Number(bkClipFarRaw);
    if (!Number.isFinite(bkClipFarVal) || bkClipFarVal < 100 || bkClipFarVal > 1000000) {{
      bkClipFarEl.setCustomValidity("Enter a distance between 100 and 1,000,000 meters.");
      bkClipFarEl.reportValidity();
      return;
    }}
    bkClipFarEl.setCustomValidity("");
  }}

  for (const idx of selectedIdxs) {{
    const c = cams[idx];
    if (!c) continue;
    const ov = {{ ...(overrides[c.name] || {{}}) }};
    if (bkType) {{ c.type = bkType; ov.type = bkType; }}
    if (bkFovRaw !== "") {{ c.fov = parseFloat(bkFovRaw) || c.fov; ov.fov = c.fov; }}
    if (bkMinFovRaw !== "") {{ c.min_fov = parseFloat(bkMinFovRaw) || 5.0; ov.min_fov = c.min_fov; }}
    if (bkMaxZoomRaw !== "") {{
      const mz = parseFloat(bkMaxZoomRaw);
      if (!Number.isNaN(mz)) {{ c.max_zoom = mz; ov.max_zoom = mz; }}
    }}
    if (bkClipFarVal !== null) {{
      c.clip_far = bkClipFarVal;
      ov.clip_far = bkClipFarVal;
    }}
    let f1 = ov.flags1 ?? c.flags1 ?? 0;
    if (bkFlagsRaw !== "") f1 = ((parseInt(bkFlagsRaw, 10) || 0) & ~3) | (f1 & 3);
    if (bkZoom === "1") f1 |= 1;
    else if (bkZoom === "0") f1 &= ~1;
    if (bkChase === "2") f1 |= 2;
    else if (bkChase === "0") f1 &= ~2;
    c.flags1 = f1;
    ov.flags1 = f1;
    if (Math.abs(bkDy) > 1e-4) {{
      c.pos = [c.pos[0], Number((c.pos[1] + bkDy).toFixed(3)), c.pos[2]];
      c.dy_g = Number((c.dy_g + bkDy).toFixed(2));
      c.dy_r = Number((c.dy_r + bkDy).toFixed(2));
      ov.dy = (ov.dy || 0) + bkDy;
    }}
    overrides[c.name] = ov;
    syncCameraAcrossGroups(c.name, ACTIVE_GROUP);
  }}
  document.getElementById("bkDy").value = 0;
  resetBulkClipFarInput();
  commitHistory("Bulk edit cameras");
  renderBulkInspector();
  refreshHeaderAndSummary();
  renderList();
  draw();
  renderPeek();
}});
document.getElementById("btnRegenSelected").addEventListener("click", () => openRegenWizard("selected"));
document.getElementById("btnBulkResolveSwap").addEventListener("click", () => {{
  const riskNames = [...selectedIdxs]
    .map(i => cams[i])
    .filter(c => c && !overrides[c.name]?.delete && c.has_swap_risk)
    .map(c => c.name);
  if (riskNames.length) autoResolveSelectedSwaps(riskNames);
}});

function resolveSwapsOfflineJS(targetNames) {{
  const targetSet = new Set(targetNames);
  const n = (DATA.track_wp_xyz || []).length;
  const totalLen = DATA.track_len_exact_m || DATA.track_len_m || 1;
  if (!n || !DATA.track_s?.length) return {{ ok: true, resolved: true, expanded_to_peers: false, adjusted_cameras: [], remaining_conflicts: 0, updates: [] }};

  const orig = cams.map(c => getActivationPoints(c).map(pt => ({{ wp: ((Math.round(pt.act_wp) % n) + n) % n, rad: Number(pt.rad) || 14.0 }})));

  function countTarget(focusSet) {{
    updateSwapRisk();
    let cnt = 0;
    for (const c of cams) {{
      if (overrides[c.name]?.delete || !focusSet.has(c.name)) continue;
      for (const pt of getActivationPoints(c)) if (pt.swap_risk) cnt++;
    }}
    return cnt;
  }}

  function solveSet(movableSet) {{
    const focusSet = new Set([...targetSet, ...movableSet]);
    let bestCnt = countTarget(focusSet);
    const wpStep = Math.max(1, Math.round(10.0 / Math.max(1.0, DATA.wp_step_m || 5.0)));
    for (let rnd = 0; rnd < 3 && bestCnt > 0; rnd++) {{
      let changed = false;
      const order = [];
      for (const c of cams) {{
        if (overrides[c.name]?.delete) continue;
        const pts = getActivationPoints(c);
        for (let pi = 0; pi < pts.length; pi++) {{
          const wp = ((Math.round(pts[pi].act_wp) % n) + n) % n;
          order.push({{ c, pt: pts[pi], pi, wp, s: DATA.track_s[wp] || 0 }});
        }}
      }}
      order.sort((a, b) => a.s - b.s || a.c.idx - b.c.idx || a.pi - b.pi);
      for (let oi = 0; oi < order.length; oi++) {{
        const item = order[oi];
        if (!movableSet.has(item.c.name)) continue;
        const prevS = order[(oi - 1 + order.length) % order.length].s;
        const nextS = order[(oi + 1) % order.length].s;
        const gapBwd = ((item.s - prevS) + totalLen) % totalLen || totalLen * 0.5;
        const gapFwd = ((nextS - item.s) + totalLen) % totalLen || totalLen * 0.5;
        const maxBwd = Math.max(0, Math.min(140, gapBwd - Math.min(20, 0.25 * gapBwd)));
        const maxFwd = Math.max(0, Math.min(140, gapFwd - Math.min(20, 0.25 * gapFwd)));
        const bwdWps = Math.floor(maxBwd / Math.max(1.0, DATA.wp_step_m || 5.0));
        const fwdWps = Math.floor(maxFwd / Math.max(1.0, DATA.wp_step_m || 5.0));
        const savedWp = item.pt.act_wp, savedAct = [...item.pt.act], savedRad = item.pt.rad;
        let bestChoice = {{ wp: savedWp, rad: savedRad, cnt: bestCnt }};
        for (let rel = -bwdWps; rel <= fwdWps; rel += wpStep) {{
          const wpC = ((savedWp + rel) % n + n) % n;
          for (const radC of [savedRad, 6.0, 9.0, 12.0]) {{
            item.pt.act_wp = wpC;
            item.pt.act = wpPoint(wpC);
            item.pt.rad = radC;
            const cCnt = countTarget(focusSet);
            if (cCnt < bestChoice.cnt) bestChoice = {{ wp: wpC, rad: radC, cnt: cCnt }};
          }}
        }}
        item.pt.act_wp = bestChoice.wp;
        item.pt.act = wpPoint(bestChoice.wp);
        item.pt.rad = bestChoice.rad;
        if (bestChoice.cnt < bestCnt) {{ bestCnt = bestChoice.cnt; changed = true; }}
        else {{ item.pt.act_wp = savedWp; item.pt.act = savedAct; item.pt.rad = savedRad; }}
      }}
      if (!changed) break;
    }}
    return bestCnt;
  }}

  let rem = solveSet(new Set(targetSet));
  let expanded = false;
  if (rem > 0) {{
    updateSwapRisk();
    const peers = new Set(targetSet);
    for (const c of cams) {{
      if (!targetSet.has(c.name) || overrides[c.name]?.delete) continue;
      for (const pt of getActivationPoints(c)) {{
        if (pt.swap_risk?.peers) for (const p of pt.swap_risk.peers) peers.add(p);
      }}
    }}
    if (peers.size > targetSet.size) {{
      expanded = true;
      rem = solveSet(peers);
    }}
  }}
  const updates = [];
  for (let ci = 0; ci < cams.length; ci++) {{
    const pts = getActivationPoints(cams[ci]);
    for (let pi = 0; pi < pts.length; pi++) {{
      const o = orig[ci][pi];
      if (pts[pi].act_wp !== o.wp || Math.abs(pts[pi].rad - o.rad) > 1e-3) {{
        updates.push({{ camera: cams[ci].name, point_idx: pi, act_wp: pts[pi].act_wp, act: [...pts[pi].act], rad: pts[pi].rad }});
      }}
    }}
  }}
  return {{
    ok: true,
    resolved: rem === 0,
    expanded_to_peers: expanded,
    adjusted_cameras: [...new Set(updates.map(u => u.camera))].sort(),
    remaining_conflicts: rem,
    updates,
  }};
}}

async function autoResolveSelectedSwaps(targetNames) {{
  if (!DATA.loaded || !targetNames?.length) return;
  const statusEl = document.getElementById("ovCount");
  statusEl.textContent = "Resolving activation swap risk chronologically...";
  let res;
  if (location.protocol === "file:") {{
    res = resolveSwapsOfflineJS(targetNames);
  }} else {{
    try {{
      const r = await fetch("/api/resolve-swaps", {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify({{
          group: ACTIVE_GROUP,
          cameras: stripTransientRiskFromCams(cams),
          overrides,
          target_cameras: targetNames,
        }}),
      }});
      res = await r.json();
      if (!r.ok || !res.ok) {{
        statusEl.innerHTML = `<span style="color:#f85149;">Auto-resolve error: ${{res.error || r.status}}</span>`;
        return;
      }}
    }} catch (err) {{
      statusEl.innerHTML = `<span style="color:#f85149;">Auto-resolve error: ${{err}}</span>`;
      return;
    }}
  }}

  const updates = res.updates || [];
  if (updates.length) {{
    const camByName = new Map(cams.map(c => [c.name, c]));
    for (const u of updates) {{
      const cam = camByName.get(u.camera);
      if (!cam) continue;
      const pts = getActivationPoints(cam);
      const pt = pts[u.point_idx];
      if (!pt) continue;
      pt.act_wp = u.act_wp;
      pt.act = [...u.act];
      pt.rad = u.rad;
      syncPrimaryActivationPoint(cam);
      overrides[cam.name] = {{
        ...(overrides[cam.name] || {{}}),
        act_wp: cam.act_wp,
        activation_points: pts.map(p => ({{ act: [...p.act], rad: p.rad, act_wp: p.act_wp }})),
      }};
      syncCameraAcrossGroups(cam.name, ACTIVE_GROUP);
    }}
    updateActivationSegments();
    commitHistory("Auto-resolve swap risk");
    refreshHeaderAndSummary();
    if (cams[selectedIdx]) {{
      updateActivationPointInspector(cams[selectedIdx]);
      updateSelectedMetrics(cams[selectedIdx]);
    }}
    if (selectedIdxs.size > 1) renderBulkInspector();
    renderList();
    draw();
    renderPeek();
  }}
  const adj = (res.adjusted_cameras || []).join(", ");
  if (res.resolved) {{
    statusEl.innerHTML = `<span style="color:#3fb950;">Auto-resolved swap risk${{adj ? ' (adjusted: ' + adj + ')' : ''}}</span>`;
  }} else {{
    statusEl.innerHTML = `<span style="color:#d29922;">Reduced swap risk (${{res.remaining_conflicts}} remaining${{adj ? '; adjusted: ' + adj : ''}})</span>`;
  }}
}}

// Switch group
document.querySelectorAll(".gbtn").forEach(b => b.addEventListener("click", async () => {{
  const g = parseInt(b.dataset.g, 10);
  if (g === ACTIVE_GROUP) return;
  discardPending3dEdit(false);
  stopCircuitPlayback();
  circuitCarWpOverride = null;
  circuitCamFracOverride = null;
  syncActiveHistorySnapshot();
  const key = String(g);
  if (Object.prototype.hasOwnProperty.call(groupCams, key)) {{
    ACTIVE_GROUP = g;
    cams = groupCams[key];
    overrides = groupOverrides[key] || (groupOverrides[key] = {{}});
    updateActivationSegments();
    recomputeGroupCountsFromClient();
    refreshHeaderAndSummary();
    selectCam(cams.length ? 0 : -1, true);
    updateHistoryUI();
    return;
  }}
  if (location.protocol === "file:") return;
  const r = await fetch("/api/switch-group", {{
    method: "POST",
    headers: {{ "Content-Type": "application/json" }},
    body: JSON.stringify({{ group: g }}),
  }});
  if (!r.ok) return;
  const st = await r.json();
  ACTIVE_GROUP = st.active_group;
  GROUP_COUNTS = st.group_counts;
  cams = st.cams || [];
  overrides = st.overrides || {{}};
  draftMeta = buildDraftMetaFromPayload(st, ACTIVE_GROUP);
  groupCams[String(g)] = cams;
  groupOverrides[String(g)] = overrides;
  if (studioHistory.savedIndex >= 0 && studioHistory.stack[studioHistory.savedIndex]) {{
    const savedGroups = studioHistory.stack[studioHistory.savedIndex].groups || {{}};
    if (!savedGroups[String(g)]) {{
      savedGroups[String(g)] = {{
        cams: stripTransientRiskFromCams(cams),
        overrides: cloneOverridesMap(overrides),
      }};
    }}
  }}
  updateSwapRisk();
  syncActiveHistorySnapshot();
  refreshHeaderAndSummary();
  selectCam(cams.length ? 0 : -1, true);
  updateHistoryUI();
}}));

// ======================== 3-STEP REGENERATE WIZARD ========================
let wizStep = 1;
let wizScope = "full";
let wizGroup = ACTIVE_GROUP;
let wizPreset = "tv";
let wizScopeLenM = 2000.0;
let wizSelNames = [];

function presetDefaultsJS(preset, lenM) {{
  const L = Math.max(200, lenM || 2000);
  if (preset === "helicam") {{
    const sp = L < 1600 ? Math.max(220, L / 3) : Math.min(750, Math.max(260, L / Math.max(3, Math.round(L / 650))));
    return {{ label: "Helicam", count: Math.max(2, Math.round(L / sp)), spacing: Math.round(sp), eye: 35.0, staticR: 0, zoomR: 1.0, fpR: 1.0, fpStyle: "crane", heliR: 1.0, heliAlt: 35, heliOff: 24, heliZoom: true, clipFar: DATA.gen_params?.clip_far ?? 10000 }};
  }}
  if (preset === "tv") {{
    const sp = L < 1600 ? Math.max(90, L / 8) : Math.min(340, Math.max(160, L / Math.max(6, Math.round(L / 280))));
    return {{ label: "TV Cameras", count: Math.max(4, Math.round(L / sp)), spacing: Math.round(sp), eye: 6.5, staticR: 0.18, zoomR: 0.50, fpR: 0.10, fpStyle: "crane", heliR: 0.0, heliAlt: 35, heliOff: 24, heliZoom: true, clipFar: DATA.gen_params?.clip_far ?? 10000 }};
  }}
  if (preset === "tv_helicam") {{
    const sp = L < 1600 ? Math.max(90, L / 8) : Math.min(340, Math.max(160, L / Math.max(6, Math.round(L / 280))));
    return {{ label: "TV + Helicam", count: Math.max(4, Math.round(L / sp)), spacing: Math.round(sp), eye: 6.5, staticR: 0.16, zoomR: 0.50, fpR: 0.08, fpStyle: "crane", heliR: 0.30, heliAlt: 35, heliOff: 24, heliZoom: true, clipFar: DATA.gen_params?.clip_far ?? 10000 }};
  }}
  const sp = L < 1600 ? Math.max(85, L / 8) : Math.min(260, Math.max(120, L / Math.max(6, Math.round(L / 240))));
  return {{ label: "Spectator Eye-Level", count: Math.max(4, Math.round(L / sp)), spacing: Math.round(sp), eye: 1.8, staticR: 0.13, zoomR: 0.0, fpR: 0.10, fpStyle: "dolly", heliR: 0.0, heliAlt: 35, heliOff: 24, heliZoom: true, clipFar: DATA.gen_params?.clip_far ?? 10000 }};
}}

function estimateSelectedSpanM() {{
  if (!cams.length || !DATA.track_len_m) return 400;
  const sel = [...selectedIdxs].map(i => cams[i]).filter(Boolean);
  if (!sel.length) return DATA.track_len_m;
  let tot = 0;
  for (const c of sel) tot += Math.max(40, c.vis_m || (DATA.track_len_m / Math.max(1, cams.length)));
  return Math.min(DATA.track_len_m, Math.max(80, tot));
}}

function syncWizVisibility() {{
  const isHeliOnly = wizPreset === "helicam";
  const hasHeli = wizPreset === "helicam" || wizPreset === "tv_helicam";
  document.getElementById("wzEyeWrap").style.display = isHeliOnly ? "none" : "block";
  document.getElementById("wzStaticWrap").style.display = isHeliOnly ? "none" : "block";
  document.getElementById("wzZoomWrap").style.display = isHeliOnly ? "none" : "block";
  document.getElementById("wzFpRatioWrap").style.display = isHeliOnly ? "none" : "block";
  document.getElementById("wzFpStyleWrap").style.display = isHeliOnly ? "none" : "block";
  document.getElementById("wzHeliShareWrap").style.display = wizPreset === "tv_helicam" ? "block" : "none";
  document.getElementById("wzHeliAltWrap").style.display = hasHeli ? "block" : "none";
  document.getElementById("wzHeliOffWrap").style.display = hasHeli ? "block" : "none";
  document.getElementById("wzHeliZoomWrap").style.display = hasHeli ? "flex" : "none";
}}

function applyWizPresetDefaults(preset) {{
  wizPreset = preset;
  document.querySelectorAll(".preset-card").forEach(card => card.classList.toggle("sel", card.dataset.preset === preset));
  const d = presetDefaultsJS(preset, wizScopeLenM);
  const cnt = wizScope === "selected" ? Math.max(preset === "helicam" ? 1 : 1, Math.round(wizScopeLenM / Math.max(40, d.spacing))) : d.count;
  document.getElementById("wzCount").value = cnt;
  document.getElementById("wzSpacing").value = Math.round(wizScopeLenM / Math.max(1, cnt));
  document.getElementById("wzEye").value = d.eye;
  document.getElementById("wzStatic").value = d.staticR;
  document.getElementById("wzZoom").value = d.zoomR;
  document.getElementById("wzFpRatio").value = d.fpR;
  document.getElementById("wzFpStyle").value = d.fpStyle;
  document.getElementById("wzHeliRatio").value = d.heliR;
  document.getElementById("wzHeliAlt").value = d.heliAlt;
  document.getElementById("wzHeliOff").value = d.heliOff;
  document.getElementById("wzHeliZoom").checked = d.heliZoom;
  document.getElementById("wzPathMode").value = DATA.gen_params?.path_move_mode || "chase";
  document.getElementById("wzClipFar").value = d.clipFar;
  syncWizVisibility();
}}

function setWizStep(step) {{
  wizStep = step;
  document.getElementById("wizStep1").style.display = step === 1 ? "block" : "none";
  document.getElementById("wizStep2").style.display = step === 2 ? "block" : "none";
  document.getElementById("wizStep3").style.display = step === 3 ? "block" : "none";
  document.querySelectorAll(".wiz-step").forEach(el => {{
    const s = parseInt(el.dataset.step, 10);
    el.classList.toggle("active", s === step);
    el.classList.toggle("done", s < step);
  }});
  if (step === 3) renderWizSummary();
}}

function renderWizSummary() {{
  const d = presetDefaultsJS(wizPreset, wizScopeLenM);
  const cnt = parseInt(document.getElementById("wzCount").value, 10) || d.count;
  const sp = parseFloat(document.getElementById("wzSpacing").value) || d.spacing;
  const eye = parseFloat(document.getElementById("wzEye").value) || d.eye;
  const hAlt = parseFloat(document.getElementById("wzHeliAlt").value) || 35;
  const zoomR = parseFloat(document.getElementById("wzZoom").value) || 0;
  const stR = parseFloat(document.getElementById("wzStatic").value) || 0;
  const hR = parseFloat(document.getElementById("wzHeliRatio").value) || 0;
  document.getElementById("wzSummary").innerHTML = `
    <div><span>Scope</span><b>${{wizScope === "selected" ? `Selected Sectors (${{wizSelNames.length}} cams, ~${{(wizScopeLenM/1000).toFixed(2)}} km)` : `Full Lap · Group ${{wizGroup}}`}}</b></div>
    <div><span>Preset</span><b>${{d.label}}</b></div>
    <div><span>Target Cameras / Spacing</span><b>${{cnt}} cams · ~${{Math.round(sp)}} m</b></div>
    <div><span>Elevation</span><b>${{wizPreset === "helicam" ? `${{hAlt}} m aerial` : `${{eye}} m`}}${{wizPreset === "tv_helicam" ? ` + ${{hAlt}} m heli` : ""}}</b></div>
    <div><span>Static / Auto-Zoom</span><b>${{wizPreset === "helicam" ? `Helicam Zoom: ${{document.getElementById("wzHeliZoom").checked ? "Light" : "Off"}}` : `${{Math.round(stR*100)}}% Static · ${{Math.round(zoomR*100)}}% Zoom`}}</b></div>
    <div><span>Motion / Helicam Mix</span><b>${{wizPreset === "helicam" ? "100% Helicam Passes" : (wizPreset === "tv_helicam" ? `~${{Math.round(hR*100)}}% Helicam` : `${{document.getElementById("wzFpStyle").value}} (${{Math.round((parseFloat(document.getElementById("wzFpRatio").value)||0)*100)}}%)`)}} · ${{document.getElementById("wzPathMode").value}}</b></div>
    <div><span>Distance Culling</span><b>${{parseFloat(document.getElementById("wzClipFar").value)}} m</b></div>
  `;
}}

function openRegenWizard(scope = "full") {{
  if (!DATA.loaded) return;
  wizScope = scope;
  wizGroup = ACTIVE_GROUP;
  wizSelNames = scope === "selected" ? [...selectedIdxs].map(i => cams[i]?.name).filter(Boolean) : [];
  wizScopeLenM = scope === "selected" ? estimateSelectedSpanM() : (DATA.track_len_m || 2000);
  document.getElementById("wizGroupWrap").style.display = scope === "full" ? "block" : "none";
  document.querySelectorAll(".wiz-gbtn").forEach(b => b.classList.toggle("active", parseInt(b.dataset.g, 10) === wizGroup));
  document.getElementById("wizScopeLabel").textContent = scope === "selected"
    ? `Selected Sector(s): ${{wizSelNames.length}} camera(s) (~${{(wizScopeLenM/1000).toFixed(2)}} km) · Group ${{wizGroup}}`
    : `Full Lap · Group ${{wizGroup}} (${{(DATA.track_len_m/1000).toFixed(2)}} km)`;
  document.getElementById("wzStatus").textContent = "";
  const initPreset = DATA.gen_params?.preset || "tv";
  applyWizPresetDefaults(initPreset);
  setWizStep(1);
  document.getElementById("regenModal").classList.add("open");
}}

let progPollTimer = null;
let progEstPct = 0;

function updateProgressUI(pct, text, modalPrefix) {{
  const pStr = `${{Math.max(2, Math.min(100, pct)).toFixed(1)}}%`;
  const stWrap = document.getElementById("studioProgressWrap");
  const stBar = document.getElementById("studioProgressBar");
  const stTxt = document.getElementById("studioProgressText");
  if (stWrap && stBar && stTxt) {{
    stWrap.classList.add("active");
    stBar.style.width = pStr;
    if (text) stTxt.textContent = text;
  }}
  if (modalPrefix) {{
    const mWrap = document.getElementById(`${{modalPrefix}}ProgWrap`);
    const mFill = document.getElementById(`${{modalPrefix}}ProgFill`);
    const mLine = document.getElementById(`${{modalPrefix}}ProgLine`);
    if (mWrap && mFill && mLine) {{
      mWrap.classList.add("active");
      mFill.style.width = pStr;
      if (text) mLine.textContent = text;
    }}
  }}
}}

function startProgressPoll(initialText, modalPrefix) {{
  stopProgressPoll(false, null);
  progEstPct = 6;
  updateProgressUI(progEstPct, initialText, modalPrefix);
  progPollTimer = setInterval(async () => {{
    progEstPct = Math.min(95, progEstPct + (95 - progEstPct) * 0.04);
    try {{
      const r = await fetch("/api/progress");
      if (r.ok) {{
        const p = await r.json();
        const srvPct = Math.round((Number(p.pct) || 0) * 1000) / 10;
        const pct = Math.max(progEstPct, Math.min(99, srvPct));
        progEstPct = pct;
        const line = (p.detail && String(p.detail).trim()) || (p.stage && String(p.stage).trim()) || initialText;
        updateProgressUI(pct, line, modalPrefix);
        return;
      }}
    }} catch (_e) {{}}
    updateProgressUI(progEstPct, null, modalPrefix);
  }}, 250);
}}

function stopProgressPoll(completed = true, modalPrefix = null) {{
  if (progPollTimer) {{
    clearInterval(progPollTimer);
    progPollTimer = null;
  }}
  const stWrap = document.getElementById("studioProgressWrap");
  if (completed && stWrap && stWrap.classList.contains("active")) {{
    updateProgressUI(100, "Done.", modalPrefix);
    setTimeout(() => {{
      if (!progPollTimer) {{
        stWrap.classList.remove("active");
        if (modalPrefix) document.getElementById(`${{modalPrefix}}ProgWrap`)?.classList.remove("active");
      }}
    }}, 450);
  }} else {{
    stWrap?.classList.remove("active");
    if (modalPrefix) document.getElementById(`${{modalPrefix}}ProgWrap`)?.classList.remove("active");
  }}
}}

async function runWizardGenerate() {{
  if (location.protocol === "file:") {{
    document.getElementById("wzStatus").textContent = "Requires running studio server (rf2-cam-viewer).";
    return;
  }}
  const statusEl = document.getElementById("wzStatus");
  statusEl.style.color = "#58a6ff";
  statusEl.textContent = "Generating cameras & auditing line-of-sight...";
  startProgressPoll("Preparing camera generation...", "wz");
  const body = {{
    group: wizGroup,
    preset: wizPreset,
    scope: wizScope,
    selected_names: wizSelNames,
    cameras: wizScope === "selected" ? cams : undefined,
    target_count: parseInt(document.getElementById("wzCount").value, 10),
    spacing: parseFloat(document.getElementById("wzSpacing").value),
    eye_height: parseFloat(document.getElementById("wzEye").value),
    static_ratio: parseFloat(document.getElementById("wzStatic").value),
    auto_zoom_ratio: parseFloat(document.getElementById("wzZoom").value),
    flightpath_ratio: parseFloat(document.getElementById("wzFpRatio").value),
    flightpath_style: document.getElementById("wzFpStyle").value,
    helicam_ratio: parseFloat(document.getElementById("wzHeliRatio").value),
    heli_altitude: parseFloat(document.getElementById("wzHeliAlt").value),
    heli_offset: parseFloat(document.getElementById("wzHeliOff").value),
    heli_auto_zoom: document.getElementById("wzHeliZoom").checked,
    path_move_mode: document.getElementById("wzPathMode").value,
    clip_far: parseFloat(document.getElementById("wzClipFar").value),
  }};
  try {{
    const r = await fetch("/api/regenerate", {{
      method: "POST",
      headers: {{ "Content-Type": "application/json" }},
      body: JSON.stringify(body),
    }});
    const st = await r.json();
    if (!r.ok) {{
      stopProgressPoll(false, "wz");
      statusEl.style.color = "#f85149";
      statusEl.textContent = st.error || "Regeneration failed";
      return;
    }}
    stopProgressPoll(true, "wz");
    const targetGrp = st.active_group || wizGroup;
    syncActiveHistorySnapshot();
    if (st.groups) {{
      const {{ gc, go }} = initGroupsFromPayload({{ ...st, active_group: targetGrp }});
      groupCams = gc;
      groupOverrides = go;
    }}
    ACTIVE_GROUP = targetGrp;
    GROUP_COUNTS = st.group_counts || GROUP_COUNTS;
    DATA.gen_params = st.gen_params || DATA.gen_params;
    cams = st.cams || groupCams[String(ACTIVE_GROUP)] || [];
    groupCams[String(ACTIVE_GROUP)] = cams;
    if (wizScope === "full") {{
      groupOverrides[String(ACTIVE_GROUP)] = {{}};
    }}
    overrides = groupOverrides[String(ACTIVE_GROUP)] || (groupOverrides[String(ACTIVE_GROUP)] = {{}});
    regenHighlight = new Set(st.regenerated_names || []);
    document.getElementById("regenModal").classList.remove("open");
    updateSwapRisk();
    commitHistory(wizScope === "selected" ? "Regenerate selected cameras" : "Regenerate group cameras");
    refreshHeaderAndSummary();
    if (wizScope === "selected" && regenHighlight.size > 0) {{
      const newIdxs = cams.filter(c => regenHighlight.has(c.name)).map(c => c.idx);
      selectedIdxs = new Set(newIdxs);
      selectCam(newIdxs[0], true, newIdxs.length > 1);
    }} else {{
      selectCam(0, true, false);
    }}
    document.getElementById("ovCount").textContent = `Generated ${{cams.length}} cams (${{wizPreset}}) — click Apply & Save .CAM to write disk`;
  }} catch (err) {{
    stopProgressPoll(false, "wz");
    statusEl.style.color = "#f85149";
    statusEl.textContent = `Error: ${{err}}`;
  }}
}}

document.querySelectorAll(".wiz-gbtn").forEach(b => b.addEventListener("click", () => {{
  wizGroup = parseInt(b.dataset.g, 10);
  document.querySelectorAll(".wiz-gbtn").forEach(x => x.classList.toggle("active", x === b));
  if (wizScope === "full") document.getElementById("wizScopeLabel").textContent = `Full Lap · Group ${{wizGroup}} (${{(DATA.track_len_m/1000).toFixed(2)}} km)`;
}}));
document.querySelectorAll(".preset-card").forEach(card => card.addEventListener("click", () => applyWizPresetDefaults(card.dataset.preset)));
document.getElementById("wzCount").addEventListener("input", e => {{
  const cnt = Math.max(1, parseInt(e.target.value, 10) || 1);
  document.getElementById("wzSpacing").value = Math.round(wizScopeLenM / cnt);
}});
document.getElementById("wzSpacing").addEventListener("input", e => {{
  const sp = Math.max(30, parseFloat(e.target.value) || 200);
  document.getElementById("wzCount").value = Math.max(1, Math.round(wizScopeLenM / sp));
}});
document.getElementById("btnWizNext1").addEventListener("click", () => setWizStep(2));
document.getElementById("btnWizBack2").addEventListener("click", () => setWizStep(1));
document.getElementById("btnWizNext2").addEventListener("click", () => setWizStep(3));
document.getElementById("btnWizBack3").addEventListener("click", () => setWizStep(2));
document.getElementById("btnWizQuick").addEventListener("click", () => {{ applyWizPresetDefaults(wizPreset); setWizStep(3); runWizardGenerate(); }});
document.getElementById("btnWizRun").addEventListener("click", runWizardGenerate);
document.getElementById("btnCloseRegenModal").addEventListener("click", () => document.getElementById("regenModal").classList.remove("open"));
document.getElementById("btnWizCancel1").addEventListener("click", () => document.getElementById("regenModal").classList.remove("open"));

// Apply & Save .CAM
document.getElementById("btnApplyCam").addEventListener("click", async () => {{
  if (selectedIdxs.size <= 1 && cams[selectedIdx]) queueOverride(cams[selectedIdx]);
  if (location.protocol === "file:") {{
    document.getElementById("ovCount").textContent = "Offline mode: use Export overrides.json";
    return;
  }}
  syncActiveHistorySnapshot();
  const groupsToSave = new Set([ACTIVE_GROUP, ...getDirtyGroupsList(), ...getDraftGroupsList()]);
  const groupsPayload = {{}};
  for (const g of groupsToSave) {{
    const st = getGroupPayloadState(g);
    if (st) groupsPayload[String(g)] = st;
  }}
  document.getElementById("ovCount").textContent = "Applying & auditing .CAM...";
  const r = await fetch("/api/apply", {{
    method: "POST",
    headers: {{ "Content-Type": "application/json" }},
    body: JSON.stringify({{ group: ACTIVE_GROUP, active_group: ACTIVE_GROUP, groups: groupsPayload }}),
  }});
  const res = await r.json();
  if (!r.ok || !res.ok) {{
    document.getElementById("ovCount").textContent = `Save error: ${{res.error || r.status}}`;
    return;
  }}
  const aud = res.audit || {{}};
  const prevName = cams[selectedIdx]?.name;
  const appliedGroups = (res.applied_groups && res.applied_groups.length) ? res.applied_groups : [ACTIVE_GROUP];
  if (res.groups) {{
    const {{ gc, go }} = initGroupsFromPayload({{ ...res, active_group: ACTIVE_GROUP }});
    groupCams = gc;
    groupOverrides = go;
  }} else {{
    groupCams[String(ACTIVE_GROUP)] = res.cams || cams;
    groupOverrides[String(ACTIVE_GROUP)] = {{}};
  }}
  cams = res.cams || groupCams[String(ACTIVE_GROUP)] || cams;
  groupCams[String(ACTIVE_GROUP)] = cams;
  overrides = groupOverrides[String(ACTIVE_GROUP)] || {{}};
  draftMeta = buildDraftMetaFromPayload(res, ACTIVE_GROUP);
  if (res.group_counts) GROUP_COUNTS = res.group_counts;
  for (let group = 1; group <= 4; group++) {{
    if (group !== ACTIVE_GROUP) {{
      if (appliedGroups.includes(group)) {{
        try {{ localStorage.removeItem(offlineDraftKey(group)); }} catch (_e) {{}}
      }}
    }}
  }}
  try {{ localStorage.removeItem(offlineDraftKey(ACTIVE_GROUP)); }} catch (_e) {{}}
  DATA.out_cam_path = res.saved_path || DATA.out_cam_path;
  updateSwapRisk();
  resetGroupHistory(ACTIVE_GROUP, true);
  refreshHeaderAndSummary();
  const nextIdx = prevName ? Math.max(0, cams.findIndex(c => c.name === prevName)) : 0;
  selectCam(cams.length ? nextIdx : -1, false);
  loadVisibleGroupOverlays(true);
  const cLine = aud.lines?.center || {{}};
  const swapCnt = aud.swap_risk_camera_count ?? 0;
  const swapHtml = swapCnt > 0 ? `<span style="color:#f85149;">Swap risk=${{swapCnt}}</span>` : `Swap risk=0`;
  const grpSummary = appliedGroups.length > 1 ? ` · Groups ${{appliedGroups.map(g => 'G' + g).join('+')}}` : "";
  let customCamHtml = "";
  if (res.mode === "userdata_cameras" && res.custom_cameras) {{
    if (res.custom_cameras.enabled === false) {{
      customCamHtml = `<br><span id="customCamWarn" style="color:#e3b341;">Warning: rF2 has "Broadcast Custom Cameras" disabled in player.json. <button class="btn" id="btnEnableCustomCams" style="margin-left:6px;padding:1px 7px;font-size:11px;">Enable in player.json</button></span>`;
    }} else if (res.custom_cameras.exists === false) {{
      customCamHtml = `<br><span style="color:#8b949e;">Note: ensure "Broadcast Custom Cameras": true in UserData\\\\player\\\\player.json for rF2 to load it.</span>`;
    }}
  }}
  document.getElementById("ovCount").innerHTML =
    `<span style="color:#3fb950;">Saved (${{res.mode}}${{grpSummary}}): ${{res.saved_path}}</span><br>` +
    `Total=${{aud.total_cams}} · Flightpaths=${{aud.flightpath_count}} · AutoZoom=${{aud.autozoom_enabled_count ?? 0}} · Center missed=${{cLine.missed ?? 0}} · ${{swapHtml}}` +
    customCamHtml;
  const enableBtn = document.getElementById("btnEnableCustomCams");
  if (enableBtn) {{
    enableBtn.addEventListener("click", async () => {{
      enableBtn.disabled = true;
      enableBtn.textContent = "Enabling...";
      try {{
        const er = await fetch("/api/enable-custom-cameras", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: "{{}}",
        }});
        const eres = await er.json();
        const warnEl = document.getElementById("customCamWarn");
        if (!er.ok || !eres.ok) {{
          if (warnEl) warnEl.textContent = `Could not update player.json: ${{eres.error || er.status}}`;
          return;
        }}
        if (warnEl) {{
          warnEl.style.color = "#3fb950";
          warnEl.textContent = `"Broadcast Custom Cameras" enabled in player.json (restart rF2 if running).`;
        }}
      }} catch (err) {{
        const warnEl = document.getElementById("customCamWarn");
        if (warnEl) warnEl.textContent = `Could not update player.json: ${{err}}`;
      }}
    }});
  }}
}});

function setDrawMode(on) {{
  if (on && addCameraMode) toggleAddCameraMode(false);
  if (on && editSectorsMode) setEditSectorsMode(false);
  drawMode = on;
  canvas.classList.toggle("draw-mode", on);
  document.getElementById("btnDrawPath").classList.toggle("active", on);
  document.getElementById("btnToggleDraw2").classList.toggle("active", on);
  draw();
}}

function toggleAddCameraMode(on) {{
  addCameraMode = on;
  if (on) {{
    if (editSectorsMode) setEditSectorsMode(false);
    drawMode = false;
    canvas.classList.remove("draw-mode");
    document.getElementById("btnDrawPath").classList.remove("active");
    document.getElementById("btnToggleDraw2").classList.remove("active");
  }}
  canvas.classList.toggle("add-camera-mode", on);
  document.getElementById("btnAddCamera").classList.toggle("active", on);
  document.getElementById("mapLegend").textContent = on
    ? "Click the track map to place the new camera · click + New Camera again to cancel"
    : "Wheel: Zoom · Drag: Pan · Click/Ctrl+Click: Select (Multi) · Green=Crowd · Purple=StaticCam · Blue=Flightpath · Teal=Helicam · Cyan=Tracking";
}}

async function createCameraAt(wx, wz) {{
  if (!DATA.loaded || !DATA.track_wp_xyz?.length) return;
  if (!confirmCameraPoolLimit("TrackingCam", 1)) return;
  const actWp = nearestWp(wx, wz);
  const road = wpPoint(actWp);
  const height = Math.max(0.5, Math.min(120, Number(DATA.gen_params?.eye_height) || 1.8));
  const groundY = await fetchGroundY(wx, wz, road[1]);
  const position = [Number(wx.toFixed(3)), Number((groundY + height).toFixed(3)), Number(wz.toFixed(3))];
  const aim = [road[0], road[1] + 0.85, road[2]];
  let suffix = cams.length + 1;
  let name = `CUSTOM_G${{ACTIVE_GROUP}}_${{String(suffix).padStart(3, "0")}}`;
  while (cams.some(c => c.name === name)) {{
    suffix += 1;
    name = `CUSTOM_G${{ACTIVE_GROUP}}_${{String(suffix).padStart(3, "0")}}`;
  }}
  const act = [road[0], road[1], road[2]];
  const newCam = {{
    idx: cams.length, name, type: "TrackingCam", group: ACTIVE_GROUP,
    groups_mask: 1 << (ACTIVE_GROUP - 1), pos: position, aim, act, rad: 14,
    act_wp: actWp, seg_s: actWp, seg_e: actWp,
    activation_points: [{{ act: [...act], rad: 14, act_wp: actWp }}],
    km: Number(((DATA.track_s[actWp] || 0) / 1000).toFixed(3)),
    fov: 34, fov_min: 34, min_fov: 5, max_zoom: 0.1,
    clip_far: Number(DATA.gen_params?.clip_far ?? 10000), flags1: 0,
    clip_near: 1.05,
    tier: "custom", dy_g: height, dy_r: Number((position[1] - road[1]).toFixed(2)),
    h_dist: Number(Math.hypot(position[0] - road[0], position[2] - road[2]).toFixed(2)),
    vis_m: 100, hp_clr: 99, is_hp: false, is_vil: false, fol_hits: 0,
    mov_rate: 0, anchors: [], ctrl_pts: [],
  }};
  cams.push(newCam);
  groupCams[String(ACTIVE_GROUP)] = cams;
  updateActivationSegments();
  commitHistory("Add camera");
  refreshHeaderAndSummary();
  selectCam(cams.length - 1, false);
}}

document.getElementById("btnAddCamera").addEventListener("click", () => {{
  if (DATA.loaded) toggleAddCameraMode(!addCameraMode);
}});
document.getElementById("btnEditSectors").addEventListener("click", () => {{
  if (DATA.loaded) setEditSectorsMode(!editSectorsMode);
}});
document.querySelectorAll(".sec-boundary-btn").forEach(b => b.addEventListener("click", () => {{
  activeSectorBoundaryIdx = Math.max(0, Math.min(2, parseInt(b.dataset.secIdx, 10) || 0));
  sectorHoverWp = null;
  updateSectorEditBarUI();
  draw();
}}));
document.getElementById("btnResetSectors").addEventListener("click", resetTimingSectorsToAiw);
document.getElementById("btnWriteAiwSectors").addEventListener("click", writeAiwSectors);
document.getElementById("btnDoneSectors").addEventListener("click", () => setEditSectorsMode(false));
window.addEventListener("keydown", e => {{
  if (e.key === "Escape" && editSectorsMode) {{
    setEditSectorsMode(false);
  }}
}});
document.getElementById("btnDrawPath").addEventListener("click", () => setDrawMode(!drawMode));
document.getElementById("btnToggleDraw2").addEventListener("click", () => setDrawMode(!drawMode));
document.getElementById("btnClearPath").addEventListener("click", () => {{
  const c = cams[selectedIdx];
  if (!c) return;
  c.anchors = [];
  c.ctrl_pts = [];
  c.mov_rate = 0;
  document.getElementById("ovMovRate").value = 0;
  queueOverride(c);
  commitHistory("Clear flightpath");
  renderAnchorTable(c);
  renderList();
  draw();
  renderPeek();
}});
document.getElementById("btnNewFpCam").addEventListener("click", () => {{
  if (!confirmCameraPoolLimit("TrackingCam", 1)) return;
  const c0 = cams[selectedIdx] || {{ pos: DATA.track_xyz[0], act: DATA.track_xyz[0], act_wp: 0, rad: 14, fov: 34 }};
  const newIdx = cams.length;
  const wp = c0.act_wp || 0;
  const ap = wpPoint(wp);
  const newCam = {{
    idx: newIdx,
    name: `FLIGHT${{ACTIVE_GROUP}}_CUSTOM_${{newIdx + 1}}`,
    type: "TrackingCam",
    group: ACTIVE_GROUP,
    groups_mask: 1 << (ACTIVE_GROUP - 1),
    pos: [ap[0] + 6, ap[1] + 2, ap[2]],
    aim: [ap[0], ap[1] + 0.85, ap[2]],
    act: [ap[0], ap[1], ap[2]],
    rad: 14.0,
    act_wp: wp,
    seg_s: wp,
    seg_e: (wp + 20) % N_WP,
    activation_points: [{{ act: [ap[0], ap[1], ap[2]], rad: 14.0, act_wp: wp }}],
    km: Number(((wp * (DATA.wp_step_m || 5)) / 1000).toFixed(3)),
    fov: 34.0,
    fov_min: 34.0,
    min_fov: 5.0,
    max_zoom: 0.10,
    clip_far: Number(DATA.gen_params?.clip_far ?? 10000),
    clip_near: 1.05,
    flags1: 0,
    tier: "flightpath",
    dy_g: 2.0,
    dy_r: 2.0,
    h_dist: 6.0,
    vis_m: 120.0,
    hp_clr: 99.0,
    is_hp: false,
    is_vil: false,
    fol_hits: 0,
    mov_rate: 0.04,
    anchors: [],
    ctrl_pts: [],
    is_added: true,
  }};
  cams.push(newCam);
  groupCams[String(ACTIVE_GROUP)] = cams;
  updateActivationSegments();
  commitHistory("Add flightpath camera");
  refreshHeaderAndSummary();
  selectCam(newIdx, false);
  setDrawMode(true);
}});

document.getElementById("btnSnapPath3d").addEventListener("click", () => {{
  const c = cams[selectedIdx];
  if (!c || !c.anchors?.length) return;
  const ai = selectedAnchorIdx >= 0 ? selectedAnchorIdx : 0;
  const {{ eyeW }} = computeEyeAndTarget(c);
  pending3dEdit = null;
  updatePending3dBar();
  c.anchors[ai] = [Number(eyeW[0].toFixed(2)), Number(eyeW[1].toFixed(2)), Number(eyeW[2].toFixed(2))];
  document.getElementById("ovDx").value = 0;
  document.getElementById("ovDy").value = 0;
  document.getElementById("ovDz").value = 0;
  syncCamFlightpath(c, "Snap flightpath point");
}});

document.getElementById("btnApply3d").addEventListener("click", applyPending3dEdit);
document.getElementById("btnDiscard3d").addEventListener("click", () => discardPending3dEdit(true));
document.getElementById("btnUndo").addEventListener("click", undoStudio);
document.getElementById("btnRedo").addEventListener("click", redoStudio);
document.getElementById("btnUndo3d").addEventListener("click", undoStudio);
document.getElementById("btnRedo3d").addEventListener("click", redoStudio);
document.getElementById("btnReset3d").addEventListener("click", () => {{
  discardPending3dEdit(false);
  const c = cams[selectedIdx];
  document.getElementById("ovDx").value = 0;
  document.getElementById("ovDy").value = 0;
  document.getElementById("ovDz").value = 0;
  if (c) {{
    queueOverride(c);
    commitHistory("Reset 3D nudge");
    updateSelectedMetrics(c);
    draw();
    scheduleGmtMeshRefresh(getCameraWorldPos(c), `${{c.name}}_reset`);
  }}
  renderPeek();
}});

document.querySelectorAll(".filters .btn").forEach(b => b.addEventListener("click", () => {{
  document.querySelectorAll(".filters .btn").forEach(x => x.classList.remove("active"));
  b.classList.add("active");
  filterMode = b.dataset.f;
  renderList();
}}));
document.getElementById("search").addEventListener("input", e => {{ searchQ = e.target.value; renderList(); }});
["chkG1","chkCrowd","chkHP","chkAct"].forEach(id => document.getElementById(id).addEventListener("change", draw));
document.getElementById("chkTrees").addEventListener("change", () => {{
  if (cams[selectedIdx]) loadLocalGmtMeshAt(getCameraWorldPos(cams[selectedIdx]), cams[selectedIdx].name);
  else if (DATA.track_xyz && DATA.track_xyz.length) loadLocalGmtMeshAt(DATA.track_xyz[0], `${{DATA.slug || 'track'}}_wp0`);
}});
document.getElementById("chkProps").addEventListener("change", () => {{
  if (cams[selectedIdx]) loadLocalGmtMeshAt(getCameraWorldPos(cams[selectedIdx]), cams[selectedIdx].name);
  else if (DATA.track_xyz && DATA.track_xyz.length) loadLocalGmtMeshAt(DATA.track_xyz[0], `${{DATA.slug || 'track'}}_wp0`);
}});
document.getElementById("chkPeople")?.addEventListener("change", () => {{
  if (cams[selectedIdx]) loadLocalGmtMeshAt(getCameraWorldPos(cams[selectedIdx]), cams[selectedIdx].name);
  else if (DATA.track_xyz && DATA.track_xyz.length) loadLocalGmtMeshAt(DATA.track_xyz[0], `${{DATA.slug || 'track'}}_wp0`);
}});
document.getElementById("chkAiw3d")?.addEventListener("change", () => renderPeek());
const meshQualityEl = document.getElementById("meshQuality");
if (meshQualityEl) {{
  const savedQ = ((typeof localStorage !== "undefined" && localStorage.getItem(MESH_QUALITY_KEY)) || "high").toLowerCase();
  if (MESH_QUALITY_RADII[savedQ]) meshQualityEl.value = savedQ;
  meshQualityEl.addEventListener("change", () => {{
    if (typeof localStorage !== "undefined") localStorage.setItem(MESH_QUALITY_KEY, meshQualityEl.value);
    meshCache.clear();
    meshPrefetchInFlight.clear();
    if (cams[selectedIdx]) loadLocalGmtMeshAt(getCameraWorldPos(cams[selectedIdx]), cams[selectedIdx].name);
    else if (DATA.track_xyz && DATA.track_xyz.length) loadLocalGmtMeshAt(DATA.track_xyz[0], `${{DATA.slug || 'track'}}_wp0`);
  }});
}}
document.getElementById("treeOpacity").addEventListener("input", e => {{
  document.getElementById("treeOpVal").textContent = `${{e.target.value}}%`;
  renderPeek();
}});
document.getElementById("btnFit").addEventListener("click", fitLap);
document.getElementById("btnFocus").addEventListener("click", () => focusCam(cams[selectedIdx]));
document.getElementById("btnWide3d").addEventListener("click", () => {{
  document.body.classList.toggle("wide3d");
  resize();
  renderPeek();
}});
document.getElementById("btnFullscreen").addEventListener("click", toggleFullscreen);
document.getElementById("btnExitFs").addEventListener("click", () => document.exitFullscreen());
document.getElementById("carScrub").addEventListener("input", () => {{
  stopCircuitPlayback();
  circuitCarWpOverride = null;
  circuitCamFracOverride = null;
  renderPeek();
}});
["ovDx","ovDy","ovDz","ovFov","ovMinFov","ovMaxZoom","ovClipFar","ovType","ovFlags","ovMovRate"].forEach(id =>
  document.getElementById(id).addEventListener("input", () => {{
    if (hasPending3dEdit()) discardPending3dEdit(false);
    const c = cams[selectedIdx];
    if (!c) return;
    if (id === "ovType") {{
      const newType = document.getElementById("ovType").value;
      const curType = (overrides[c.name]?.type || c.type || "TrackingCam") === "StaticCam" ? "StaticCam" : "TrackingCam";
      if (newType !== curType && !overrides[c.name]?.delete) {{
        if (!confirmCameraPoolLimit(newType, 1)) {{
          document.getElementById("ovType").value = curType;
          return;
        }}
      }}
    }}
    if (id === "ovMovRate") c.mov_rate = parseFloat(document.getElementById("ovMovRate").value) || 0;
    if (id === "ovFov") {{ manualWheelFov = false; c.fov = parseFloat(document.getElementById("ovFov").value) || c.fov; }}
    if (id === "ovMinFov") c.min_fov = parseFloat(document.getElementById("ovMinFov").value) || 5.0;
    queueOverride(c);
    commitHistory(`Edit ${{id}}`, {{ coalesceKey: `inp_${{id}}_${{c.name}}` }});
    if (id === "ovType") refreshHeaderAndSummary();
    updateSelectedMetrics(c);
    document.getElementById("selSub").textContent = `${{c.type}} · km ${{c.km.toFixed(3)}} · ${{c.tier}} · Group ${{ACTIVE_GROUP}}`;
    renderList();
    draw();
    renderPeek();
    if (id === "ovDx" || id === "ovDy" || id === "ovDz") {{
      scheduleGmtMeshRefresh(getCameraWorldPos(c), `${{c.name}}_nudge`);
    }}
  }})
);
document.getElementById("ovActPoint").addEventListener("change", e => {{
  selectedActivationPointIdx = parseInt(e.target.value, 10) || 0;
  const c = cams[selectedIdx];
  if (c) {{
    updateActivationPointInspector(c);
    updateSelectedMetrics(c);
    draw();
    renderPeek();
  }}
}});
function deleteSelectedActivationPoint() {{
  const c = cams[selectedIdx];
  if (!c) return false;
  const points = getActivationPoints(c);
  if (points.length <= 1) return false;
  const idx = Math.max(0, Math.min(points.length - 1, selectedActivationPointIdx));
  points.splice(idx, 1);
  selectedActivationPointIdx = Math.max(0, Math.min(points.length - 1, idx));
  updateActivationSegments();
  syncPrimaryActivationPoint(c);
  updateActivationPointInspector(c);
  queueOverride(c);
  commitHistory("Delete activation point");
  updateSelectedMetrics(c);
  renderList();
  document.getElementById("selSub").textContent = `${{c.type}} · km ${{c.km.toFixed(3)}} · ${{c.tier}} · Group ${{ACTIVE_GROUP}}`;
  draw();
  renderPeek();
  return true;
}}
document.getElementById("btnDelActPoint").addEventListener("click", () => {{
  deleteSelectedActivationPoint();
}});
document.getElementById("ovActWp").addEventListener("input", e => {{
  const c = cams[selectedIdx];
  if (!e.target.value.trim()) return;
  const value = Number(e.target.value);
  if (!c || !Number.isFinite(value)) return;
  const point = getActivationPoints(c)[selectedActivationPointIdx];
  point.act_wp = ((Math.round(value) % N_WP) + N_WP) % N_WP;
  point.act = wpPoint(point.act_wp);
  updateActivationSegments();
  syncPrimaryActivationPoint(c);
  updateActivationPointInspector(c);
  queueOverride(c);
  commitHistory("Edit activation waypoint", {{ coalesceKey: `actwp_${{c.name}}_${{selectedActivationPointIdx}}` }});
  updateSelectedMetrics(c);
  renderList();
  document.getElementById("selSub").textContent = `${{c.type}} · km ${{c.km.toFixed(3)}} · ${{c.tier}} · Group ${{ACTIVE_GROUP}}`;
  draw();
  renderPeek();
}});
document.getElementById("ovActRadius").addEventListener("input", e => {{
  const c = cams[selectedIdx];
  const value = Number(e.target.value);
  if (!c || !Number.isFinite(value) || value <= 0) return;
  getActivationPoints(c)[selectedActivationPointIdx].rad = value;
  syncPrimaryActivationPoint(c);
  updateSwapRisk();
  updateActivationPointInspector(c);
  queueOverride(c);
  commitHistory("Edit activation radius", {{ coalesceKey: `actrad_${{c.name}}_${{selectedActivationPointIdx}}` }});
  updateSelectedMetrics(c);
  renderList();
  draw();
  renderPeek();
}});
document.getElementById("ovAutoZoom").addEventListener("change", () => {{
  manualWheelFov = false;
  if (cams[selectedIdx]) {{
    queueOverride(cams[selectedIdx]);
    commitHistory("Toggle Auto-Zoom");
  }}
  renderPeek();
  renderList();
}});
document.getElementById("ovChasePath").addEventListener("change", () => {{
  updateMovRateLabel();
  if (cams[selectedIdx]) {{
    queueOverride(cams[selectedIdx]);
    commitHistory("Toggle Chase Path");
  }}
  renderPeek();
  renderList();
}});
document.getElementById("btnPlay").addEventListener("click", () => {{
  const btn = document.getElementById("btnPlay");
  if (playTimer) {{
    stopPerCamPlay();
  }} else {{
    stopCircuitPlayback();
    circuitCarWpOverride = null;
    circuitCamFracOverride = null;
    setFreeLook(false);
    btn.textContent = "Pause";
    playTimer = setInterval(() => {{
      const s = document.getElementById("carScrub");
      s.value = (parseInt(s.value, 10) + 1) % 101;
      renderPeek();
    }}, 35);
  }}
}});

document.getElementById("btnLapPlay").addEventListener("click", () => {{
  if (!DATA.loaded || !DATA.track_s || !DATA.track_s.length) return;
  const btn = document.getElementById("btnLapPlay");
  if (circuitPlaying) {{
    stopCircuitPlayback();
    const state = getCircuitStateAtFrac(circuitLapFrac);
    updateCircuitBarVisuals(state, resolveCircuitActiveCamera(state.carPos));
    draw();
  }} else {{
    stopPerCamPlay();
    setFreeLook(false);
    circuitPlaying = true;
    btn.textContent = "Pause Lap";
    applyCircuitLapPosition(circuitLapFrac, {{ wrap: true, followCamera: true }});
  }}
}});

document.getElementById("btnLapReset").addEventListener("click", () => {{
  if (!DATA.loaded || !DATA.track_s || !DATA.track_s.length) return;
  applyCircuitLapPosition(0.0, {{ wrap: false, followCamera: true }});
}});

document.getElementById("lapScrub").addEventListener("input", e => {{
  if (!DATA.loaded || !DATA.track_s || !DATA.track_s.length) return;
  const raw = Math.max(0, Math.min(1000, parseFloat(e.target.value) || 0));
  applyCircuitLapPosition(raw / 1000.0, {{ wrap: false, followCamera: true }});
}});

document.getElementById("btnSaveDraft").addEventListener("click", saveStudioEdits);
document.getElementById("btnDiscardDraft").addEventListener("click", discardStudioDraft);
document.getElementById("btnDiscardAll").addEventListener("click", discardAllStudioChanges);
document.getElementById("btnDelCam").addEventListener("click", () => {{
  const c = cams[selectedIdx];
  if (!c) return;
  const isCurrentlyDel = Boolean(overrides[c.name]?.delete);
  if (isCurrentlyDel) {{
    const cType = (overrides[c.name]?.type || c.type || "TrackingCam") === "StaticCam" ? "StaticCam" : "TrackingCam";
    if (!confirmCameraPoolLimit(cType, 1)) return;
  }}
  overrides[c.name] = {{ ...(overrides[c.name] || {{}}), delete: !isCurrentlyDel }};
  syncCameraAcrossGroups(c.name, ACTIVE_GROUP);
  updateSwapRisk();
  commitHistory(overrides[c.name].delete ? "Delete camera" : "Restore camera");
  refreshHeaderAndSummary();
  updateActivationPointInspector(c);
  renderList();
  draw();
  renderPeek();
}});
document.getElementById("btnDownloadOv").addEventListener("click", () => {{
  const added = cams.filter(c => c.is_added).map(c => ({{
    name: c.name, type: c.type, groups_mask: c.groups_mask, pos: c.pos, aim: c.aim,
    act_wp: c.act_wp, fov: c.fov, fov_min: c.fov_min, min_fov: c.min_fov, max_zoom: c.max_zoom,
    flags1: c.flags1, movement_rate: c.mov_rate, flightpath_anchors: c.anchors
  }}));
  const blob = new Blob([JSON.stringify({{ cameras: overrides, added_cameras: added }}, null, 2)], {{ type: "application/json" }});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `${{DATA.slug || "track"}}_group${{ACTIVE_GROUP}}_overrides.json`;
  a.click();
}});

document.getElementById("btnStopServer").addEventListener("click", async () => {{
  const btn = document.getElementById("btnStopServer");
  btn.disabled = true;
  btn.textContent = "Stopping...";
  try {{
    await fetch("/api/shutdown", {{ method: "POST", headers: {{ "Content-Type": "application/json" }}, body: "{{}}" }});
  }} catch (_e) {{}}
  document.getElementById("trackTitle").textContent = "Server Stopped — You can close this tab";
  document.title = "Server Stopped — rF2 Camera Studio";
  document.getElementById("ovCount").textContent = "Server stopped cleanly.";
}});

// ======================== TRACK PICKER (SEPARATE SCAN & OPEN) ========================
let detectedTracks = [];
let selectedTrackPath = "";
let selectedLayoutName = null;

function highlightTrackSelection(path) {{
  selectedTrackPath = path || "";
  document.querySelectorAll("#tpTrackList .t-row").forEach(r => {{
    r.classList.toggle("sel", r.dataset.path === selectedTrackPath);
  }});
}}

function renderTrackListModal(tracks, filterText = "") {{
  const el = document.getElementById("tpTrackList");
  const q = filterText.trim().toLowerCase();
  const rows = tracks.filter(t => !q || t.name.toLowerCase().includes(q) || t.kind.toLowerCase().includes(q));
  if (!rows.length) {{
    el.innerHTML = `<div class="stats" style="padding:8px;">No tracks matched. Click <b>Scan rF2 Tracks</b>, <b>Browse Folder...</b>, or enter an rFactor 2 root above.</div>`;
    return;
  }}
  el.innerHTML = rows.map(t => `
    <div class="t-row ${{t.path === selectedTrackPath ? 'sel' : ''}}" data-path="${{t.path.replace(/"/g, '&quot;')}}">
      <div>
        <div style="font-weight:600;">${{t.name}}</div>
        <div class="stats">${{t.path}}</div>
      </div>
      <span class="t-kind ${{t.kind === 'loose' ? 't-loose' : 't-mas'}}">${{t.kind === 'loose' ? 'ModDev' : 'MAS'}}</span>
    </div>
  `).join("");
  el.querySelectorAll(".t-row").forEach(row => {{
    row.addEventListener("click", () => {{
      document.getElementById("tpPath").value = row.dataset.path;
      highlightTrackSelection(row.dataset.path);
      scanTrackLayouts(row.dataset.path);
    }});
    row.addEventListener("dblclick", () => {{
      document.getElementById("tpPath").value = row.dataset.path;
      highlightTrackSelection(row.dataset.path);
      openSelectedTrack(row.dataset.path);
    }});
  }});
}}

function renderCachedTracksModal(cached) {{
  const wrap = document.getElementById("tpCachedWrap");
  const list = document.getElementById("tpCachedList");
  if (!wrap || !list) return;
  if (!Array.isArray(cached) || !cached.length) {{
    wrap.style.display = "none";
    list.innerHTML = "";
    return;
  }}
  wrap.style.display = "block";
  list.innerHTML = cached.map(t => `
    <div class="t-row ${{t.track_path === selectedTrackPath ? 'sel' : ''}}" data-path="${{(t.track_path || '').replace(/"/g, '&quot;')}}" data-lay="${{(t.layout_name || '').replace(/"/g, '&quot;')}}">
      <div>
        <div style="font-weight:600;">${{t.display_name || t.slug}}${{t.layout_name ? ` <span class="stats">(${{t.layout_name}})</span>` : ''}}</div>
        <div class="stats">${{t.track_path || ''}}</div>
      </div>
      <div style="display:flex;gap:4px;align-items:center;flex-shrink:0;">
        ${{t.has_draft ? '<span class="t-kind" style="background:rgba(210,153,34,0.18);color:#d29922;">Draft</span>' : ''}}
        <span class="t-kind t-loose">Cached</span>
      </div>
    </div>
  `).join("");
  list.querySelectorAll(".t-row").forEach(row => {{
    row.addEventListener("click", () => {{
      document.getElementById("tpPath").value = row.dataset.path;
      highlightTrackSelection(row.dataset.path);
      if (row.dataset.lay) selectedLayoutName = row.dataset.lay;
      scanTrackLayouts(row.dataset.path);
    }});
    row.addEventListener("dblclick", () => {{
      document.getElementById("tpPath").value = row.dataset.path;
      highlightTrackSelection(row.dataset.path);
      if (row.dataset.lay) loadTrackIntoStudio(row.dataset.path, row.dataset.lay);
      else openSelectedTrack(row.dataset.path);
    }});
  }});
}}

async function scanRf2Tracks(optionalRoot = null, autoDetect = false) {{
  if (location.protocol === "file:") return;
  const statusEl = document.getElementById("tpStatus");
  statusEl.style.color = "#58a6ff";
  statusEl.textContent = autoDetect
    ? "Auto-detecting rFactor 2 installation..."
    : (optionalRoot ? "Scanning rFactor 2 directory..." : "Loading tracks...");
  try {{
    const resp = await fetch("/api/scan-tracks", {{
      method: "POST",
      headers: {{ "Content-Type": "application/json" }},
      body: JSON.stringify({{ rf2_root: optionalRoot || "", auto_detect: Boolean(autoDetect) }}),
    }});
    const d = await resp.json();
    if (!resp.ok) {{
      statusEl.style.color = "#f85149";
      statusEl.textContent = d.error || "Track scan failed.";
      return;
    }}
    const setupBanner = document.getElementById("tpSetupBanner");
    const setupDesc = document.getElementById("tpSetupDesc");
    const setupInput = document.getElementById("tpSetupInput");
    const rootBar = document.getElementById("tpRootBar");
    const rootLabel = document.getElementById("tpRootLabel");
    if (d.needs_rf2_root) {{
      if (setupBanner) setupBanner.style.display = "block";
      if (rootBar) rootBar.style.display = "none";
      if (setupDesc) {{
        setupDesc.style.color = d.rf2_root_missing ? "#d29922" : "#8b949e";
        setupDesc.textContent = d.rf2_root_missing
          ? `Saved rFactor 2 folder was not found (${{d.rf2_root_missing}}). Please select your rFactor 2 directory.`
          : "Choose your rFactor 2 root folder (the folder containing ModDev\\Locations or Installed\\Locations). Saved for future launches.";
      }}
      if (setupInput && d.rf2_root_missing && !setupInput.value) setupInput.value = d.rf2_root_missing;
    }} else {{
      if (setupBanner) setupBanner.style.display = "none";
      if (rootBar) rootBar.style.display = "flex";
      if (rootLabel) rootLabel.textContent = d.rf2_root || ((d.rf2_roots && d.rf2_roots[0]) || "");
    }}

    renderCachedTracksModal(d.cached || []);
    detectedTracks = d.discovered || [];
    const rec = d.recent || [];
    const recWrap = document.getElementById("tpRecentWrap");
    const recList = document.getElementById("tpRecentList");
    if (rec.length) {{
      recWrap.style.display = "block";
      recList.innerHTML = rec.map(p => `<button class="btn tp-rec-btn" data-path="${{p.replace(/"/g, '&quot;')}}">${{p.split(/[\\\\/]/).pop() || p}}</button>`).join("");
      recList.querySelectorAll(".tp-rec-btn").forEach(btn => {{
        btn.addEventListener("click", () => {{
          document.getElementById("tpPath").value = btn.dataset.path;
          highlightTrackSelection(btn.dataset.path);
          scanTrackLayouts(btn.dataset.path);
        }});
        btn.addEventListener("dblclick", () => {{
          document.getElementById("tpPath").value = btn.dataset.path;
          highlightTrackSelection(btn.dataset.path);
          openSelectedTrack(btn.dataset.path);
        }});
      }});
    }} else {{
      recWrap.style.display = "none";
    }}
    renderTrackListModal(detectedTracks, document.getElementById("tpFilter").value || "");
    const c = d.counts || {{ moddev: 0, mas: 0, cached: 0 }};
    if (d.needs_rf2_root) {{
      const cacheNote = c.cached ? `${{c.cached}} cached track(s) ready above. ` : "";
      statusEl.textContent = `${{cacheNote}}Select your rFactor 2 folder above (or click Auto-detect rF2) to list all installed tracks.`;
    }} else {{
      const rootDesc = (d.rf2_roots && d.rf2_roots.length) ? d.rf2_roots.join(", ") : "saved folder";
      statusEl.textContent = `Loaded ${{detectedTracks.length}} tracks (ModDev: ${{c.moddev}}, Installed .MAS: ${{c.mas}}, Cached: ${{c.cached || 0}}) from ${{rootDesc}}`;
    }}
  }} catch (err) {{
    statusEl.style.color = "#f85149";
    statusEl.textContent = `Scan error: ${{err}}`;
  }}
}}

async function openTrackPickerModal() {{
  document.getElementById("trackModal").classList.add("open");
  document.getElementById("tpLayoutsWrap").style.display = "none";
  selectedLayoutName = null;
  if (location.protocol === "file:") {{
    document.getElementById("tpStatus").textContent = "Offline HTML mode: run rf2-cam-viewer to switch tracks dynamically.";
    return;
  }}
  await scanRf2Tracks();
}}

async function scanTrackLayouts(trackPath) {{
  const statusEl = document.getElementById("tpStatus");
  const path = (trackPath || "").trim();
  selectedLayoutName = null;
  document.getElementById("tpLayoutsWrap").style.display = "none";
  if (!path) return null;
  statusEl.style.color = "#58a6ff";
  statusEl.textContent = "Inspecting track layouts...";
  try {{
    const resp = await fetch("/api/scan-layouts", {{
      method: "POST",
      headers: {{ "Content-Type": "application/json" }},
      body: JSON.stringify({{ track_path: path }}),
    }});
    const data = await resp.json();
    if (!resp.ok) {{
      statusEl.style.color = "#f85149";
      statusEl.textContent = data.error || `Layout inspect failed (${{resp.status}})`;
      return null;
    }}
    const layouts = data.layouts || [];
    if (layouts.length === 0) {{
      statusEl.style.color = "#f85149";
      statusEl.textContent = "No .SCN + .AIW layouts found in selected folder.";
      return null;
    }}
    selectedLayoutName = layouts[0].layout_name;
    if (layouts.length > 1) {{
      const wrap = document.getElementById("tpLayoutsWrap");
      const list = document.getElementById("tpLayoutsList");
      wrap.style.display = "block";
      list.innerHTML = layouts.map((l, i) => `
        <button class="btn tp-lay-btn ${{i === 0 ? 'sel' : ''}}" data-lay="${{l.layout_name}}">${{l.display_name}} (${{l.layout_name}})</button>
      `).join("");
      list.querySelectorAll(".tp-lay-btn").forEach(b => {{
        b.addEventListener("click", () => {{
          selectedLayoutName = b.dataset.lay;
          list.querySelectorAll(".tp-lay-btn").forEach(x => x.classList.toggle("sel", x === b));
        }});
        b.addEventListener("dblclick", () => {{
          selectedLayoutName = b.dataset.lay;
          loadTrackIntoStudio(path, b.dataset.lay);
        }});
      }});
      statusEl.textContent = `Selected track has ${{layouts.length}} layouts — pick layout and click Open Selected.`;
    }} else {{
      statusEl.textContent = `Ready to open: ${{layouts[0].display_name}} (${{layouts[0].layout_name}}) — click Open Selected.`;
    }}
    return layouts;
  }} catch (err) {{
    statusEl.style.color = "#f85149";
    statusEl.textContent = `Layout scan error: ${{err}}`;
    return null;
  }}
}}

async function openSelectedTrack(overridePath = null) {{
  const path = (overridePath || document.getElementById("tpPath").value || selectedTrackPath || "").trim();
  const statusEl = document.getElementById("tpStatus");
  if (!path) {{
    statusEl.style.color = "#f85149";
    statusEl.textContent = "Select a track from the list or browse a track folder first.";
    return;
  }}
  let layName = selectedLayoutName;
  if (!layName || path !== selectedTrackPath) {{
    highlightTrackSelection(path);
    const layouts = await scanTrackLayouts(path);
    if (!layouts || !layouts.length) return;
    if (layouts.length > 1 && document.getElementById("tpLayoutsWrap").style.display === "block" && !overridePath) {{
      // Let user confirm layout if multiple were just discovered from a freshly typed path
      layName = selectedLayoutName || layouts[0].layout_name;
    }} else {{
      layName = layouts[0].layout_name;
    }}
  }}
  await loadTrackIntoStudio(path, layName);
}}

async function loadTrackIntoStudio(trackPath, layoutName = null) {{
  const statusEl = document.getElementById("tpStatus");
  statusEl.style.color = "#58a6ff";
  statusEl.textContent = "Loading track AIW + 3D GMT cache (may take a few seconds on first open)...";
  startProgressPoll("Loading track layout & GMT geometry...", "tp");
  try {{
    const resp = await fetch("/api/load-track", {{
      method: "POST",
      headers: {{ "Content-Type": "application/json" }},
      body: JSON.stringify({{ track_path: trackPath, layout: layoutName, group: ACTIVE_GROUP }}),
    }});
    const payload = await resp.json();
    if (!resp.ok) {{
      stopProgressPoll(false, "tp");
      statusEl.style.color = "#f85149";
      statusEl.textContent = payload.error || `Failed (${{resp.status}})`;
      return;
    }}
    stopProgressPoll(true, "tp");
    hydrateTrackPayload(payload);
    document.getElementById("trackModal").classList.remove("open");
    statusEl.textContent = "";
  }} catch (err) {{
    stopProgressPoll(false, "tp");
    statusEl.style.color = "#f85149";
    statusEl.textContent = `Load error: ${{err}}`;
  }}
}}

function hydrateTrackPayload(payload) {{
  DATA = payload;
  N_WP = payload.n_wp || 0;
  STEP = payload.step || 1;
  ACTIVE_GROUP = payload.active_group || 1;
  ({{ gc: groupCams, go: groupOverrides }} = initGroupsFromPayload(payload));
  cams = groupCams[String(ACTIVE_GROUP)] || [];
  GROUP_COUNTS = payload.group_counts || {{ "1": groupCams["1"]?.length || 0, "2": groupCams["2"]?.length || 0, "3": groupCams["3"]?.length || 0, "4": groupCams["4"]?.length || 0 }};
  overrides = groupOverrides[String(ACTIVE_GROUP)] || {{}};
  studioHistory = {{ stack: [], index: -1, savedIndex: -1 }};
  draftMeta = buildDraftMetaFromPayload(payload, ACTIVE_GROUP);
  if (location.protocol === "file:") {{
    syncOfflineDraftMetaAllGroups();
    restoreOfflineDraftIfAvailable(ACTIVE_GROUP);
  }}
  meshCache.clear();
  meshPrefetchInFlight.clear();
  lastMeshEye = null;
  gmtOpaqueVerts = 0;
  gmtFenceVerts = 0;
  gmtTreeVerts = 0;
  stopCircuitPlayback();
  stopPerCamPlay();
  circuitLapFrac = 0.0;
  circuitCarActive = false;
  circuitCarWpOverride = null;
  circuitCamFracOverride = null;
  regenHighlight = new Set();
  selectedIdx = 0;
  selectedIdxs = cams.length ? new Set([0]) : new Set();
  selectedAnchorIdx = -1;
  setFreeLook(false);
  toggleAddCameraMode(false);
  setEditSectorsMode(false);
  BOUNDS = computeBounds();
  updateSwapRisk();
  resetGroupHistory(ACTIVE_GROUP, true);
  refreshHeaderAndSummary();
  renderCircuitSectorBar();
  updateSectorEditBarUI();
  const initSt = getCircuitStateAtFrac(0);
  updateCircuitBarVisuals(initSt, resolveCircuitActiveCamera(initSt.carPos));
  fitLap();
  selectCam(0, false);
  loadVisibleGroupOverlays();
  if (cams.length === 0) {{
    openRegenWizard("full");
  }}
}}

document.getElementById("btnChangeTrack").addEventListener("click", openTrackPickerModal);
document.getElementById("btnCloseTrackModal").addEventListener("click", () => document.getElementById("trackModal").classList.remove("open"));
document.getElementById("tpFilter").addEventListener("input", e => renderTrackListModal(detectedTracks, e.target.value));
document.getElementById("btnScanRf2").addEventListener("click", () => scanRf2Tracks(document.getElementById("tpPath").value));
document.getElementById("btnSetupSaveRf2").addEventListener("click", () => {{
  const val = (document.getElementById("tpSetupInput").value || document.getElementById("tpPath").value || "").trim();
  if (!val) {{
    const statusEl = document.getElementById("tpStatus");
    statusEl.style.color = "#f85149";
    statusEl.textContent = "Enter or browse your rFactor 2 installation directory first.";
    return;
  }}
  scanRf2Tracks(val, false);
}});
document.getElementById("btnAutoDetectRf2").addEventListener("click", () => scanRf2Tracks(null, true));
document.getElementById("btnSetupBrowseRf2").addEventListener("click", async () => {{
  if (location.protocol === "file:") return;
  const statusEl = document.getElementById("tpStatus");
  statusEl.style.color = "#58a6ff";
  statusEl.textContent = "Waiting for OS folder selection...";
  try {{
    const r = await fetch("/api/browse-folder", {{
      method: "POST",
      headers: {{ "Content-Type": "application/json" }},
      body: JSON.stringify({{ initial_dir: document.getElementById("tpSetupInput").value || "" }}),
    }});
    const d = await r.json();
    if (d.path) {{
      document.getElementById("tpSetupInput").value = d.path;
      await scanRf2Tracks(d.path, false);
    }} else {{
      statusEl.textContent = d.error || "Folder selection cancelled.";
    }}
  }} catch (err) {{
    statusEl.style.color = "#f85149";
    statusEl.textContent = `Browse error: ${{err}}`;
  }}
}});
document.getElementById("btnChangeRf2Root").addEventListener("click", () => {{
  const banner = document.getElementById("tpSetupBanner");
  const rootBar = document.getElementById("tpRootBar");
  const inp = document.getElementById("tpSetupInput");
  if (inp && document.getElementById("tpRootLabel")) inp.value = document.getElementById("tpRootLabel").textContent || "";
  if (banner) banner.style.display = "block";
  if (rootBar) rootBar.style.display = "none";
}});
document.getElementById("btnOpenTrack").addEventListener("click", () => openSelectedTrack());
document.getElementById("tpPath").addEventListener("keydown", e => {{
  if (e.key === "Enter") openSelectedTrack();
}});
document.getElementById("btnBrowseFolder").addEventListener("click", async () => {{
  if (location.protocol === "file:") return;
  const statusEl = document.getElementById("tpStatus");
  statusEl.style.color = "#58a6ff";
  statusEl.textContent = "Waiting for OS folder selection...";
  try {{
    const r = await fetch("/api/browse-folder", {{
      method: "POST",
      headers: {{ "Content-Type": "application/json" }},
      body: JSON.stringify({{ initial_dir: document.getElementById("tpPath").value || "" }}),
    }});
    const d = await r.json();
    if (d.path) {{
      document.getElementById("tpPath").value = d.path;
      highlightTrackSelection(d.path);
      const layouts = await scanTrackLayouts(d.path);
      if (!layouts) {{
        await scanRf2Tracks(d.path);
      }}
    }} else {{
      statusEl.textContent = d.error || "Folder selection cancelled.";
    }}
  }} catch (err) {{
    statusEl.style.color = "#f85149";
    statusEl.textContent = `Browse error: ${{err}}`;
  }}
}});

window.addEventListener("beforeunload", e => {{
  if (hasAnyUnsavedEdits()) {{
    e.preventDefault();
    e.returnValue = "";
  }}
}});

if (location.protocol === "file:") {{
  syncOfflineDraftMetaAllGroups();
  if (restoreOfflineDraftIfAvailable(ACTIVE_GROUP)) {{}}
}}
updateSwapRisk();
resetGroupHistory(ACTIVE_GROUP, true);
refreshHeaderAndSummary();
renderCircuitSectorBar();
updateSectorEditBarUI();
const bootState = getCircuitStateAtFrac(0);
updateCircuitBarVisuals(bootState, resolveCircuitActiveCamera(bootState.carPos));
resize();
fitLap();
selectCam(0, false);
loadVisibleGroupOverlays();
if (!DATA.loaded && location.protocol !== "file:") {{
  openTrackPickerModal();
}}
</script>
</body>
</html>
"""
    return html


def default_cache_root() -> Path:
    """Return the persistent cache directory next to the executable when frozen, or ./cache."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent / "cache"
    return Path("cache")


def browse_folder_native(initial_dir: str | None = None) -> str:
    """Open a native OS folder picker dialog in a child process and return the chosen directory path."""
    if not getattr(sys, "frozen", False):
        tk_script = (
            "import sys, tkinter as tk; from tkinter import filedialog; "
            "r = tk.Tk(); r.withdraw(); r.attributes('-topmost', True); "
            "init_d = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] else None; "
            "p = filedialog.askdirectory(initialdir=init_d, title='Select rFactor 2 Track Folder'); "
            "r.destroy(); print(p or '')"
        )
        try:
            res = subprocess.run(
                [sys.executable, "-c", tk_script, initial_dir or ""],
                capture_output=True,
                text=True,
                timeout=180,
                check=False,
            )
            if res.returncode == 0:
                return res.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass

    ps_script = (
        "Add-Type -AssemblyName System.Windows.Forms; "
        "$d = New-Object System.Windows.Forms.FolderBrowserDialog; "
        "$d.Description = 'Select rFactor 2 Track Folder'; "
        "if ($env:RF2_PICKER_INIT_DIR -and (Test-Path $env:RF2_PICKER_INIT_DIR)) { $d.SelectedPath = $env:RF2_PICKER_INIT_DIR }; "
        "if ($d.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { Write-Output $d.SelectedPath }"
    )
    env = os.environ.copy()
    if initial_dir:
        env["RF2_PICKER_INIT_DIR"] = initial_dir
    else:
        env.pop("RF2_PICKER_INIT_DIR", None)
    try:
        res2 = subprocess.run(
            ["powershell", "-NoProfile", "-STA", "-Command", ps_script],
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
            env=env,
        )
        if res2.returncode == 0:
            return res2.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return ""


class ViewerSession:
    """Mutable session state backing the interactive HTTP camera studio."""

    def __init__(
        self,
        *,
        html_path: Path | None = None,
        geom: rf2_gmt.SpatialTrackGeometry | None = None,
        layout: rf2_tracks.TrackLayout | None = None,
        track: Any | None = None,
        active_group: int = 1,
        initial_cams: list[dict] | None = None,
        out_cam_path: Path | None = None,
        cand_cache_path: Path | None = None,
        gen_params: dict | None = None,
        g1_positions: np.ndarray | None = None,
        rf2_root: Path | None = None,
        modmgr_exe: Path | None = None,
        cache_root: Path | None = None,
    ) -> None:
        cache_root = default_cache_root() if cache_root is None else cache_root
        self.lock = threading.Lock()
        self.html_path = html_path
        self.geom = geom
        self.layout = layout
        self.track = track
        self.active_group = int(active_group)
        self.out_cam_path = out_cam_path or (layout.default_out_cam if layout else None)
        self.cand_cache_path = cand_cache_path or (layout.cache_dir / "cands_cache.json" if layout else None)
        self.village_mask = None
        self.g1_positions = g1_positions if g1_positions is not None else np.empty((0, 3), dtype=np.float64)
        self.rf2_root_missing = ""
        if rf2_root is None:
            saved_root = rf2_tracks.load_studio_prefs(cache_root).get("rf2_root")
            if saved_root:
                p_saved = Path(str(saved_root))
                if rf2_tracks.is_rf2_install_root(p_saved):
                    rf2_root = p_saved
                else:
                    self.rf2_root_missing = str(saved_root)
        self.rf2_root = rf2_root
        self.modmgr_exe = modmgr_exe
        self.cache_root = cache_root
        self.gen_params = gen_params or {
            "preset": "spectator",
            "target_count": 20,
            "spacing": 240.0,
            "eye_height": 1.80,
            "static_ratio": 0.13,
            "auto_zoom_ratio": 0.0,
            "flightpath_ratio": 0.10,
            "flightpath_style": "dolly",
            "helicam_ratio": 0.0,
            "heli_altitude": 35.0,
            "heli_offset": 24.0,
            "heli_auto_zoom": True,
        }
        self.group_cams: dict[int, list[dict]] = {}
        self.group_overrides: dict[int, dict] = {}
        self.dirty_groups: set[int] = set()
        self.custom_sectors: dict | None = None
        if initial_cams is not None:
            self.group_cams[self.active_group] = initial_cams
        self.group_counts = self._compute_group_counts()
        self.progress: dict[str, Any] = {"active": False, "pct": 0.0, "stage": "", "detail": ""}

    def _set_progress(self, active: bool, pct: float, stage: str = "", detail: str = "") -> None:
        self.progress = {
            "active": bool(active),
            "pct": max(0.0, min(1.0, float(pct))),
            "stage": str(stage),
            "detail": str(detail),
        }

    def _effective_modmgr(self) -> Path | None:
        if self.modmgr_exe is not None and self.modmgr_exe.exists():
            return self.modmgr_exe
        if self.rf2_root is not None:
            mm = rf2_tracks.find_modmgr_exe(self.rf2_root)
            if mm is not None:
                return mm
        return None

    def _effective_rf2_root(self) -> Path | None:
        if self.layout is not None:
            from_layout = rf2_tracks.resolve_rf2_root_from_path(self.layout.root_dir)
            if from_layout is not None:
                return from_layout
        if self.rf2_root is not None and rf2_tracks.is_rf2_install_root(self.rf2_root):
            return self.rf2_root.resolve()
        return None

    def _draft_file_path(self) -> Path | None:
        if self.layout is not None:
            return self.layout.cache_dir / "studio_edits.json"
        if self.cand_cache_path is not None:
            return self.cand_cache_path.parent / "studio_edits.json"
        return None

    def _read_draft_store(self) -> dict:
        p = self._draft_file_path()
        slug = self.layout.slug if self.layout else "track"
        empty = {"version": 1, "slug": slug, "groups": {}}
        if p is None or not p.exists():
            return empty
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return empty
        if not isinstance(data, dict) or not isinstance(data.get("groups"), dict):
            return empty
        data.setdefault("version", 1)
        data.setdefault("slug", slug)
        return data

    def _write_draft_store(self, store: dict) -> Path | None:
        p = self._draft_file_path()
        if p is None:
            return None
        groups = store.get("groups") or {}
        has_sectors = isinstance(store.get("sectors"), dict) and bool(store["sectors"].get("boundaries_wp"))
        if not groups and not has_sectors:
            if p.exists():
                p.unlink()
            return p
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(store, indent=2), encoding="utf-8")
        return p

    def _draft_meta_for_group(self, group: int) -> dict:
        store = self._read_draft_store()
        groups = store.get("groups") or {}
        entry = groups.get(str(group))
        draft_groups = sorted(int(g) for g in groups.keys() if str(g).isdigit())
        draft_meta_by_group = {
            str(g): {
                "has_draft": isinstance(groups.get(str(g)), dict) and isinstance(groups.get(str(g)).get("cams"), list),
                "saved_at": str(groups.get(str(g)).get("saved_at", "")) if isinstance(groups.get(str(g)), dict) else "",
            }
            for g in draft_groups
        }
        return {
            "has_draft": isinstance(entry, dict) and isinstance(entry.get("cams"), list),
            "draft_saved_at": str(entry.get("saved_at", "")) if isinstance(entry, dict) else "",
            "draft_groups": draft_groups,
            "draft_meta_by_group": draft_meta_by_group,
        }

    def _compute_group_counts(self) -> dict[str, int]:
        from rf2camtool import cam_gen

        src = self.out_cam_path if (self.out_cam_path and self.out_cam_path.exists()) else (self.layout.cam_path if self.layout else None)
        counts = cam_gen._group_counts_from_cam(src)
        store = self._read_draft_store()
        for g_key, entry in (store.get("groups") or {}).items():
            if str(g_key).isdigit() and isinstance(entry, dict) and isinstance(entry.get("cams"), list):
                counts[int(g_key)] = len(entry["cams"])
        for g, clist in self.group_cams.items():
            counts[g] = len(clist)
        return {str(k): int(v) for k, v in counts.items()}

    def _load_group_if_needed(self, group: int) -> list[dict]:
        from rf2camtool import cam_gen

        if group in self.group_cams:
            return self.group_cams[group]
        if self.track is None:
            return []
        store = self._read_draft_store()
        draft_entry = (store.get("groups") or {}).get(str(group))
        if isinstance(draft_entry, dict) and isinstance(draft_entry.get("cams"), list):
            recs = [dict(c) for c in draft_entry["cams"]]
            n = len(self.track.pts)
            point_anchors = [
                (cam_idx, pt_idx, int(pt.get("act_wp", cam.get("act_wp", 0))) % n)
                for cam_idx, cam in enumerate(recs)
                for pt_idx, pt in enumerate(cam.get("activation_points") or [{"act_wp": cam.get("act_wp", 0)}])
            ]
            if point_anchors:
                segments = cam_gen.activation_segments_for_anchors(self.track, point_anchors)
                for cam_idx, cam in enumerate(recs):
                    pts = cam.get("activation_points")
                    if isinstance(pts, list) and pts:
                        for pt_idx, pt in enumerate(pts):
                            pt["seg_s"], pt["seg_e"], pt["span_m"] = segments[(cam_idx, pt_idx)]
                        cam["seg_s"] = pts[0]["seg_s"]
                        cam["seg_e"] = pts[0]["seg_e"]
                        cam["vis_m"] = pts[0]["span_m"]
            self.group_cams[group] = recs
            self.group_overrides[group] = dict(draft_entry.get("overrides") or {})
            return recs
        src = self.out_cam_path if (self.out_cam_path and self.out_cam_path.exists()) else (self.layout.cam_path if self.layout else None)
        if src and src.exists():
            placed = cam_gen.parse_cam_group_to_placed(src, self.track, group, geom=self.geom)
            recs = serialize_placed_cams([asdict(c) for c in placed], self.track)
        else:
            recs = []
        self.group_cams[group] = recs
        self.group_overrides[group] = {}
        return recs

    def _load_all_groups(self) -> dict[str, dict]:
        return {
            str(g): {
                "cams": self._load_group_if_needed(g),
                "overrides": dict(self.group_overrides.get(g, {})),
            }
            for g in (1, 2, 3, 4)
        }

    def build_studio_payload(self) -> dict:
        from rf2camtool import cam_gen

        with self.lock:
            if self.track is None or self.geom is None:
                return empty_studio_payload(self.active_group)
            cams = self._load_group_if_needed(self.active_group)
            all_groups = self._load_all_groups()
            self.group_counts = self._compute_group_counts()
            step = max(1, int(round(10.0 / getattr(self.track, "wp_step_m", 5.0))))
            pts_sub = self.track.pts[::step]
            hp_sub = self.track.is_hairpin[::step]
            crowd_pts = self.geom.crowd_pts
            return {
                "loaded": True,
                "display_name": self.layout.display_name if self.layout else "rFactor 2 Track",
                "slug": self.layout.slug if self.layout else "track",
                "source_kind": self.layout.source_kind if self.layout else "loose",
                "track_len_m": round(float(self.track.total_len), 1),
                "track_len_exact_m": float(self.track.total_len),
                "wp_step_m": round(float(getattr(self.track, "wp_step_m", 5.0)), 3),
                "n_wp": len(self.track.pts),
                "step": step,
                "active_group": int(self.active_group),
                "group_counts": self.group_counts,
                "out_cam_path": str(self.out_cam_path) if self.out_cam_path else "",
                "gen_params": self.gen_params,
                "track_xyz": np.round(pts_sub, 2).tolist(),
                "track_wp_xyz": np.round(self.track.pts, 2).tolist(),
                "track_wp_lr_off": np.round(cam_gen.compute_track_edge_offsets(self.track), 2).tolist(),
                "track_fast_xyz": np.round(
                    self.track.fast_pts if getattr(self.track, "fast_pts", None) is not None else self.track.pts, 2
                ).tolist(),
                "track_s": np.round(self.track.s, 3).tolist(),
                "track_hp": hp_sub.astype(int).tolist(),
                "sectors": self.custom_sectors or cam_gen.get_track_timing_sectors(self.track),
                "aiw_sectors": cam_gen.get_track_timing_sectors(self.track),
                "aiw_path": str(self.layout.aiw_path) if self.layout else "",
                "g1_xz": np.round(self.g1_positions[:, [0, 2]], 1).tolist() if len(self.g1_positions) else [],
                "crowd_xz": np.round(crowd_pts[:: (4 if len(crowd_pts) > 200 else 1), [0, 2]], 1).tolist() if len(crowd_pts) else [],
                "cams": cams,
                "overrides": self.group_overrides.get(self.active_group, {}),
                "groups": all_groups,
                **self._draft_meta_for_group(self.active_group),
            }

    def list_tracks_info(self, rf2_root_override: Path | None = None, *, auto_detect: bool = False) -> dict:
        roots: list[Path] = []
        if rf2_root_override is not None:
            cand_root = rf2_root_override
            if rf2_tracks.is_rf2_install_root(cand_root):
                self.rf2_root = cand_root.resolve()
                self.rf2_root_missing = ""
                rf2_tracks.save_rf2_root(self.rf2_root, cache_root=self.cache_root)
                roots = [self.rf2_root]
            elif not cand_root.exists():
                raise FileNotFoundError(f"Path does not exist: {cand_root}")
            else:
                raise ValueError(
                    "Folder is not an rFactor 2 directory (expected ModDev/Locations or Installed/Locations)."
                )
        elif self.rf2_root is not None and rf2_tracks.is_rf2_install_root(self.rf2_root):
            roots = [self.rf2_root]
        elif auto_detect:
            roots = rf2_tracks.find_rf2_install_roots(None)
            if roots:
                self.rf2_root = roots[0]
                self.rf2_root_missing = ""
                rf2_tracks.save_rf2_root(self.rf2_root, cache_root=self.cache_root)

        discovered = rf2_tracks.scan_rf2_tracks(roots) if roots else []
        cached = rf2_tracks.list_cached_tracks(self.cache_root)
        prefs = rf2_tracks.load_studio_prefs(self.cache_root)
        moddev_cnt = sum(1 for t in discovered if t.get("kind") == "loose")
        mas_cnt = sum(1 for t in discovered if t.get("kind") == "mas")
        return {
            "needs_rf2_root": len(roots) == 0,
            "rf2_root": str(self.rf2_root) if self.rf2_root else "",
            "rf2_root_missing": self.rf2_root_missing,
            "rf2_roots": [str(r) for r in roots],
            "cached": cached,
            "discovered": discovered,
            "recent": prefs.get("recent_tracks", []),
            "counts": {"moddev": moddev_cnt, "mas": mas_cnt, "cached": len(cached)},
        }

    def scan_layouts(self, track_path: Path) -> list[dict]:
        return rf2_tracks.list_track_layouts_summary(
            track_path,
            cache_root=self.cache_root,
            modmgr_exe=self._effective_modmgr(),
        )

    def load_track(self, track_path: Path, *, layout_filter: str | None = None, group: int = 1) -> dict:
        from rf2camtool import cam_gen

        try:
            self._set_progress(True, 0.10, "Discovering track layout...", f"Scanning {track_path.name}...")
            mm = self._effective_modmgr()
            layout = rf2_tracks.select_single_layout(
                track_path,
                layout_filter=layout_filter,
                cache_root=self.cache_root,
                modmgr_exe=mm,
            )
            self._set_progress(True, 0.25, "Extracting .MAS assets...", f"Preparing GMT/SCN files for {layout.display_name}...")
            gmt_dirs = rf2_tracks.ensure_mas_gmts_extracted(layout, modmgr_exe=mm)
            geom_cache = layout.cache_dir / "geom_cache.npz"
            cand_cache = layout.cache_dir / "cands_cache.json"

            self._set_progress(True, 0.45, "Parsing AIW waypoints...", f"Reading {layout.aiw_path.name}...")
            track = cam_gen.parse_aiw_main_branch(layout.aiw_path)
            self._set_progress(True, 0.65, "Building/loading 3D GMT & foliage cache...", f"Indexing {len(track.pts)} AIW waypoints...")
            geom = rf2_gmt.build_or_load_track_geometry(layout.scn_path, gmt_dirs, geom_cache)
            _, orig_blocks = (
                cam_gen.parse_existing_cam_blocks(layout.cam_path)
                if (layout.cam_path and layout.cam_path.exists())
                else ("", [])
            )
            g1_world = cam_gen.extract_group_positions_world(orig_blocks, group_bit=1)

            self._set_progress(True, 0.88, "Loading camera groups...", f"Loading Group {group} from .CAM...")
            tgt_count = cam_gen.compute_target_count(track.total_len)

            with self.lock:
                self.layout = layout
                self.track = track
                self.geom = geom
                self.village_mask = None
                self.g1_positions = g1_world
                self.active_group = int(group)
                if layout.source_kind == "mas":
                    ud_cam = rf2_tracks.resolve_userdata_cameras_cam_path(layout, self.rf2_root)
                    self.out_cam_path = ud_cam if ud_cam is not None else layout.default_out_cam
                else:
                    self.out_cam_path = layout.default_out_cam
                self.cand_cache_path = cand_cache
                self.group_cams = {}
                self.group_overrides = {}
                self.dirty_groups = set()
                self.custom_sectors = None
                draft_sec = self._read_draft_store().get("sectors")
                if isinstance(draft_sec, dict) and isinstance(draft_sec.get("boundaries_wp"), list) and len(draft_sec["boundaries_wp"]) == 3:
                    try:
                        self.custom_sectors = cam_gen.validate_timing_sector_boundaries(
                            track,
                            tuple(int(v) for v in draft_sec["boundaries_wp"]),
                            source="custom",
                        )
                    except ValueError:
                        self.custom_sectors = None
                recs = self._load_group_if_needed(int(group))
                self.gen_params = {
                    "preset": "spectator",
                    "target_count": tgt_count,
                    "spacing": round(float(track.total_len) / max(1, len(recs) or tgt_count), 1),
                    "eye_height": 1.80,
                    "static_ratio": 0.13,
                    "auto_zoom_ratio": 0.0,
                    "flightpath_ratio": 0.10,
                    "flightpath_style": "dolly",
                    "helicam_ratio": 0.0,
                    "heli_altitude": 35.0,
                    "heli_offset": 24.0,
                    "heli_auto_zoom": True,
                    "path_move_mode": "chase",
                    "clip_far": 10000.0,
                }
                self.group_counts = self._compute_group_counts()

            rf2_tracks.save_recent_track(track_path, cache_root=self.cache_root, rf2_root=self.rf2_root)
            rf2_tracks.save_cached_track_meta(layout, track_path)
            self._set_progress(True, 1.0, "Ready", f"Loaded {layout.display_name}")
            return self.build_studio_payload()
        finally:
            self._set_progress(False, 0.0, "", "")

    def get_state_dict(self) -> dict:
        with self.lock:
            cams = self._load_group_if_needed(self.active_group)
            self.group_counts = self._compute_group_counts()
            return {
                "loaded": self.track is not None,
                "display_name": self.layout.display_name if self.layout else "No Track Loaded",
                "slug": self.layout.slug if self.layout else "track",
                "source_kind": self.layout.source_kind if self.layout else "loose",
                "track_len_m": round(float(self.track.total_len), 1) if self.track else 0.0,
                "active_group": self.active_group,
                "group_counts": self.group_counts,
                "out_cam_path": str(self.out_cam_path) if self.out_cam_path else "",
                "gen_params": self.gen_params,
                "cams": cams,
            }

    def switch_group(self, group: int) -> dict:
        if group not in (1, 2, 3, 4):
            raise ValueError(f"Invalid camera group: {group}")
        with self.lock:
            self.active_group = group
            cams = self._load_group_if_needed(group)
            self.group_counts = self._compute_group_counts()
            return {
                "active_group": self.active_group,
                "group_counts": self.group_counts,
                "cams": cams,
                "overrides": self.group_overrides.get(group, {}),
                **self._draft_meta_for_group(group),
            }

    @staticmethod
    def _clean_cam_records(raw_cams: list[dict]) -> list[dict]:
        cleaned_cams = []
        for cam in raw_cams:
            c_copy = dict(cam)
            if isinstance(c_copy.get("activation_points"), list):
                c_copy["activation_points"] = [
                    {k: v for k, v in pt.items() if k != "swap_risk"}
                    for pt in c_copy["activation_points"]
                ]
            c_copy.pop("has_swap_risk", None)
            c_copy.pop("_live_ground_y", None)
            cleaned_cams.append(c_copy)
        return cleaned_cams

    def save_draft(self, payload: dict) -> dict:
        if self.track is None or self.layout is None:
            raise RuntimeError("Save Studio Edits requires a loaded track.")
        active_group = int(payload.get("active_group") or payload.get("group") or self.active_group)
        if active_group not in (1, 2, 3, 4):
            raise ValueError(f"Invalid camera group: {active_group}")
        with self.lock:
            groups_map = payload.get("groups")
            entries: dict[int, tuple[list[dict], dict]] = {}
            if isinstance(groups_map, dict) and groups_map:
                for g_key, entry in groups_map.items():
                    g = int(g_key)
                    if g not in (1, 2, 3, 4):
                        raise ValueError(f"Invalid camera group: {g}")
                    if not isinstance(entry, dict):
                        continue
                    raw_cams = entry.get("cameras")
                    if raw_cams is None:
                        raw_cams = self._load_group_if_needed(g)
                    ov_map = dict(entry.get("overrides") or {})
                    entries[g] = (self._clean_cam_records(raw_cams), ov_map)
            else:
                raw_cams = payload.get("cameras")
                if raw_cams is None:
                    raw_cams = self._load_group_if_needed(active_group)
                ov_map = dict(payload.get("overrides") or {})
                entries[active_group] = (self._clean_cam_records(raw_cams), ov_map)

            if not entries:
                raw_cams = self._load_group_if_needed(active_group)
                entries[active_group] = (self._clean_cam_records(raw_cams), dict(self.group_overrides.get(active_group, {})))

            saved_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
            store = self._read_draft_store()
            store["slug"] = self.layout.slug
            store_groups = store.setdefault("groups", {})
            saved_groups: list[int] = []
            for g, (cleaned_cams, ov_map) in sorted(entries.items()):
                store_groups[str(g)] = {
                    "saved_at": saved_at,
                    "cams": cleaned_cams,
                    "overrides": ov_map,
                }
                self.group_cams[g] = cleaned_cams
                self.group_overrides[g] = ov_map
                saved_groups.append(g)

            from rf2camtool import cam_gen

            aiw_sectors = cam_gen.get_track_timing_sectors(self.track)
            if isinstance(payload.get("sectors"), dict) and isinstance(payload["sectors"].get("boundaries_wp"), list) and len(payload["sectors"]["boundaries_wp"]) == 3:
                cand_sec = cam_gen.validate_timing_sector_boundaries(
                    self.track,
                    tuple(int(v) for v in payload["sectors"]["boundaries_wp"]),
                    source="custom",
                )
                if cand_sec.get("boundaries_wp") == aiw_sectors.get("boundaries_wp"):
                    store.pop("sectors", None)
                    self.custom_sectors = None
                else:
                    store["sectors"] = cand_sec
                    self.custom_sectors = cand_sec

            draft_path = self._write_draft_store(store)
            self.group_counts = self._compute_group_counts()
            return {
                "ok": True,
                "group": active_group,
                "saved_groups": saved_groups,
                "draft_path": str(draft_path) if draft_path else "",
                "saved_at": saved_at,
                "group_counts": self.group_counts,
                "groups": self._load_all_groups(),
                "sectors": self.custom_sectors or aiw_sectors,
                "aiw_sectors": aiw_sectors,
                **self._draft_meta_for_group(active_group),
            }

    def discard_draft(self, payload: dict) -> dict:
        if self.track is None:
            raise RuntimeError("Discard Saved Draft requires a loaded track.")
        group = int(payload.get("group") or self.active_group)
        if group not in (1, 2, 3, 4):
            raise ValueError(f"Invalid camera group: {group}")
        discard_all = bool(payload.get("all"))
        discard_sectors = bool(payload.get("discard_sectors"))
        with self.lock:
            from rf2camtool import cam_gen

            store = self._read_draft_store()
            groups = store.get("groups") or {}
            if discard_all:
                store["groups"] = {}
                store.pop("sectors", None)
                self.custom_sectors = None
                self._write_draft_store(store)
                self.group_cams.clear()
                self.group_overrides.clear()
                self.dirty_groups.clear()
            else:
                groups.pop(str(group), None)
                if discard_sectors or not groups:
                    store.pop("sectors", None)
                    self.custom_sectors = None
                self._write_draft_store(store)
                self.group_cams.pop(group, None)
                self.group_overrides.pop(group, None)
                self.dirty_groups.discard(group)
            fresh_cams = self._load_group_if_needed(group)
            all_groups = self._load_all_groups()
            self.group_counts = self._compute_group_counts()
            aiw_sectors = cam_gen.get_track_timing_sectors(self.track)
            return {
                "ok": True,
                "all": discard_all,
                "group": group,
                "cams": fresh_cams,
                "overrides": {},
                "group_counts": self.group_counts,
                "groups": all_groups,
                "sectors": self.custom_sectors or aiw_sectors,
                "aiw_sectors": aiw_sectors,
                **self._draft_meta_for_group(group),
            }

    def write_aiw_sectors(self, payload: dict) -> dict:
        from rf2camtool import cam_gen, gmt as rf2_gmt

        if self.track is None or self.layout is None:
            raise RuntimeError("Write Timing Sectors to .AIW requires a loaded track.")
        raw_b = payload.get("boundaries_wp")
        if not isinstance(raw_b, list) or len(raw_b) != 3:
            raise ValueError("boundaries_wp must be a 3-element list of waypoint indices (S/F, S2, S3).")
        with self.lock:
            prev_sf_wp = int(cam_gen.get_track_timing_sectors(self.track).get("sf_wp", 0))
            next_b = (int(raw_b[0]), int(raw_b[1]), int(raw_b[2]))
            res = cam_gen.write_aiw_timing_sectors(
                self.layout.aiw_path,
                self.track,
                next_b,
                make_backup=True,
            )
            gmt_res = rf2_gmt.update_timing_xsector_gmts(
                self.layout.scn_path,
                self.layout.gmt_dirs,
                self.track,
                next_b,
                update_finish=(next_b[0] != prev_sf_wp),
                make_backup=True,
            )
            self.track.timing_sectors = res["sectors"]
            self.custom_sectors = None
            store = self._read_draft_store()
            if "sectors" in store:
                store.pop("sectors", None)
                self._write_draft_store(store)
            return {
                "ok": True,
                "aiw_path": res["aiw_path"],
                "backup_path": res["backup_path"],
                "source_kind": self.layout.source_kind,
                "sectors": res["sectors"],
                "aiw_sectors": res["sectors"],
                "gmt_updated": gmt_res["updated"],
                "gmt_skipped": gmt_res["skipped"],
                "gmt_warnings": gmt_res["warnings"],
            }

    def get_group_cameras(self, group: int) -> dict:
        if group not in (1, 2, 3, 4):
            raise ValueError(f"Invalid camera group: {group}")
        with self.lock:
            return {"group": group, "cams": self._load_group_if_needed(group)}

    def _record_to_placed(self, r: dict, group: int, ov: dict | None = None) -> Any:
        from rf2camtool import cam_gen

        assert self.track is not None
        ov = ov or {}
        n = len(self.track.pts)
        name = str(r["name"])
        anchors = [
            list(map(float, pt))
            for pt in (ov.get("flightpath_anchors") if "flightpath_anchors" in ov else (r.get("anchors") or []))
        ]
        ctrl_pts = cam_gen.interpolate_flightpath(anchors) if len(anchors) >= 2 else []
        mov_rate = float(ov.get("movement_rate") if "movement_rate" in ov else r.get("mov_rate", 0.0))

        if ctrl_pts:
            pos = np.asarray(ctrl_pts[0], dtype=np.float64)
            if mov_rate <= 0:
                mov_rate = 0.04
        else:
            base_pos = np.asarray(r["pos"], dtype=np.float64)
            dx = float(ov.get("dx", 0.0))
            dy = float(ov.get("dy", 0.0))
            dz = float(ov.get("dz", 0.0))
            pos = base_pos + np.array([dx, dy, dz], dtype=np.float64)

        raw_points = ov.get("activation_points")
        activation_points = cam_gen.parse_activation_points(raw_points, self.track) if raw_points else []
        if not activation_points and r.get("activation_points"):
            activation_points = cam_gen.parse_activation_points(r["activation_points"], self.track)
        if activation_points and "act_wp" in ov and not raw_points:
            activation_points[0].wp_idx = int(ov["act_wp"]) % n
            activation_points[0].pos = self.track.pts[activation_points[0].wp_idx].copy()
        if activation_points:
            awp = activation_points[0].wp_idx
            act_p = activation_points[0].pos.copy()
        else:
            awp = int(ov.get("act_wp") if "act_wp" in ov else r.get("act_wp", 0)) % n
            act_p = self.track.pts[awp].copy()
        aim = np.asarray(ov.get("aim") or r.get("aim") or (act_p + np.array([0.0, 0.85, 0.0])), dtype=np.float64)
        ctype = str(ov.get("type") or r.get("type") or "TrackingCam")
        fov = float(ov.get("fov") if "fov" in ov else r.get("fov", 34.0))
        fov_min = float(ov.get("fov_min") if "fov_min" in ov else r.get("fov_min", fov))
        min_fov = float(ov.get("min_fov") if "min_fov" in ov else r.get("min_fov", 5.0))
        max_zoom = float(ov.get("max_zoom") if "max_zoom" in ov else r.get("max_zoom", 0.10))
        flags1 = int(ov.get("flags1") if "flags1" in ov else r.get("flags1", 0))
        gmask = int(ov.get("groups_mask") if "groups_mask" in ov else r.get("groups_mask", 1 << (group - 1)))
        tier = str(r.get("tier", "bank"))
        dy_road = float(r.get("dy_r", r.get("dy_g", 1.8)))
        clip_far_raw = ov.get("clip_far") if "clip_far" in ov else r.get("clip_far")
        clip_far = cam_gen.validate_clip_far(
            clip_far_raw if clip_far_raw is not None else cam_gen.default_clip_far(ctype, flags1, tier, dy_road)
        )
        clip_near = cam_gen.validate_clip_near(float(
            ov.get("clip_near")
            if "clip_near" in ov
            else r.get("clip_near", cam_gen.default_clip_near(ctype, flags1, tier, dy_road))
        ))
        if clip_far <= clip_near:
            raise ValueError("Camera far clipping distance must be greater than its near clipping distance.")

        r_min = float(min(max(self.track.width[awp, 2], self.track.width[awp, 3]), max(self.track.width[awp, 0], self.track.width[awp, 1]) + 2.5)) + 2.5
        d_other = cam_gen.compute_nonlocal_clearance(act_p, awp, self.track, local_arc_guard=35.0)
        r_safe = activation_points[0].radius if activation_points else max(r_min, min(14.0, d_other - 4.0))

        return cam_gen.PlacedCam(
            name=name,
            cam_type=ctype,
            group=group,
            groups_mask=max(1, min(15, gmask)),
            pos=pos,
            aim=aim,
            act_pos=act_p,
            act_radius=float(r_safe),
            act_wp=awp,
            seg_start_wp=int(r.get("seg_s", awp)),
            seg_end_wp=int(r.get("seg_e", (awp + 10) % n)),
            fov_min=fov_min,
            fov_max=fov,
            flags1=flags1,
            tracking_rate=18.0,
            tier="flightpath" if (ctrl_pts and tier != "helicam") else tier,
            dy_ground=float(r.get("dy_g", 1.8)),
            dy_road=float(pos[1] - self.track.pts[awp, 1]),
            horiz_dist=float(math.hypot(pos[0] - self.track.pts[awp, 0], pos[2] - self.track.pts[awp, 2])),
            vis_span_m=float(r.get("vis_m", 100.0)),
            hairpin_clearance=d_other,
            is_hairpin=bool(self.track.is_hairpin[awp]),
            is_village=bool(r.get("is_vil", False)),
            foliage_hits=int(r.get("fol_hits", 0)),
            movement_rate=mov_rate if ctrl_pts else 0.0,
            flightpath_anchors=anchors,
            control_points=ctrl_pts,
            min_fov=min_fov,
            max_zoom_factor=max_zoom,
            activation_points=activation_points,
            clip_near=clip_near,
            clip_far=clip_far,
        )

    def regenerate(self, params: dict) -> dict:
        from rf2camtool import cam_gen

        if self.track is None:
            raise RuntimeError("Regenerate requires an active TrackLayout / AIWTrack session.")
        with self.lock:
            group = int(params.get("group") or self.active_group)
            preset = str(params.get("preset") or self.gen_params.get("preset") or "spectator")
            scope = str(params.get("scope") or "full")
            selected_names = {str(s) for s in (params.get("selected_names") or []) if str(s)}
            defs = cam_gen.get_preset_defaults(preset, self.track.total_len)

            eye_h = float(params["eye_height"]) if "eye_height" in params and params["eye_height"] is not None else float(defs["eye_height"])
            static_r = float(params["static_ratio"]) if "static_ratio" in params and params["static_ratio"] is not None else float(defs["static_ratio"])
            zoom_r = float(params["auto_zoom_ratio"]) if "auto_zoom_ratio" in params and params["auto_zoom_ratio"] is not None else float(defs["auto_zoom_ratio"])
            fp_r = float(params["flightpath_ratio"]) if "flightpath_ratio" in params and params["flightpath_ratio"] is not None else float(defs["flightpath_ratio"])
            fp_style = str(params.get("flightpath_style") or defs["flightpath_style"])
            heli_r = float(params["helicam_ratio"]) if "helicam_ratio" in params and params["helicam_ratio"] is not None else float(defs["helicam_ratio"])
            heli_alt = float(params["heli_altitude"]) if "heli_altitude" in params and params["heli_altitude"] is not None else float(defs["heli_altitude"])
            heli_off = float(params["heli_offset"]) if "heli_offset" in params and params["heli_offset"] is not None else float(defs["heli_offset"])
            heli_zoom = bool(params["heli_auto_zoom"]) if "heli_auto_zoom" in params and params["heli_auto_zoom"] is not None else bool(defs["heli_auto_zoom"])
            path_mode = str(params.get("path_move_mode") or defs.get("path_move_mode", "chase"))
            clip_far = cam_gen.validate_clip_far(params.get("clip_far", self.gen_params.get("clip_far", 10000.0)))

            tc_raw = params.get("target_count")
            sp_raw = params.get("spacing")
            tc_val = int(tc_raw) if tc_raw is not None else None
            sp_val = float(sp_raw) if sp_raw is not None else None

            if self.village_mask is None:
                self.village_mask = cam_gen.detect_village_mask(self.track, self.geom)

            src_cam = self.out_cam_path if (self.out_cam_path and self.out_cam_path.exists()) else (self.layout.cam_path if self.layout else None)
            ref_world = np.empty((0, 3), dtype=np.float64)
            if src_cam and src_cam.exists():
                _, blocks = cam_gen.parse_existing_cam_blocks(src_cam)
                ref_world = cam_gen.extract_group_positions_world(blocks, group_bit=1 if group != 1 else 2)

            cand_cache_dir = self.cand_cache_path.parent if self.cand_cache_path is not None else None
            self._set_progress(True, 0.08, "Preparing generation...", f"Running {preset} ({scope})...")

            def _on_prog(msg: str, frac: float) -> None:
                self._set_progress(True, 0.10 + 0.80 * max(0.0, min(1.0, float(frac))), "Evaluating line-of-sight...", msg)

            try:
                if scope == "selected" and selected_names:
                    raw_cams = params.get("cameras")
                    if raw_cams is None:
                        raw_cams = self._load_group_if_needed(group)
                    existing_placed = [self._record_to_placed(r, group) for r in raw_cams]
                    placed, regen_names, used_params = cam_gen.regenerate_selected_sectors(
                        self.track,
                        self.geom,
                        existing_placed,
                        selected_names,
                        ref_world,
                        self.village_mask,
                        preset=preset,
                        target_group=group,
                        target_count=tc_val,
                        spacing=sp_val,
                        eye_height=eye_h,
                        static_ratio=static_r,
                        auto_zoom_ratio=zoom_r,
                        flightpath_ratio=fp_r,
                        flightpath_style=fp_style,
                        helicam_ratio=heli_r,
                        heli_altitude=heli_alt,
                        heli_offset=heli_off,
                        heli_auto_zoom=heli_zoom,
                        path_move_mode=path_mode,
                        clip_far=clip_far,
                        cand_cache_dir=cand_cache_dir,
                        progress_cb=_on_prog,
                    )
                else:
                    placed, used_params = cam_gen.generate_preset_group(
                        self.track,
                        self.geom,
                        ref_world,
                        self.village_mask,
                        preset=preset,
                        target_group=group,
                        target_count=tc_val,
                        spacing=sp_val,
                        eye_height=eye_h,
                        static_ratio=static_r,
                        auto_zoom_ratio=zoom_r,
                        flightpath_ratio=fp_r,
                        flightpath_style=fp_style,
                        helicam_ratio=heli_r,
                        heli_altitude=heli_alt,
                        heli_offset=heli_off,
                        heli_auto_zoom=heli_zoom,
                        path_move_mode=path_mode,
                        clip_far=clip_far,
                        cand_cache_dir=cand_cache_dir,
                        progress_cb=_on_prog,
                    )
                    regen_names = [c.name for c in placed]

                self._set_progress(True, 0.94, "Finalizing cameras...", f"Built {len(placed)} camera(s)")
                recs = serialize_placed_cams([asdict(c) for c in placed], self.track)
                if scope == "full":
                    self._load_all_groups()
                    target_bit = 1 << (group - 1)
                    for other_g in (1, 2, 3, 4):
                        if other_g == group:
                            continue
                        other_cams = self.group_cams.get(other_g, [])
                        other_ovs = self.group_overrides.setdefault(other_g, {})
                        changed_other = False
                        for rec in other_cams:
                            cname = str(rec.get("name", ""))
                            ov = other_ovs.get(cname)
                            cur_mask = int((ov or {}).get("groups_mask", rec.get("groups_mask", 1 << (other_g - 1))))
                            if cur_mask & target_bit:
                                new_mask = cur_mask & ~target_bit
                                if new_mask > 0:
                                    rec["groups_mask"] = new_mask
                                    if isinstance(ov, dict):
                                        ov["groups_mask"] = new_mask
                                    changed_other = True
                        if changed_other:
                            self.dirty_groups.add(other_g)
                self.active_group = group
                self.group_cams[group] = recs
                if scope == "full":
                    self.group_overrides[group] = {}
                self.dirty_groups.add(group)
                self.gen_params = used_params
                all_groups = self._load_all_groups()
                self.group_counts = self._compute_group_counts()
                return {
                    "active_group": group,
                    "group_counts": self.group_counts,
                    "gen_params": self.gen_params,
                    "cams": recs,
                    "groups": all_groups,
                    "regenerated_names": regen_names,
                }
            finally:
                self._set_progress(False, 0.0, "", "")

    def apply(self, payload: dict) -> dict:
        from rf2camtool import cam_gen

        if self.track is None or self.out_cam_path is None:
            raise RuntimeError("Apply requires an active TrackLayout and output .cam path.")
        with self.lock:
            active_group = int(payload.get("active_group") or payload.get("group") or self.active_group)
            if active_group not in (1, 2, 3, 4):
                raise ValueError(f"Invalid camera group: {active_group}")

            groups_input: dict[int, tuple[list[dict] | None, dict | None]] = {}
            groups_map = payload.get("groups")
            if isinstance(groups_map, dict) and groups_map:
                for g_key, entry in groups_map.items():
                    g = int(g_key)
                    if g not in (1, 2, 3, 4):
                        raise ValueError(f"Invalid camera group: {g}")
                    if isinstance(entry, dict):
                        groups_input[g] = (entry.get("cameras"), entry.get("overrides"))
            elif "group" in payload or "cameras" in payload or "overrides" in payload:
                g = int(payload.get("group") or active_group)
                if g not in (1, 2, 3, 4):
                    raise ValueError(f"Invalid camera group: {g}")
                groups_input[g] = (payload.get("cameras"), payload.get("overrides"))

            store = self._read_draft_store()
            store_groups = store.get("groups") or {}
            draft_group_nums = {
                int(k)
                for k, v in store_groups.items()
                if str(k).isdigit() and int(k) in (1, 2, 3, 4) and isinstance(v, dict) and isinstance(v.get("cams"), list)
            }
            candidate_groups = set(groups_input.keys()) | draft_group_nums | set(self.dirty_groups)
            if not candidate_groups:
                candidate_groups.add(active_group)

            # Write non-active groups first, then active_group last so shared camera edits in the active view take precedence.
            ordered_groups = sorted(g for g in candidate_groups if g != active_group)
            if active_group in candidate_groups:
                ordered_groups.append(active_group)

            prepared: list[tuple[int, list[Any], dict]] = []
            for g in ordered_groups:
                if g in groups_input:
                    raw_cams, ov_raw = groups_input[g]
                    if raw_cams is None:
                        raw_cams = self._load_group_if_needed(g)
                    ov_map = dict(self.group_overrides.get(g, {}) if ov_raw is None else ov_raw)
                else:
                    raw_cams = self._load_group_if_needed(g)
                    ov_map = dict(self.group_overrides.get(g, {}))

                placed_list: list[cam_gen.PlacedCam] = []
                for r in raw_cams:
                    name = str(r["name"])
                    ov = ov_map.get(name, {})
                    if ov.get("delete"):
                        continue
                    placed_list.append(self._record_to_placed(r, g, ov))
                cam_gen.update_activation_segments(self.track, placed_list)
                prepared.append((g, placed_list, ov_map))

            src_cam = self.out_cam_path if self.out_cam_path.exists() else (self.layout.cam_path if self.layout else None)
            if self.layout and self.layout.source_kind == "mas":
                export_dir = self.layout.cache_dir / "export"
                backup_dir = export_dir / "_backups"
                ud_cam = rf2_tracks.resolve_userdata_cameras_cam_path(self.layout, self.rf2_root)
                if ud_cam is not None:
                    mode = "userdata_cameras"
                    dest_cam = ud_cam
                    dest_cam.parent.mkdir(parents=True, exist_ok=True)
                else:
                    mode = "mas_export"
                    cam_filename = self.layout.cam_path.name if self.layout.cam_path is not None else f"{self.layout.scn_path.stem}.cam"
                    dest_cam = export_dir / cam_filename
            else:
                mode = "loose"
                backup_dir = (self.layout.root_dir / "_backups") if self.layout else (self.out_cam_path.parent / "_backups")
                dest_cam = self.out_cam_path

            backup_path: Path | None = None
            ov_path: Path | None = None
            fresh_by_group: dict[int, list[dict]] = {}
            for idx, (g, placed_list, ov_map) in enumerate(prepared):
                if mode in ("mas_export", "userdata_cameras"):
                    cur_ov_path = self.layout.cache_dir / "export" / f"{self.layout.slug}_group{g}_overrides.json"
                    cur_ov_path.parent.mkdir(parents=True, exist_ok=True)
                    cur_ov_path.write_text(json.dumps({"cameras": ov_map}, indent=2), encoding="utf-8")
                    if g == active_group or ov_path is None:
                        ov_path = cur_ov_path
                cur_backup = cam_gen.write_cam_file(
                    src_cam,
                    dest_cam,
                    placed_list,
                    target_group=g,
                    remap_g15_to_g1=False,
                    backup_dir=backup_dir if idx == 0 else None,
                )
                if idx == 0:
                    backup_path = cur_backup
                src_cam = dest_cam
                fresh_cams = serialize_placed_cams([asdict(c) for c in placed_list], self.track)
                fresh_by_group[g] = fresh_cams
                self.group_cams[g] = fresh_cams
                self.group_overrides[g] = {}
                self.dirty_groups.discard(g)
                store_groups.pop(str(g), None)

            self.out_cam_path = dest_cam
            for other_g in (1, 2, 3, 4):
                if other_g not in fresh_by_group and other_g not in self.dirty_groups:
                    self.group_cams.pop(other_g, None)
                    self.group_overrides.pop(other_g, None)
            self._write_draft_store(store)

            audits: dict[str, dict] = {}
            for g, _, _ in prepared:
                audits[str(g)] = cam_gen.audit_cam_group(dest_cam, self.track, g, geom=self.geom)
            if str(active_group) in audits:
                active_audit = audits[str(active_group)]
            else:
                active_audit = cam_gen.audit_cam_group(dest_cam, self.track, active_group, geom=self.geom)
            active_fresh_cams = fresh_by_group.get(active_group)
            if active_fresh_cams is None:
                active_fresh_cams = self._load_group_if_needed(active_group)
            all_groups = self._load_all_groups()

            custom_cameras = (
                rf2_tracks.get_broadcast_custom_cameras_status(self._effective_rf2_root())
                if mode == "userdata_cameras"
                else None
            )
            self.group_counts = self._compute_group_counts()
            return {
                "ok": True,
                "mode": mode,
                "saved_path": str(dest_cam),
                "backup_path": str(backup_path) if backup_path else None,
                "overrides_path": str(ov_path) if ov_path else None,
                "custom_cameras": custom_cameras,
                "audit": active_audit,
                "audits": audits,
                "applied_groups": sorted(g for g, _, _ in prepared),
                "cams": active_fresh_cams,
                "groups": all_groups,
                "group_counts": self.group_counts,
                **self._draft_meta_for_group(active_group),
            }

    def enable_broadcast_custom_cameras(self) -> dict:
        root = self._effective_rf2_root()
        if root is None:
            raise RuntimeError("No rFactor 2 installation directory configured.")
        return rf2_tracks.set_broadcast_custom_cameras(root, True)

    def resolve_swaps(self, payload: dict) -> dict:
        from rf2camtool import cam_gen

        if self.track is None:
            raise RuntimeError("Auto-Resolve Swap Risk requires a loaded track.")
        group = int(payload.get("group") or self.active_group)
        raw_cams = payload.get("cameras")
        if raw_cams is None:
            raw_cams = self._load_group_if_needed(group)
        ov_map = payload.get("overrides") or {}
        target_cameras = {str(name) for name in (payload.get("target_cameras") or []) if name}
        n = len(self.track.pts)

        anchors: list[dict] = []
        for cam_idx, r in enumerate(raw_cams):
            name = str(r["name"])
            ov = ov_map.get(name, {})
            if ov.get("delete"):
                continue
            base_pos = np.asarray(r["pos"], dtype=np.float64)
            cam_pos = base_pos + np.array(
                [float(ov.get("dx", 0.0)), float(ov.get("dy", 0.0)), float(ov.get("dz", 0.0))],
                dtype=np.float64,
            )
            raw_pts = ov.get("activation_points") or r.get("activation_points") or [
                {"act": r.get("act", [0.0, 0.0, 0.0]), "rad": r.get("rad", 14.0), "act_wp": r.get("act_wp", 0)}
            ]
            for pt_idx, pt in enumerate(raw_pts):
                wp = int(pt.get("act_wp", pt.get("wp_idx", r.get("act_wp", 0)))) % n
                pos_arr = np.asarray(pt.get("act", pt.get("pos", self.track.pts[wp])), dtype=np.float64)
                rad = float(pt.get("rad", pt.get("radius", r.get("rad", 14.0))))
                anchors.append(
                    {
                        "cam_idx": cam_idx,
                        "camera": name,
                        "point_idx": pt_idx,
                        "pos": pos_arr,
                        "radius": max(0.5, rad),
                        "wp_idx": wp,
                        "cam_pos": cam_pos,
                    }
                )
        return cam_gen.resolve_activation_swap_risks(
            self.track,
            anchors,
            target_cameras,
            geom=self.geom,
        )


class _StudioHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def create_viewer_server(
    html_path: Path | None = None,
    geom: rf2_gmt.SpatialTrackGeometry | None = None,
    host: str = "127.0.0.1",
    port: int = 8766,
    *,
    session: ViewerSession | None = None,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer serving the studio HTML and live track/mesh/camera endpoints."""
    active_session = session or ViewerSession(html_path=html_path, geom=geom)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, obj: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                if (
                    active_session.track is None
                    and active_session.geom is not None
                    and active_session.html_path is not None
                    and active_session.html_path.exists()
                ):
                    page_bytes = active_session.html_path.read_bytes()
                else:
                    page_bytes = render_studio_html(active_session.build_studio_payload()).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page_bytes)))
                self.end_headers()
                self.wfile.write(page_bytes)
                return

            if parsed.path == "/api/state":
                self._send_json(active_session.get_state_dict())
                return

            if parsed.path == "/api/progress":
                self._send_json(dict(active_session.progress))
                return

            if parsed.path == "/api/group-cameras":
                qs = parse_qs(parsed.query)
                try:
                    group = int(qs["group"][0])
                    self._send_json(active_session.get_group_cameras(group))
                except (KeyError, ValueError) as exc:
                    self._send_json({"error": str(exc) or "Invalid camera group."}, HTTPStatus.BAD_REQUEST)
                return

            if parsed.path == "/api/tracks":
                qs = parse_qs(parsed.query)
                root_arg = qs.get("rf2_root", [""])[0].strip()
                auto_detect = qs.get("auto_detect", ["0"])[0] in ("1", "true", "True")
                try:
                    info = active_session.list_tracks_info(
                        Path(root_arg) if root_arg else None,
                        auto_detect=auto_detect,
                    )
                    self._send_json(info)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return

            if parsed.path == "/api/ground":
                qs = parse_qs(parsed.query)
                try:
                    x = float(qs["x"][0])
                    z = float(qs["z"][0])
                    ref_y = float(qs.get("ref_y", ["0.0"])[0])
                except (KeyError, ValueError):
                    self._send_json({"error": "Invalid x/z"}, HTTPStatus.BAD_REQUEST)
                    return
                cur_geom = active_session.geom
                gy = cur_geom.sample_ground_y(x, z, ref_y, max_delta=30.0) if cur_geom is not None else None
                self._send_json({"y": gy if gy is not None else ref_y})
                return

            if parsed.path == "/api/mesh":
                qs = parse_qs(parsed.query)
                try:
                    x = float(qs["x"][0])
                    y = float(qs["y"][0])
                    z = float(qs["z"][0])
                    r = min(1600.0, max(50.0, float(qs.get("r", ["1230"])[0])))
                    trees = qs.get("trees", ["1"])[0] not in ("0", "false", "False")
                    props = qs.get("props", ["1"])[0] not in ("0", "false", "False")
                    crowds = qs.get("crowds", ["1"])[0] not in ("0", "false", "False")
                except (KeyError, ValueError):
                    self.send_error(HTTPStatus.BAD_REQUEST, "Missing/invalid x, y, z")
                    return
                cur_geom = active_session.geom
                quality = qs.get("quality", ["high"])[0].lower()
                if quality not in MESH_QUALITY_PRESETS:
                    quality = "high"
                payload = (
                    extract_local_gmt_mesh(
                        cur_geom,
                        x,
                        y,
                        z,
                        radius=r if "r" in qs else None,
                        include_trees=trees,
                        include_props=props,
                        include_crowds=crowds,
                        quality=quality,
                    )
                    if cur_geom is not None
                    else struct.pack("<4I", RFM2_MAGIC, 0, 0, 0)
                )
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw_body.decode("utf-8"))
            except ValueError as exc:
                self._send_json({"error": f"Invalid JSON: {exc}"}, HTTPStatus.BAD_REQUEST)
                return

            try:
                if parsed.path == "/api/browse-folder":
                    chosen = browse_folder_native(body.get("initial_dir") or None)
                    self._send_json({"path": chosen})
                    return
                if parsed.path == "/api/scan-tracks":
                    root_raw = str(body.get("rf2_root") or "").strip()
                    auto_detect = bool(body.get("auto_detect"))
                    info = active_session.list_tracks_info(
                        Path(root_raw) if root_raw else None,
                        auto_detect=auto_detect,
                    )
                    self._send_json(info)
                    return
                if parsed.path == "/api/scan-layouts":
                    tpath = Path(str(body.get("track_path", "")).strip())
                    layouts = active_session.scan_layouts(tpath)
                    self._send_json({"layouts": layouts})
                    return
                if parsed.path == "/api/load-track":
                    tpath = Path(str(body.get("track_path", "")).strip())
                    res = active_session.load_track(
                        tpath,
                        layout_filter=body.get("layout"),
                        group=int(body.get("group") or active_session.active_group),
                    )
                    self._send_json(res)
                    return
                if parsed.path == "/api/switch-group":
                    res = active_session.switch_group(int(body["group"]))
                    self._send_json(res)
                    return
                if parsed.path == "/api/regenerate":
                    res = active_session.regenerate(body)
                    self._send_json(res)
                    return
                if parsed.path == "/api/apply":
                    res = active_session.apply(body)
                    self._send_json(res)
                    return
                if parsed.path == "/api/enable-custom-cameras":
                    res = active_session.enable_broadcast_custom_cameras()
                    self._send_json(res)
                    return
                if parsed.path == "/api/save-draft":
                    res = active_session.save_draft(body)
                    self._send_json(res)
                    return
                if parsed.path == "/api/discard-draft":
                    res = active_session.discard_draft(body)
                    self._send_json(res)
                    return
                if parsed.path == "/api/resolve-swaps":
                    res = active_session.resolve_swaps(body)
                    self._send_json(res)
                    return
                if parsed.path == "/api/write-aiw-sectors":
                    res = active_session.write_aiw_sectors(body)
                    self._send_json(res)
                    return
                if parsed.path == "/api/shutdown":
                    self._send_json({"ok": True})
                    t = threading.Timer(0.15, self.server.shutdown)
                    t.daemon = True
                    t.start()
                    return
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

    return _StudioHTTPServer((host, port), Handler)


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch the browser-based rF2 Camera Studio with live 3D GMT & track picker.")
    parser.add_argument("--track", type=Path, help="Optional track folder to pre-load on launch")
    parser.add_argument("--layout", type=str, help="Layout name filter when --track has multiple layouts")
    parser.add_argument("--group", type=int, default=1, choices=(1, 2, 3, 4), help="Initial camera group (1..4)")
    parser.add_argument("--rf2-root", type=Path, help="Optional rFactor 2 installation root directory")
    parser.add_argument("--modmgr", type=Path, help="Optional path to Bin64/ModMgr.exe for .MAS extraction")
    parser.add_argument("--html", type=Path, help="Optional legacy offline HTML review file")
    parser.add_argument("--cache", type=Path, help="Optional geometry cache .npz path")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--open", action="store_true", help="Open browser automatically (default when launched standalone)")
    parser.add_argument("--no-open", action="store_true", help="Do not open a browser tab on startup")
    parser.add_argument("--serve", action="store_true", help="Legacy alias; server always runs")
    args = parser.parse_args()

    html_path: Path | None = args.html
    geom: rf2_gmt.SpatialTrackGeometry | None = None
    session = ViewerSession(
        html_path=html_path,
        geom=None,
        active_group=args.group,
        rf2_root=args.rf2_root,
        modmgr_exe=args.modmgr,
        cache_root=default_cache_root(),
    )

    if args.track:
        session.load_track(args.track, layout_filter=args.layout, group=args.group)
        geom = session.geom
    elif args.html or args.cache:
        if not args.html or not args.html.exists():
            raise FileNotFoundError(f"HTML file not found: {args.html}")
        if not args.cache or not args.cache.exists():
            raise FileNotFoundError(f"Geometry cache file not found: {args.cache}")
        geom = rf2_gmt.SpatialTrackGeometry.load_cache(args.cache)
        session = ViewerSession(
            html_path=args.html,
            geom=geom,
            active_group=args.group,
            rf2_root=args.rf2_root,
            modmgr_exe=args.modmgr,
            cache_root=default_cache_root(),
        )

    srv = create_viewer_server(html_path, geom, host=args.host, port=args.port, session=session)
    url = f"http://{args.host}:{srv.server_address[1]}/"
    mode_label = session.layout.display_name if session.layout else "Browser Track Picker"
    print(f"[rf2_cam_viewer] Studio ready ({mode_label}) at {url}", flush=True)
    should_open = (args.open or not args.serve) and not args.no_open
    if should_open:
        t_open = threading.Timer(0.35, lambda: webbrowser.open(url))
        t_open.daemon = True
        t_open.start()

    def _request_shutdown(_signum: int, _frame: Any) -> None:
        threading.Thread(target=srv.shutdown, daemon=True).start()

    for sig_name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, _request_shutdown)
            except (ValueError, OSError):
                pass

    try:
        srv.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        if len(threading.enumerate()) > 1:
            os._exit(0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
