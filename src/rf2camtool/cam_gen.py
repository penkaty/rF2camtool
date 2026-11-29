"""Multi-track spectator & flightpath camera generator, hairpin-safe activation solver, and .cam auditor."""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from rf2camtool import gmt as rf2_gmt
from rf2camtool import tracks as rf2_tracks

DEFAULT_SPACING_M = 240.0


@dataclass
class AIWTrack:
    pts: np.ndarray        # (N, 3) world X, Y-up, Z
    perp: np.ndarray       # (N, 3) unit left vector
    normal: np.ndarray     # (N, 3)
    width: np.ndarray      # (N, 4) roadL, roadR, farL, farR
    dwidth: np.ndarray     # (N, 4) collL, collR, cutL, cutR
    tang: np.ndarray       # (N, 3) unit tangent along driving dir
    lat_left: np.ndarray   # (N, 3) horizontal unit left vector
    s: np.ndarray          # (N,) cumulative arc length from wp 0 (m)
    total_len: float       # closed-loop length (m)
    wp_step_m: float       # average arc spacing per WP (m)
    kappa: np.ndarray      # (N,) signed horizontal curvature (1/m)
    is_hairpin: np.ndarray # (N,) bool: tight corner / foldback zone


@dataclass
class CandidateCam:
    cid: int
    wp_idx: int
    side: int              # +1 left, -1 right, 0 crowd
    tier: str              # "crowd" or "bank"
    pos: np.ndarray        # (3,) world pos (with eye height)
    ground_y: float
    dy_road: float
    horiz_dist: float
    vis_start_rel: int     # <= 0 relative to wp_idx
    vis_end_rel: int       # >= 0 relative to wp_idx
    vis_span_m: float
    score: float
    valid_act_rels: list[int]
    foliage_hits: int = 0


@dataclass
class PlacedCam:
    name: str
    cam_type: str          # "TrackingCam" or "StaticCam"
    group: int
    groups_mask: int
    pos: np.ndarray        # (3,) world
    aim: np.ndarray        # (3,) world
    act_pos: np.ndarray    # (3,) world
    act_radius: float
    act_wp: int
    seg_start_wp: int
    seg_end_wp: int
    fov_min: float
    fov_max: float
    flags1: int
    tracking_rate: float
    tier: str
    dy_ground: float
    dy_road: float
    horiz_dist: float
    vis_span_m: float
    hairpin_clearance: float
    is_hairpin: bool
    is_village: bool
    foliage_hits: int = 0
    movement_rate: float = 0.0
    flightpath_anchors: list[list[float]] = field(default_factory=list)
    control_points: list[list[float]] = field(default_factory=list)


def compute_target_count(
    total_len: float,
    target_count: int | None = None,
    spacing: float | None = None,
) -> int:
    """Compute camera count from explicit target_count or track-length spacing."""
    if target_count is not None:
        return max(4, int(target_count))
    if spacing is not None:
        return max(4, int(round(total_len / max(30.0, float(spacing)))))
    return max(6, int(round(total_len / DEFAULT_SPACING_M)))


def parse_aiw_main_branch(aiw_path: Path) -> AIWTrack:
    """Parse main-branch (wp_branchID=0) geometry from an rF2 .AIW file."""
    wps: list[list[float]] = []
    perps: list[list[float]] = []
    normals: list[list[float]] = []
    widths: list[list[float]] = []
    dwidths: list[list[float]] = []
    cur: dict = {}

    def flush() -> None:
        if "pos" in cur and cur.get("branch", 0) == 0:
            wps.append(cur["pos"])
            perps.append(cur.get("perp", [1.0, 0.0, 0.0]))
            normals.append(cur.get("normal", [0.0, 1.0, 0.0]))
            widths.append(cur.get("width", [3.5, 3.5, 4.0, 4.0]))
            dwidths.append(cur.get("dwidth", [4.0, 4.0, 0.0, 0.0]))

    with aiw_path.open("r", encoding="latin-1", errors="replace") as fh:
        for raw in fh:
            s = raw.split("//")[0].strip()
            if not s:
                continue
            if s.startswith("wp_pos="):
                flush()
                cur = {"pos": [float(v) for v in s.split("=")[1].strip("()").split(",")[:3]]}
            elif s.startswith("wp_branchID="):
                cur["branch"] = int(s.split("=")[1].strip("()").split(",")[0])
            elif s.startswith("wp_perp="):
                cur["perp"] = [float(v) for v in s.split("=")[1].strip("()").split(",")[:3]]
            elif s.startswith("wp_normal="):
                cur["normal"] = [float(v) for v in s.split("=")[1].strip("()").split(",")[:3]]
            elif s.startswith("wp_width="):
                cur["width"] = [float(v) for v in s.split("=")[1].strip("()").split(",")[:4]]
            elif s.startswith("wp_dwidth="):
                cur["dwidth"] = [float(v) for v in s.split("=")[1].strip("()").split(",")[:4]]
        flush()

    pts = np.asarray(wps, dtype=np.float64)
    perp = np.asarray(perps, dtype=np.float64)
    normal = np.asarray(normals, dtype=np.float64)
    width = np.asarray(widths, dtype=np.float64)
    dwidth = np.asarray(dwidths, dtype=np.float64)
    n = len(pts)
    if n < 10:
        raise ValueError(f"AIW main branch too short ({n} WPs): {aiw_path}")

    seg_fwd = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
    s_arr = np.concatenate([[0.0], np.cumsum(seg_fwd[:-1])])
    total_len = float(seg_fwd.sum())
    wp_step_m = max(0.5, total_len / n)

    chord_half = max(1, min(n // 8, int(round(10.0 / wp_step_m))))
    tang = np.roll(pts, -chord_half, axis=0) - np.roll(pts, chord_half, axis=0)
    tang_norm = np.linalg.norm(tang, axis=1, keepdims=True)
    tang = tang / np.maximum(tang_norm, 1e-6)

    lat = perp.copy()
    lat[:, 1] = 0.0
    lat_n = np.linalg.norm(lat, axis=1, keepdims=True)
    fallback_lat = np.column_stack([tang[:, 2], np.zeros(n), -tang[:, 0]])
    fb_n = np.linalg.norm(fallback_lat, axis=1, keepdims=True)
    fallback_lat = fallback_lat / np.maximum(fb_n, 1e-6)
    lat = np.where(lat_n > 1e-4, lat / np.maximum(lat_n, 1e-6), fallback_lat)

    t_fwd = np.roll(tang, -chord_half, axis=0)
    t_bwd = np.roll(tang, chord_half, axis=0)
    dt_xz = np.column_stack([t_fwd[:, 0] - t_bwd[:, 0], t_fwd[:, 2] - t_bwd[:, 2]])
    chord_len_m = max(4.0, 2.0 * chord_half * wp_step_m)
    kappa = (dt_xz[:, 0] * lat[:, 0] + dt_xz[:, 1] * lat[:, 2]) / chord_len_m

    is_hp = np.abs(kappa) > 0.022
    w_lo = max(2, int(round(55.0 / wp_step_m)))
    w_hi = min(n // 2, max(w_lo + 4, int(round(900.0 / wp_step_m))))
    step_fb = max(1, min(4, int(round(10.0 / wp_step_m))))
    if w_hi > w_lo + 1:
        for i in range(0, n, step_fb):
            idx_ahead = (np.arange(i + w_lo, i + w_hi)) % n
            ds = cyclic_ds(s_arr[idx_ahead], float(s_arr[i]), total_len)
            valid = ds > 50.0
            if np.any(valid):
                d = np.linalg.norm(pts[idx_ahead[valid]] - pts[i], axis=1)
                if np.any(d < np.minimum(48.0, ds[valid] * 0.55)):
                    pad_b = max(1, int(round(30.0 / wp_step_m)))
                    pad_f = max(2, int(round(60.0 / wp_step_m)))
                    for k in range(i - pad_b, i + pad_f):
                        is_hp[k % n] = True

    dil_k = max(1, min(n // 8, int(round(30.0 / wp_step_m))))
    hp_dil = is_hp.copy()
    for shift in range(-dil_k, dil_k + 1):
        hp_dil |= np.roll(is_hp, shift)

    return AIWTrack(
        pts=pts,
        perp=perp,
        normal=normal,
        width=width,
        dwidth=dwidth,
        tang=tang,
        lat_left=lat,
        s=s_arr,
        total_len=total_len,
        wp_step_m=wp_step_m,
        kappa=kappa,
        is_hairpin=hp_dil,
    )


def cyclic_ds(s1: float | np.ndarray, s2: float | np.ndarray, total_len: float) -> float | np.ndarray:
    d = np.abs(s1 - s2)
    return np.minimum(d, total_len - d)


def compute_rf2_orientation(cam_world: np.ndarray, aim_world: np.ndarray) -> tuple[float, float, float]:
    """Compute rF2 (pitch, yaw, roll) radians from world camera & aim positions."""
    d = aim_world - cam_world
    horiz = float(math.hypot(d[0], d[2]))
    pitch = float(math.atan2(d[1], max(horiz, 1e-6)))
    yaw = float(math.atan2(-d[0], d[2]) % (2.0 * math.pi))
    return pitch, yaw, 0.0


def aim_from_rf2_orientation(cam_world: np.ndarray, pitch: float, yaw: float, dist: float = 40.0) -> np.ndarray:
    """Reconstruct a world-space aim point from rF2 (pitch, yaw) radians."""
    cp = math.cos(pitch)
    dx = -math.sin(yaw) * cp
    dy = math.sin(pitch)
    dz = math.cos(yaw) * cp
    return cam_world + np.array([dx, dy, dz], dtype=np.float64) * dist


def interpolate_flightpath(
    anchors: list[list[float]] | np.ndarray,
    samples_per_seg: int = 4,
    max_points: int = 32,
) -> list[list[float]]:
    """Interpolate flightpath control anchors (linear for 2 pts, centripetal Catmull-Rom for >=3 pts)."""
    pts = [np.asarray(p, dtype=np.float64) for p in anchors]
    if len(pts) < 2:
        return []

    if len(pts) == 2:
        ts = np.linspace(0.0, 1.0, 6)
        out = [(1.0 - t) * pts[0] + t * pts[1] for t in ts]
        return [[round(float(v), 4) for v in p] for p in out]

    # Centripetal Catmull-Rom (alpha=0.5) with reflected phantom endpoints
    p_ext = [2.0 * pts[0] - pts[1], *pts, 2.0 * pts[-1] - pts[-2]]
    sampled: list[np.ndarray] = []
    alpha = 0.5

    def _tj(ti: float, pa: np.ndarray, pb: np.ndarray) -> float:
        d = float(np.linalg.norm(pb - pa))
        return ti + max(1e-3, d) ** alpha

    for i in range(1, len(p_ext) - 2):
        p0, p1, p2, p3 = p_ext[i - 1], p_ext[i], p_ext[i + 1], p_ext[i + 2]
        t0 = 0.0
        t1 = _tj(t0, p0, p1)
        t2 = _tj(t1, p1, p2)
        t3 = _tj(t2, p2, p3)
        n_steps = max(2, samples_per_seg)
        for s_idx in range(n_steps):
            t = t1 + (t2 - t1) * (s_idx / n_steps)
            A1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
            A2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
            A3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
            B1 = (t2 - t) / (t2 - t0) * A1 + (t - t0) / (t2 - t0) * A2
            B2 = (t3 - t) / (t3 - t1) * A2 + (t - t1) / (t3 - t1) * A3
            C = (t2 - t) / (t2 - t1) * B1 + (t - t1) / (t2 - t1) * B2
            sampled.append(C)
    sampled.append(pts[-1])

    if len(sampled) > max_points:
        idxs = np.round(np.linspace(0, len(sampled) - 1, max_points)).astype(int)
        sampled = [sampled[i] for i in idxs]

    return [[round(float(v), 4) for v in p] for p in sampled]


def compute_nonlocal_clearance(
    pos: np.ndarray,
    center_wp: int,
    track: AIWTrack,
    local_arc_guard: float = 35.0,
) -> float:
    """Minimum 3D distance from pos to any non-local track edge (minus clamped road half-width)."""
    ds = cyclic_ds(track.s, float(track.s[center_wp]), track.total_len)
    mask = ds > min(local_arc_guard, track.total_len * 0.25)
    if not np.any(mask):
        return 999.0
    d_center = np.linalg.norm(track.pts[mask] - pos[None, :], axis=1)
    road_max = np.maximum(track.width[mask, 0], track.width[mask, 1])
    far_max = np.maximum(track.width[mask, 2], track.width[mask, 3])
    half_w = np.minimum(far_max, road_max + 2.5)
    return float(np.min(d_center - half_w))


def parse_existing_cam_blocks(cam_path: Path) -> tuple[str, list[tuple[str, str, str]]]:
    """Parse header and brace-balanced camera blocks (preserving nested MovementPath blocks)."""
    text = cam_path.read_text(encoding="latin-1", errors="replace")
    start_re = re.compile(r"(TrackingCam|StaticCam|LocalCam)=([^\s{]+)\s*\{", re.M)
    first = start_re.search(text)
    header = text[: first.start()] if first else "//[[gMa1.002f (c)2016    ]] [[            ]]\n"

    blocks: list[tuple[str, str, str]] = []
    pos = 0
    while True:
        m = start_re.search(text, pos)
        if not m:
            break
        ctype = m.group(1)
        cname = m.group(2)
        brace_open = text.find("{", m.start())
        depth = 0
        end_idx = brace_open
        for idx in range(brace_open, len(text)):
            ch = text[idx]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end_idx = idx
                    break
        if depth != 0:
            break
        blocks.append((ctype, cname, text[m.start() : end_idx + 1]))
        pos = end_idx + 1
    return header, blocks


def extract_group_positions_world(blocks: list[tuple[str, str, str]], group_bit: int = 1) -> np.ndarray:
    mask = 1 << (group_bit - 1)
    pts: list[list[float]] = []
    for ctype, _, body in blocks:
        if ctype == "LocalCam":
            continue
        gm = re.search(r"Groups=(\d+)", body)
        if not gm or not (int(gm.group(1)) & mask):
            continue
        pm = re.search(r"Position=\(([^)]+)\)", body)
        if pm:
            pts.append([-float(x) for x in pm.group(1).split(",")])
    return np.asarray(pts, dtype=np.float64) if pts else np.empty((0, 3), dtype=np.float64)


def parse_cam_group_to_placed(
    cam_path: Path,
    track: AIWTrack,
    group_bit: int,
    geom: rf2_gmt.SpatialTrackGeometry | None = None,
) -> list[PlacedCam]:
    """Load an existing camera group (1..4) from a .cam file into editable PlacedCam objects."""
    if not cam_path.exists():
        return []
    _, blocks = parse_existing_cam_blocks(cam_path)
    group_mask = 1 << (group_bit - 1)
    n = len(track.pts)
    placed: list[PlacedCam] = []

    for ctype, cname, body in blocks:
        if ctype == "LocalCam":
            continue
        gm = re.search(r"Groups=(\d+)", body)
        gv = int(gm.group(1)) if gm else 0
        if not (gv & group_mask):
            continue
        pm = re.search(r"Position=\(([^)]+)\)", body)
        am = re.search(r"ActivationLocation=\(([^)]+)\)", body)
        if not pm or not am:
            continue
        pos = -np.array([float(x) for x in pm.group(1).split(",")], dtype=np.float64)
        act_p = -np.array([float(x) for x in am.group(1).split(",")], dtype=np.float64)
        rm = re.search(r"ActivationRadius=\(([^)]+)\)", body)
        act_rad = float(rm.group(1)) if rm else 14.0
        fovm = re.search(r"Fov=\(([^)]+)\)", body)
        fov_vals = [float(x) for x in fovm.group(1).split(",")] if fovm else [35.0, 35.0]
        f1m = re.search(r"Flags1=\((\d+)\)", body)
        flags1 = int(f1m.group(1)) if f1m else 0
        trm = re.search(r"TrackingRate=\(([^)]+)\)", body)
        tr_rate = float(trm.group(1)) if trm else 18.0
        mrm = re.search(r"MovementRate=\(([^)]+)\)", body)
        mov_rate = float(mrm.group(1)) if mrm else 0.0

        cpts_matches = re.findall(r"ControlPoint=\(([^)]+)\)", body)
        ctrl_pts = [[-float(v) for v in m.split(",")] for m in cpts_matches]
        anchors = ctrl_pts if len(ctrl_pts) <= 4 else [ctrl_pts[i] for i in np.round(np.linspace(0, len(ctrl_pts) - 1, 4)).astype(int)]

        awp = int(np.argmin(np.sum((track.pts - act_p[None, :]) ** 2, axis=1)))
        nearest_wp = int(np.argmin(np.sum((track.pts - pos[None, :]) ** 2, axis=1)))
        seg_wps = max(4, int(round((act_rad * 2.5) / track.wp_step_m)))
        seg_e = (awp + seg_wps) % n

        orim = re.search(r"Orientation=\(([^)]+)\)", body)
        if orim and ctype == "StaticCam":
            ori = [float(x) for x in orim.group(1).split(",")]
            aim = aim_from_rf2_orientation(pos, ori[0], ori[1], dist=max(30.0, float(np.linalg.norm(act_p - pos))))
        else:
            aim = act_p + np.array([0.0, 0.85, 0.0])

        dy_road = float(pos[1] - track.pts[nearest_wp, 1])
        gy = geom.sample_ground_y(float(pos[0]), float(pos[2]), float(pos[1] - 1.8), max_delta=10.0) if geom else None
        dy_ground = float(pos[1] - gy) if gy is not None else dy_road
        h_dist = float(math.hypot(pos[0] - track.pts[nearest_wp, 0], pos[2] - track.pts[nearest_wp, 2]))
        d_other = compute_nonlocal_clearance(act_p, awp, track, local_arc_guard=35.0)

        placed.append(
            PlacedCam(
                name=cname,
                cam_type=ctype,
                group=group_bit,
                groups_mask=gv,
                pos=pos,
                aim=aim,
                act_pos=act_p,
                act_radius=act_rad,
                act_wp=awp,
                seg_start_wp=awp,
                seg_end_wp=seg_e,
                fov_min=float(fov_vals[0]),
                fov_max=float(fov_vals[-1]),
                flags1=flags1,
                tracking_rate=tr_rate,
                tier="existing",
                dy_ground=dy_ground,
                dy_road=dy_road,
                horiz_dist=h_dist,
                vis_span_m=round(seg_wps * track.wp_step_m, 1),
                hairpin_clearance=d_other,
                is_hairpin=bool(track.is_hairpin[nearest_wp]),
                is_village=False,
                movement_rate=mov_rate,
                flightpath_anchors=anchors,
                control_points=ctrl_pts,
            )
        )

    placed.sort(key=lambda c: c.act_wp)
    max_span_wps = max(8, int(round(600.0 / track.wp_step_m)))
    if len(placed) >= 2:
        for i, cam in enumerate(placed):
            next_awp = placed[(i + 1) % len(placed)].act_wp
            span_wps = (next_awp - cam.act_wp) % n
            if span_wps <= 0:
                span_wps = min(n, max_span_wps)
            span_wps = max(8, min(span_wps, max_span_wps))
            cam.seg_start_wp = cam.act_wp
            cam.seg_end_wp = (cam.act_wp + span_wps) % n
            cam.vis_span_m = round(span_wps * track.wp_step_m, 1)
    elif len(placed) == 1:
        span_wps = min(n - 1, max(8, int(round(300.0 / track.wp_step_m))))
        placed[0].seg_start_wp = placed[0].act_wp
        placed[0].seg_end_wp = (placed[0].act_wp + span_wps) % n
        placed[0].vis_span_m = round(span_wps * track.wp_step_m, 1)
    return placed


def detect_village_mask(track: AIWTrack, geom: rf2_gmt.SpatialTrackGeometry) -> np.ndarray:
    """Detect waypoints surrounded by nearby building/wall geometry."""
    n = len(track.pts)
    mask = np.zeros(n, dtype=bool)
    b_min = geom.tri_min[geom.n_ground_tris :]
    b_max = geom.tri_max[geom.n_ground_tris :]
    if len(b_min) == 0:
        return mask
    b_centers = 0.5 * (b_min + b_max)
    step = max(1, int(round(25.0 / track.wp_step_m)))
    pad = max(1, int(round(18.0 / track.wp_step_m)))
    for i in range(0, n, step):
        p = track.pts[i]
        near = (
            (np.abs(b_centers[:, 0] - p[0]) < 28.0)
            & (np.abs(b_centers[:, 2] - p[2]) < 28.0)
            & (np.abs(b_centers[:, 1] - p[1]) < 14.0)
        )
        if int(np.sum(near)) >= 12:
            for k in range(i - pad, i + pad + 1):
                mask[k % n] = True
    return mask


def generate_candidates(
    track: AIWTrack,
    geom: rf2_gmt.SpatialTrackGeometry,
    ref_world_pos: np.ndarray,
    village_mask: np.ndarray,
    eye_height: float = 1.80,
) -> list[CandidateCam]:
    """Generate and 3D-raycast Tier-1 crowd + Tier-2 embankment spectator candidates with foliage hints."""
    n = len(track.pts)
    wstep = track.wp_step_m
    raw_specs: list[tuple[int, int, str, np.ndarray, float, float]] = []

    # --- Tier 1: Crowd-anchored candidates ---
    if len(geom.crowd_pts) > 0:
        cpts = geom.crowd_pts
        best_wi = np.empty(len(cpts), dtype=np.int32)
        best_d = np.empty(len(cpts), dtype=np.float64)
        for i0 in range(0, len(cpts), 500):
            sub = cpts[i0 : i0 + 500]
            d2 = np.sum((sub[:, None, :] - track.pts[None, :, :]) ** 2, axis=2)
            wi = np.argmin(d2, axis=1)
            best_wi[i0 : i0 + 500] = wi
            best_d[i0 : i0 + 500] = np.sqrt(d2[np.arange(len(sub)), wi])

        bin_wps = max(1, int(round(30.0 / wstep)))
        bin_buckets: dict[int, list[tuple[float, int, np.ndarray]]] = {}
        for idx in range(len(cpts)):
            d = float(best_d[idx])
            wi = int(best_wi[idx])
            road_min = float(min(track.width[wi, 0], track.width[wi, 1]))
            if d < road_min + 0.8 or d > 22.0:
                continue
            p = cpts[idx].astype(np.float64)
            dy_road = float(p[1] - track.pts[wi, 1])
            if dy_road < -0.6 or dy_road > 6.5:
                continue
            b_id = wi // bin_wps
            pref = abs(d - 7.5) + (0.0 if dy_road >= 0.0 else 2.0)
            bin_buckets.setdefault(b_id, []).append((pref, wi, p))

        for _b_id, items in sorted(bin_buckets.items()):
            items.sort(key=lambda x: x[0])
            _pref, wi, p = items[0]
            cam_p = np.array([p[0], p[1] + eye_height, p[2]], dtype=np.float64)
            raw_specs.append((wi, 0, "crowd", cam_p, float(p[1]), float(cam_p[1] - track.pts[wi, 1])))

    # --- Tier 2: Roadside / embankment / hairpin-bank candidates ---
    dense_m = 15.0 if track.total_len < 12000.0 else 20.0
    sample_step = max(1, int(round(dense_m / wstep)))
    for k_i, wi in enumerate(range(0, n, sample_step)):
        if not (track.is_hairpin[wi] or village_mask[wi]) and (k_i % 2 != 0):
            continue
        p_road = track.pts[wi]
        lat = track.lat_left[wi]
        offsets = (1.5, 3.5) if village_mask[wi] else (2.0, 6.5)
        for side in (1, -1):
            coll_w = float(track.dwidth[wi, 0] if side == 1 else track.dwidth[wi, 1])
            road_w = float(track.width[wi, 0] if side == 1 else track.width[wi, 1])
            base_w = min(max(coll_w, road_w), road_w + 2.5)
            for extra in offsets:
                xz = p_road + side * lat * (base_w + extra)
                gy = geom.sample_ground_y(float(xz[0]), float(xz[2]), float(p_road[1]), max_delta=10.0)
                if gy is None:
                    # Fallback to road elevation when roadside bank GMT is missing
                    if extra <= 2.5:
                        gy = float(p_road[1])
                    else:
                        continue
                dy_g = gy - float(p_road[1])
                if dy_g < -0.8 or dy_g > 7.5:
                    continue
                cam_p = np.array([xz[0], gy + eye_height, xz[2]], dtype=np.float64)
                raw_specs.append((wi, side, "bank", cam_p, gy, float(cam_p[1] - p_road[1])))

    print(f"[rf2_cam_gen] Raw candidates before LOS filter: {len(raw_specs)}", flush=True)
    if not raw_specs:
        return []

    cand_pts = np.asarray([r[3] for r in raw_specs], dtype=np.float64)
    road_max = np.maximum(track.width[:, 0], track.width[:, 1])
    far_max = np.maximum(track.width[:, 2], track.width[:, 3])
    half_ws = np.minimum(far_max, road_max + 2.5)

    min_road_clear = np.empty(len(cand_pts), dtype=np.float64)
    for i0 in range(0, len(cand_pts), 500):
        sub = cand_pts[i0 : i0 + 500]
        d_xz = np.hypot(
            sub[:, None, 0] - track.pts[None, :, 0],
            sub[:, None, 2] - track.pts[None, :, 2],
        )
        clear = d_xz - road_max[None, :]
        min_road_clear[i0 : i0 + 500] = np.min(clear, axis=1)

    ref_dist = np.full(len(cand_pts), 999.0, dtype=np.float64)
    if len(ref_world_pos) > 0:
        for i0 in range(0, len(cand_pts), 500):
            sub = cand_pts[i0 : i0 + 500]
            d = np.linalg.norm(sub[:, None, :] - ref_world_pos[None, :, :], axis=2)
            ref_dist[i0 : i0 + 500] = np.min(d, axis=1)

    wp_nonlocal_clear = np.empty(n, dtype=np.float64)
    local_guard = min(35.0, track.total_len * 0.25)
    for i0 in range(0, n, 200):
        hi = min(n, i0 + 200)
        sub_pts = track.pts[i0:hi]
        d_mat = np.linalg.norm(sub_pts[:, None, :] - track.pts[None, :, :], axis=2)
        for k, wi in enumerate(range(i0, hi)):
            ds = cyclic_ds(track.s, float(track.s[wi]), track.total_len)
            row = d_mat[k] - half_ws
            row[ds <= local_guard] = 999.0
            wp_nonlocal_clear[wi] = float(np.min(row))

    max_app_wps = max(8, min(n // 3, int(round(min(250.0, track.total_len * 0.35) / wstep))))
    max_dep_wps = max(6, min(n // 3, int(round(min(220.0, track.total_len * 0.30) / wstep))))
    coarse_step = max(1, int(round(20.0 / wstep)))
    fine_step = max(1, int(round(10.0 / wstep)))
    act_step = max(1, int(round(10.0 / wstep)))
    act_margin = max(2, int(round(20.0 / wstep)))

    car_pts = (track.pts + np.array([0.0, 0.90, 0.0])).astype(np.float32)
    candidates: list[CandidateCam] = []
    cid = 0

    for idx, (wi, side, tier, cam_p, gy, dy_road) in enumerate(raw_specs):
        if idx > 0 and idx % 2000 == 0:
            print(f"[rf2_cam_gen]   LOS progress: {idx}/{len(raw_specs)} (valid={len(candidates)})", flush=True)
        if min_road_clear[idx] < 1.0:
            continue
        cp32 = cam_p.astype(np.float32)
        if geom.check_point_inside_building(cp32):
            continue
        if geom.check_point_in_foliage(cp32):
            continue

        if not geom.is_segment_visible(cp32, car_pts[wi]):
            if not (geom.is_segment_visible(cp32, car_pts[(wi - 1) % n]) or geom.is_segment_visible(cp32, car_pts[(wi + 1) % n])):
                continue

        s_rel = 0
        for step in range(coarse_step, max_app_wps + 1, coarse_step):
            if geom.is_segment_visible(cp32, car_pts[(wi - step) % n]):
                s_rel = -step
            else:
                if step + coarse_step <= max_app_wps and geom.is_segment_visible(cp32, car_pts[(wi - (step + coarse_step)) % n]):
                    continue
                break
        if s_rel < 0 and (-s_rel + fine_step) <= max_app_wps and geom.is_segment_visible(cp32, car_pts[(wi + s_rel - fine_step) % n]):
            s_rel -= fine_step
        elif s_rel == 0 and geom.is_segment_visible(cp32, car_pts[(wi - fine_step) % n]):
            s_rel = -fine_step

        e_rel = 0
        for step in range(coarse_step, max_dep_wps + 1, coarse_step):
            if geom.is_segment_visible(cp32, car_pts[(wi + step) % n]):
                e_rel = step
            else:
                if step + coarse_step <= max_dep_wps and geom.is_segment_visible(cp32, car_pts[(wi + (step + coarse_step)) % n]):
                    continue
                break
        if (e_rel + fine_step) <= max_dep_wps and geom.is_segment_visible(cp32, car_pts[(wi + e_rel + fine_step) % n]):
            e_rel += fine_step

        horiz_dist = float(math.hypot(cam_p[0] - track.pts[wi, 0], cam_p[2] - track.pts[wi, 2]))
        if s_rel > -fine_step or e_rel < fine_step:
            continue
        span_m = float((e_rel - s_rel) * wstep)
        min_req_span = 30.0 if track.total_len < 3000.0 else (45.0 if (track.is_hairpin[wi] or village_mask[wi]) else 80.0)
        if span_m < min_req_span:
            continue

        valid_acts: list[int] = []
        hi_r = min(e_rel - act_margin, -1)
        if hi_r < s_rel:
            hi_r = min(e_rel - 1, -1)
        for r in range(s_rel, hi_r + 1, act_step):
            w_cand = (wi + r) % n
            r_min = float(half_ws[w_cand]) + 2.5
            if wp_nonlocal_clear[w_cand] > r_min + 4.2:
                if geom.is_segment_visible(cp32, car_pts[w_cand]):
                    valid_acts.append(r)
                    if r + 1 <= hi_r:
                        w_next = (wi + r + 1) % n
                        rn_min = float(half_ws[w_next]) + 2.5
                        if wp_nonlocal_clear[w_next] > rn_min + 4.2:
                            valid_acts.append(r + 1)
        if not valid_acts:
            continue

        f_hits = geom.count_foliage_hits(cp32, car_pts[wi]) + geom.count_foliage_hits(
            cp32, car_pts[(wi + s_rel // 2) % n]
        )

        score = 0.0
        if tier == "crowd":
            score += 4.5
        if 4.0 <= horiz_dist <= 14.0:
            score += 2.5
        elif horiz_dist < 2.5:
            score -= 2.5
        if 1.6 <= dy_road <= 4.5:
            score += 1.5
        app_len = -s_rel * wstep
        dep_len = e_rel * wstep
        score += min(app_len, 180.0) * 0.025 + min(dep_len, 100.0) * 0.012
        local_hp = bool(np.any(track.is_hairpin[(wi + np.arange(s_rel, e_rel + 1)) % n]))
        if local_hp:
            hp_cov = float(np.sum(np.abs(track.kappa[(wi + np.arange(s_rel, e_rel + 1)) % n])))
            score += min(hp_cov * 18.0, 5.0)
        if ref_dist[idx] < 10.0:
            score -= 2.0
        score -= min(f_hits * 1.1, 5.5)

        candidates.append(
            CandidateCam(
                cid=cid,
                wp_idx=wi,
                side=side,
                tier=tier,
                pos=cam_p,
                ground_y=gy,
                dy_road=dy_road,
                horiz_dist=horiz_dist,
                vis_start_rel=s_rel,
                vis_end_rel=e_rel,
                vis_span_m=span_m,
                score=score,
                valid_act_rels=valid_acts,
                foliage_hits=f_hits,
            )
        )
        cid += 1

    return candidates


def _solve_linear_dp(
    track: AIWTrack,
    candidates: list[CandidateCam],
    start_wp: int,
    cam_penalty: float,
    target_count: int,
) -> list[tuple[CandidateCam, int, int, int]] | None:
    """Solve minimum-cost sequential cover around [start_wp .. start_wp + N] with exact handoffs."""
    n = len(track.pts)
    wstep = track.wp_step_m
    avg_seg_m = track.total_len / max(4, target_count)
    ideal_default_wps = max(3.0, avg_seg_m / wstep)
    min_seg_base = max(2, int(round(max(18.0, avg_seg_m * 0.35) / wstep)))
    min_seg_hp = max(2, int(round(max(14.0, avg_seg_m * 0.25) / wstep)))
    max_seg_wps = max(min_seg_base + 4, int(round(min(500.0, max(240.0, avg_seg_m * 2.5)) / wstep)))
    bridge_max = max(4, int(round(140.0 / wstep)))
    wrap_shift_lim = min(n - 1, max(12, int(round(250.0 / wstep))))

    act_at: list[list[tuple[CandidateCam, int, int]]] = [[] for _ in range(n + 1)]
    for c in candidates:
        u_wi = (c.wp_idx - start_wp) % n
        shifts = (0, n) if u_wi < wrap_shift_lim else (0,)
        for shift in shifts:
            cw = u_wi + shift
            vb = cw + c.vis_end_rel
            for r in c.valid_act_rels:
                u = cw + r
                if 0 <= u < n and cw < n:
                    if cw >= u + 1 and vb >= u + min_seg_hp:
                        act_at[u].append((c, cw, vb))

    for u in range(n):
        if len(act_at[u]) > 10:
            pref_lead = 0.65 * ideal_default_wps
            act_at[u].sort(
                key=lambda x: x[0].score + 0.05 * min(x[2] - u, ideal_default_wps * 1.4) - 0.08 * abs((x[1] - u) - pref_lead),
                reverse=True,
            )
            act_at[u] = act_at[u][:10]

    INF = 1e18
    dp = [INF] * (n + 1)
    parent: list[tuple[int, CandidateCam, int, int] | None] = [None] * (n + 1)
    dp[0] = 0.0

    for u in range(n):
        if dp[u] >= INF * 0.5 or not act_at[u]:
            continue
        wi_u = (start_wp + u) % n
        ideal_wps = max(3.0, ideal_default_wps * (0.65 if track.is_hairpin[wi_u] else 1.0))

        for c, cw, vb in act_at[u][:8]:
            min_seg = min_seg_hp if track.is_hairpin[(start_wp + cw) % n] else min_seg_base
            lo_v = max(u + min_seg, cw + 1)
            hi_v = min(n, vb, u + max_seg_wps)
            base_cost = dp[u] + cam_penalty - c.score * 1.4
            if lo_v <= hi_v:
                for v in range(lo_v, hi_v + 1):
                    if v != n and not act_at[v]:
                        continue
                    seg_wps = float(v - u)
                    len_pen = ((seg_wps - ideal_wps) / ideal_wps) ** 2 * 4.0
                    dep_pen = 1.5 if (v - cw) < 2 else 0.0
                    tot = base_cost + len_pen + dep_pen
                    if tot < dp[v]:
                        dp[v] = tot
                        parent[v] = (u, c, cw, v)

            bridge_start = max(lo_v, hi_v + 1)
            bridge_end = min(n, hi_v + bridge_max)
            for v in range(bridge_start, bridge_end + 1):
                if v != n and not act_at[v]:
                    continue
                gap_wps = v - hi_v
                gap_pen = 30.0 + gap_wps * 8.0
                seg_wps = float(v - u)
                len_pen = ((seg_wps - ideal_wps) / ideal_wps) ** 2 * 4.0
                tot = base_cost + len_pen + gap_pen
                if tot < dp[v]:
                    dp[v] = tot
                    parent[v] = (u, c, cw, v)
                break

    if dp[n] >= INF * 0.5:
        return None

    chain: list[tuple[CandidateCam, int, int, int]] = []
    cur = n
    while cur > 0:
        p = parent[cur]
        assert p is not None
        u, c, cw, v = p
        chain.append((c, cw, u, v))
        cur = u
    chain.reverse()
    return chain


def solve_lap_coverage(
    track: AIWTrack,
    candidates: list[CandidateCam],
    target_count: int = 275,
) -> list[tuple[CandidateCam, int, int, int]]:
    """Binary search cam_penalty to select target_count cameras covering the closed track loop."""
    if not candidates:
        raise RuntimeError("No valid off-track camera candidates survived geometry & LOS checks.")

    n = len(track.pts)
    act_counts = np.zeros(n, dtype=np.int32)
    for c in candidates:
        for r in c.valid_act_rels:
            act_counts[(c.wp_idx + r) % n] += 1

    best_start = int(np.argmax(act_counts))
    for wi in range(0, min(500, n)):
        if act_counts[wi] >= 2 and not track.is_hairpin[wi]:
            best_start = wi
            break

    start_candidates: list[int] = [best_start]
    argmax_wp = int(np.argmax(act_counts))
    if argmax_wp not in start_candidates and act_counts[argmax_wp] >= 1:
        start_candidates.append(argmax_wp)
    for frac in (0.25, 0.5, 0.75, 0.12):
        w_try = int(round(frac * n)) % n
        # Scan a small window for nearest active WP
        for off in range(min(30, n)):
            wc = (w_try + off) % n
            if act_counts[wc] >= 1:
                if wc not in start_candidates:
                    start_candidates.append(wc)
                break

    chosen_start = best_start
    best_chain: list[tuple[CandidateCam, int, int, int]] | None = None
    best_diff = 10**9
    for s_wp in start_candidates[:6]:
        probe = _solve_linear_dp(track, candidates, s_wp, 5.0, target_count=target_count)
        if probe is not None:
            chosen_start = s_wp
            best_chain = probe
            best_diff = abs(len(probe) - target_count)
            break

    lo_p, hi_p = -20.0, 80.0
    tol = max(1, int(round(target_count * 0.06)))

    for _ in range(12):
        mid = 0.5 * (lo_p + hi_p)
        chain = _solve_linear_dp(track, candidates, chosen_start, mid, target_count=target_count)
        if chain is None:
            hi_p = mid
            continue
        cnt = len(chain)
        diff = abs(cnt - target_count)
        if diff < best_diff:
            best_diff = diff
            best_chain = chain
        if diff <= tol:
            break
        if cnt > target_count:
            lo_p = mid
        else:
            hi_p = mid

    if best_chain is None:
        raise RuntimeError("DP solver failed to find a continuous camera chain around the lap.")

    out: list[tuple[CandidateCam, int, int, int]] = []
    for c, _cw, u, v in best_chain:
        act_wp = (chosen_start + u) % n
        end_wp = (chosen_start + v) % n
        out.append((c, act_wp, act_wp, end_wp))

    rot = min(range(len(out)), key=lambda idx: out[idx][1])
    return out[rot:] + out[:rot]


def _build_auto_flightpath(
    track: AIWTrack,
    geom: rf2_gmt.SpatialTrackGeometry,
    cand: CandidateCam,
    style: str,
    eye_height: float,
    road_max: np.ndarray,
    fp_idx: int,
) -> tuple[list[list[float]], list[list[float]], float] | None:
    """Construct and validate a roadside dolly or rising crane flightpath around cand.wp_idx."""
    n = len(track.pts)
    wstep = track.wp_step_m
    is_crane = (style == "crane") or (style == "mixed" and (fp_idx % 2 == 1))
    span_offsets_m = (-20.0, -7.0, 7.0, 20.0) if not is_crane else (-18.0, 0.0, 18.0)

    # Determine consistent lateral side (+1 left or -1 right)
    side = cand.side
    if side == 0:
        d_vec = cand.pos - track.pts[cand.wp_idx]
        proj = float(d_vec[0] * track.lat_left[cand.wp_idx, 0] + d_vec[2] * track.lat_left[cand.wp_idx, 2])
        side = 1 if proj >= 0 else -1

    lat_offset = max(4.5, min(cand.horiz_dist, 14.0))
    anchors: list[list[float]] = []
    anchor_wps: list[int] = []

    for ai, offset_m in enumerate(span_offsets_m):
        wi = (cand.wp_idx + int(round(offset_m / wstep))) % n
        anchor_wps.append(wi)
        p_road = track.pts[wi]
        lat = track.lat_left[wi]
        xz = p_road + side * lat * lat_offset
        gy = geom.sample_ground_y(float(xz[0]), float(xz[2]), float(p_road[1]), max_delta=10.0)
        if gy is None:
            gy = float(p_road[1])
        extra_h = (ai / max(1, len(span_offsets_m) - 1)) * 7.5 if is_crane else 0.0
        pt = [round(float(xz[0]), 3), round(float(gy + eye_height + extra_h), 3), round(float(xz[2]), 3)]
        anchors.append(pt)

    ctrl_pts = interpolate_flightpath(anchors, samples_per_seg=4, max_points=24)
    if len(ctrl_pts) < 4:
        return None

    ctrl_arr = np.asarray(ctrl_pts, dtype=np.float32)
    # Validate all control points: off-road, clear of buildings/foliage, and visible to nearest track WP
    for cp in ctrl_arr:
        d2 = np.sum((track.pts[:, [0, 2]] - cp[None, [0, 2]]) ** 2, axis=1)
        nearest_wi = int(np.argmin(d2))
        d_xz = np.sqrt(d2) - road_max
        if float(np.min(d_xz)) < 1.2:
            return None
        if geom.check_point_inside_building(cp):
            return None
        if geom.check_point_in_foliage(cp):
            return None
        car_tgt = (track.pts[nearest_wi] + np.array([0.0, 0.90, 0.0])).astype(np.float32)
        if not geom.is_segment_visible(cp, car_tgt):
            return None

    path_len = float(np.sum(np.linalg.norm(np.diff(ctrl_arr, axis=0), axis=1)))
    mov_rate = round(float(np.clip(2.2 / max(path_len, 15.0), 0.02, 0.075)), 4)
    return anchors, ctrl_pts, mov_rate


def _placed_from_override_entry(
    entry: dict,
    track: AIWTrack,
    geom: rf2_gmt.SpatialTrackGeometry,
    target_group: int,
) -> PlacedCam:
    """Create a PlacedCam directly from an added UI entry (e.g., user-drawn flightpath cam)."""
    n = len(track.pts)
    name = str(entry.get("name") or f"CUSTOM{target_group}_001")
    cam_type = str(entry.get("type") or "TrackingCam")
    if cam_type not in ("TrackingCam", "StaticCam"):
        cam_type = "TrackingCam"
    groups_mask = int(entry.get("groups_mask") or (1 << (target_group - 1)))

    anchors = [list(map(float, p)) for p in (entry.get("flightpath_anchors") or [])]
    ctrl_pts = interpolate_flightpath(anchors) if len(anchors) >= 2 else []
    if ctrl_pts:
        pos = np.asarray(ctrl_pts[0], dtype=np.float64)
        mov_rate = float(entry.get("movement_rate") or 0.04)
    else:
        pos = np.asarray(entry.get("pos") or track.pts[0] + np.array([6.0, 1.8, 0.0]), dtype=np.float64)
        mov_rate = 0.0

    awp = int(entry.get("act_wp") if "act_wp" in entry else np.argmin(np.sum((track.pts - pos[None, :]) ** 2, axis=1))) % n
    act_p = track.pts[awp].copy()
    aim_raw = entry.get("aim")
    aim = np.asarray(aim_raw, dtype=np.float64) if aim_raw else (act_p + np.array([0.0, 0.85, 0.0]))
    fov = float(entry.get("fov") or 34.0)
    flags1 = int(entry.get("flags1") or 0)

    r_min = float(min(max(track.width[awp, 2], track.width[awp, 3]), max(track.width[awp, 0], track.width[awp, 1]) + 2.5)) + 2.5
    d_other = compute_nonlocal_clearance(act_p, awp, track, local_arc_guard=35.0)
    r_safe = max(r_min, min(14.0, d_other - 4.0))

    gy = geom.sample_ground_y(float(pos[0]), float(pos[2]), float(pos[1] - 1.8), max_delta=10.0)
    dy_ground = float(pos[1] - gy) if gy is not None else 1.8
    dy_road = float(pos[1] - track.pts[awp, 1])
    h_dist = float(math.hypot(pos[0] - track.pts[awp, 0], pos[2] - track.pts[awp, 2]))
    seg_wps = max(6, int(round(80.0 / track.wp_step_m)))

    return PlacedCam(
        name=name,
        cam_type=cam_type,
        group=target_group,
        groups_mask=groups_mask,
        pos=pos,
        aim=aim,
        act_pos=act_p,
        act_radius=float(r_safe),
        act_wp=awp,
        seg_start_wp=awp,
        seg_end_wp=(awp + seg_wps) % n,
        fov_min=fov,
        fov_max=fov,
        flags1=flags1,
        tracking_rate=18.0,
        tier="flightpath" if ctrl_pts else "custom",
        dy_ground=dy_ground,
        dy_road=dy_road,
        horiz_dist=h_dist,
        vis_span_m=round(seg_wps * track.wp_step_m, 1),
        hairpin_clearance=d_other,
        is_hairpin=bool(track.is_hairpin[awp]),
        is_village=False,
        foliage_hits=0,
        movement_rate=mov_rate,
        flightpath_anchors=anchors,
        control_points=ctrl_pts,
    )


def build_placed_cameras(
    track: AIWTrack,
    geom: rf2_gmt.SpatialTrackGeometry,
    chain: list[tuple[CandidateCam, int, int, int]],
    village_mask: np.ndarray,
    *,
    target_group: int = 2,
    eye_height: float = 1.80,
    static_ratio: float = 0.13,
    flightpath_ratio: float = 0.10,
    flightpath_style: str = "dolly",
    overrides: dict | None = None,
) -> list[PlacedCam]:
    """Assign StaticCam/TrackingCam/Flightpath types, fixed FOV, Flags1, Groups bitmask, and safe ActivationRadius."""
    n = len(track.pts)
    m = len(chain)
    wstep = track.wp_step_m
    default_groups_mask = 1 << (target_group - 1)
    road_max = np.maximum(track.width[:, 0], track.width[:, 1])

    ov_by_name: dict[str, dict] = {}
    if overrides and isinstance(overrides.get("cameras"), dict):
        ov_by_name = overrides["cameras"]

    # Score StaticCam suitability
    static_scores: list[tuple[float, int]] = []
    for idx, (c, act_wp, seg_s, seg_e) in enumerate(chain):
        seg_len_m = float(((seg_e - seg_s) % n) * wstep)
        if seg_len_m > 265.0 or c.horiz_dist > 16.0:
            continue
        sc = 0.0
        if village_mask[c.wp_idx]:
            sc += 3.0
        if c.horiz_dist <= 9.0:
            sc += 2.0
        if not track.is_hairpin[c.wp_idx]:
            sc += 2.5
        sc += max(0.0, (265.0 - seg_len_m) * 0.03)
        static_scores.append((sc, idx))

    static_scores.sort(reverse=True)
    target_statics = max(1, int(round(m * static_ratio))) if static_ratio > 0 and m >= 4 else 0
    static_idxs: set[int] = set()
    for _sc, idx in static_scores:
        if any(((idx - prev) % m) <= 2 or ((prev - idx) % m) <= 2 for prev in static_idxs):
            continue
        static_idxs.add(idx)
        if len(static_idxs) >= target_statics:
            break

    # Score auto-flightpath TrackingCam suitability (clear straights/fast sweepers)
    fp_data_by_idx: dict[int, tuple[list[list[float]], list[list[float]], float]] = {}
    if flightpath_style != "off" and flightpath_ratio > 0 and m >= 4:
        fp_candidates: list[tuple[float, int]] = []
        for idx, (c, _awp, seg_s, seg_e) in enumerate(chain):
            if idx in static_idxs or track.is_hairpin[c.wp_idx] or village_mask[c.wp_idx]:
                continue
            seg_len_m = float(((seg_e - seg_s) % n) * wstep)
            if seg_len_m < 80.0 or c.vis_span_m < 90.0:
                continue
            fscore = c.vis_span_m * 0.03 + seg_len_m * 0.02 - abs(c.horiz_dist - 8.0) * 0.25 - c.foliage_hits * 1.5
            fp_candidates.append((fscore, idx))
        fp_candidates.sort(reverse=True)
        target_fps = max(1, int(round(m * flightpath_ratio)))
        chosen_fps: set[int] = set()
        for _sc, idx in fp_candidates:
            if any(((idx - prev) % m) <= 2 or ((prev - idx) % m) <= 2 for prev in chosen_fps):
                continue
            c = chain[idx][0]
            built = _build_auto_flightpath(track, geom, c, flightpath_style, eye_height, road_max, len(chosen_fps))
            if built is not None:
                chosen_fps.add(idx)
                fp_data_by_idx[idx] = built
                if len(chosen_fps) >= target_fps:
                    break

    # Activation point visibility pass
    act_positions: list[np.ndarray] = []
    act_wps: list[int] = []
    cam_positions: list[np.ndarray] = []
    for idx, (c, act_wp, _seg_s, _seg_e) in enumerate(chain):
        if idx in fp_data_by_idx:
            pos = np.asarray(fp_data_by_idx[idx][1][0], dtype=np.float64)
        else:
            pos = c.pos.copy()
        awp = act_wp
        act_p = track.pts[awp].copy()
        pos32 = pos.astype(np.float32)
        tgt32 = (act_p + np.array([0.0, 0.90, 0.0])).astype(np.float32)
        if not geom.is_segment_visible(pos32, tgt32):
            best_r = min(
                c.valid_act_rels,
                key=lambda r: (
                    0
                    if geom.is_segment_visible(
                        pos32, (track.pts[(c.wp_idx + r) % n] + np.array([0.0, 0.90, 0.0])).astype(np.float32)
                    )
                    else 1,
                    abs(((c.wp_idx + r) % n) - awp),
                ),
            )
            awp = (c.wp_idx + best_r) % n
            act_p = track.pts[awp].copy()
        act_positions.append(act_p)
        act_wps.append(awp)
        cam_positions.append(pos)

    act_arr = np.asarray(act_positions, dtype=np.float64)
    placed: list[PlacedCam] = []
    tr_num = 1
    st_num = 1
    fp_num = 1

    for idx, (c, _awp, seg_s, seg_e) in enumerate(chain):
        is_static = idx in static_idxs
        is_fp = idx in fp_data_by_idx
        if is_static:
            name = f"STATIC{target_group}_{st_num:03d}"
            st_num += 1
        elif is_fp:
            name = f"FLIGHT{target_group}_{fp_num:03d}"
            fp_num += 1
        else:
            name = f"TRACKING{target_group}_{tr_num:03d}"
            tr_num += 1

        pos = cam_positions[idx].copy()
        awp = act_wps[idx]
        act_p = act_positions[idx].copy()
        cam_type = "StaticCam" if is_static else "TrackingCam"
        groups_mask = default_groups_mask

        anchors: list[list[float]] = []
        ctrl_pts: list[list[float]] = []
        mov_rate = 0.0
        if is_fp:
            anchors, ctrl_pts, mov_rate = fp_data_by_idx[idx]

        ov = ov_by_name.get(name, {})
        if ov.get("delete"):
            continue
        if "groups_mask" in ov:
            groups_mask = max(1, min(15, int(ov["groups_mask"])))
        if "flightpath_anchors" in ov:
            anchors = [list(map(float, p)) for p in ov["flightpath_anchors"]]
            ctrl_pts = interpolate_flightpath(anchors) if len(anchors) >= 2 else []
            if ctrl_pts:
                pos = np.asarray(ctrl_pts[0], dtype=np.float64)
                mov_rate = float(ov.get("movement_rate") or mov_rate or 0.04)
            else:
                mov_rate = 0.0
        elif "movement_rate" in ov:
            mov_rate = float(ov["movement_rate"])

        if "pos" in ov and not ("flightpath_anchors" in ov and ctrl_pts):
            pos = np.asarray(ov["pos"], dtype=np.float64)
        elif "dx" in ov or "dy" in ov or "dz" in ov:
            pos = pos + np.array([float(ov.get("dx", 0.0)), float(ov.get("dy", 0.0)), float(ov.get("dz", 0.0))])

        if "act_wp" in ov:
            awp = int(ov["act_wp"]) % n
            act_p = track.pts[awp].copy()
        if "type" in ov and ov["type"] in ("TrackingCam", "StaticCam"):
            cam_type = ov["type"]

        r_min = float(min(max(track.width[awp, 2], track.width[awp, 3]), max(track.width[awp, 0], track.width[awp, 1]) + 2.5)) + 2.5
        d_other = compute_nonlocal_clearance(act_p, awp, track, local_arc_guard=35.0)
        if len(act_arr) > 1:
            peer_dists = np.linalg.norm(act_arr - act_p[None, :], axis=1)
            peer_dists[idx] = 1e9
            d_peer = float(np.min(peer_dists))
        else:
            d_peer = 999.0

        r_safe = min(14.0, d_other - 4.0, 0.5 * d_peer - 3.0)
        if r_safe < r_min:
            r_safe = r_min

        if cam_type == "StaticCam":
            fov_min = 29.0
            fov_max = float(np.clip(30.0 + (12.0 - min(c.horiz_dist, 12.0)) * 0.9, 30.0, 42.0))
            ahead_k = max(1, int(round(15.0 / wstep)))
            aim = track.pts[(c.wp_idx + ahead_k) % n] + np.array([0.0, 0.85, 0.0])
        else:
            fov_min = 38.0
            fov_max = float(np.clip(40.0 - c.horiz_dist * 0.95, 21.0, 38.0))
            aim = act_p + np.array([0.0, 0.85, 0.0])

        if "aim" in ov and ov["aim"]:
            aim = np.asarray(ov["aim"], dtype=np.float64)
        if "fov" in ov:
            fov_max = float(ov["fov"])

        if "flags1" in ov:
            flags1 = int(ov["flags1"])
        elif idx % 19 == 7 and c.horiz_dist <= 11.0:
            flags1 = 12
        elif idx % 9 == 3:
            flags1 = 4
        elif (c.tier == "crowd" and idx % 3 == 1) or (village_mask[c.wp_idx] and idx % 4 == 2):
            flags1 = 8
        else:
            flags1 = 0

        tr_rate = float(np.clip(16.0 + max(0.0, 14.0 - c.horiz_dist) * 0.7, 16.0, 24.0))

        placed.append(
            PlacedCam(
                name=name,
                cam_type=cam_type,
                group=target_group,
                groups_mask=groups_mask,
                pos=pos,
                aim=aim,
                act_pos=act_p,
                act_radius=float(r_safe),
                act_wp=awp,
                seg_start_wp=seg_s,
                seg_end_wp=seg_e,
                fov_min=fov_min,
                fov_max=fov_max,
                flags1=flags1,
                tracking_rate=tr_rate,
                tier="flightpath" if ctrl_pts else c.tier,
                dy_ground=float(pos[1] - c.ground_y),
                dy_road=float(pos[1] - track.pts[awp, 1]),
                horiz_dist=c.horiz_dist,
                vis_span_m=c.vis_span_m,
                hairpin_clearance=d_other,
                is_hairpin=bool(track.is_hairpin[c.wp_idx]),
                is_village=bool(village_mask[c.wp_idx]),
                foliage_hits=c.foliage_hits,
                movement_rate=mov_rate,
                flightpath_anchors=anchors,
                control_points=ctrl_pts,
            )
        )

    # Append brand-new cameras added interactively in UI
    if overrides and isinstance(overrides.get("added_cameras"), list):
        for entry in overrides["added_cameras"]:
            if isinstance(entry, dict) and not entry.get("delete"):
                placed.append(_placed_from_override_entry(entry, track, geom, target_group))
        placed.sort(key=lambda cam: cam.act_wp)

    return placed


def format_cam_block(cam: PlacedCam) -> str:
    """Format a PlacedCam into an rFactor 2 .CAM text block with negated world coordinates & optional MovementPath."""
    p_cam = -cam.pos
    p_act = -cam.act_pos
    pitch, yaw, roll = compute_rf2_orientation(cam.pos, cam.aim)
    lines = [
        f"{cam.cam_type}={cam.name}",
        "{",
        f"  Fov=({cam.fov_min:.6f}, {cam.fov_max:.6f})",
        "  Clear=FALSE",
        "  Color=(0, 0, 0)",
    ]
    if cam.cam_type == "TrackingCam":
        lines.extend(
            [
                "  ClipPlanes=(0.500000, 1450.000000)",
                "  LODMultiplier=(6.000000)",
            ]
        )
    else:
        lines.extend(
            [
                "  ClipPlanes=(0.500000, 1950.000000)",
                "  LODMultiplier=(3.000000)",
            ]
        )
    lines.extend(
        [
            "  Size=(1.000000, 1.000000)",
            "  Center=(0.500000, 0.500000)",
            "  MipmapLODBias=(0.000000)",
            f"  Flags1=({cam.flags1})",
            "  Flags2=(0)",
            "  ValidPaths=(0)",
            '  SoundName=""',
            "  SoundParams=(1.000,1,15)",
            "  MinShadowRange=(0.100)",
            "  MaxShadowRange=(350.000)" if cam.cam_type == "StaticCam" else "  MaxShadowRange=(600.000)",
            "  ShadowSplitRatio=(0.850)",
            f"  mPostProcessPresetIndex=({2 if cam.cam_type == 'StaticCam' else 3})",
            "  ShadowParams=(0.000050,1.000,13.790)" if cam.cam_type == "StaticCam" else "  ShadowParams=(0.000050,1.000,100.000)",
            "  ShadowParams=(0.000050,1.000,31.286)" if cam.cam_type == "StaticCam" else "  ShadowParams=(0.000050,1.000,100.000)",
            "  ShadowParams=(0.000050,1.000,78.057)" if cam.cam_type == "StaticCam" else "  ShadowParams=(0.000050,1.000,100.000)",
            "  ShadowParams=(0.000060,1.000,350.000)" if cam.cam_type == "StaticCam" else "  ShadowParams=(0.000050,1.000,100.000)",
            "  ShadowParams=(0.000050,1.000,0.000)",
            "  ShadowParams=(0.000000,0.000,0.000)",
            "  ShadowParams=(0.000000,0.000,0.000)",
            "  ShadowParams=(0.000000,0.000,0.000)",
            f"  Position=({p_cam[0]:.6f}, {p_cam[1]:.6f}, {p_cam[2]:.6f})",
            f"  Orientation=({pitch:.6f}, {yaw:.6f}, {roll:.6f})",
            f"  ActivationLocation=({p_act[0]:.6f}, {p_act[1]:.6f}, {p_act[2]:.6f})",
            f"  ActivationRadius=({cam.act_radius:.6f})",
            f"  ListenerVol=({1.4 if cam.cam_type == 'StaticCam' else 1.2:.6f})",
            "  RainVol=(1.000000)",
            f"  Groups={int(cam.groups_mask)}",
        ]
    )
    if cam.cam_type == "TrackingCam":
        has_path = len(cam.control_points) >= 2 and cam.movement_rate > 0.0
        lines.extend(
            [
                f"  TrackingRate=({cam.tracking_rate:.6f})",
                "  PositionOffset=(0.000000, 0.000000, 0.000000)",
                f"  MovementRate=({cam.movement_rate:.6f})" if has_path else "  MovementRate=(0.000000)",
                "  MinimumFOV=(5.000000)",
                "  MaximumZoomFactor=(0.100000)",
            ]
        )
        if has_path:
            lines.append("  MovementPath")
            lines.append("  {")
            for pt in cam.control_points:
                lines.append(f"    ControlPoint=({-pt[0]:.6f}, {-pt[1]:.6f}, {-pt[2]:.6f})")
            lines.append("  }")
    lines.append("}")
    return "\n".join(lines)


def write_cam_file(
    src_cam_path: Path | None,
    out_cam_path: Path,
    new_cams: list[PlacedCam],
    *,
    target_group: int = 2,
    remap_g15_to_g1: bool = True,
    backup_dir: Path | None = None,
) -> Path | None:
    """Write updated .cam preserving non-target groups, creating backups, and emitting target cams."""
    if src_cam_path is not None and src_cam_path.exists():
        header, blocks = parse_existing_cam_blocks(src_cam_path)
    else:
        header = "//[[gMa1.002f (c)2016    ]] [[            ]]\n"
        blocks = []

    backup_written: Path | None = None
    if backup_dir is not None and out_cam_path.exists():
        backup_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_written = backup_dir / f"{out_cam_path.name}.{stamp}.bak"
        shutil.copy2(out_cam_path, backup_written)

    target_bit = 1 << (target_group - 1)
    new_names = {c.name for c in new_cams}
    kept_blocks: list[str] = []
    remapped_count = 0

    for ctype, cname, full in blocks:
        if cname in new_names and ctype != "LocalCam":
            continue
        gm = re.search(r"Groups=(\d+)", full)
        gv = int(gm.group(1)) if gm else 1
        if gv == target_bit and ctype != "LocalCam":
            continue
        if remap_g15_to_g1 and target_group != 1 and gv == 15 and ctype != "LocalCam":
            new_gv = gv & ~target_bit
            full = re.sub(r"Groups=15\b", f"Groups={new_gv if target_group != 2 else 1}", full)
            remapped_count += 1
        kept_blocks.append(full.strip())

    out_cam_path.parent.mkdir(parents=True, exist_ok=True)
    new_texts = [format_cam_block(c) for c in new_cams]
    all_text = header.rstrip() + "\n" + "\n".join(kept_blocks + new_texts) + "\n"

    if all_text.count("{") != all_text.count("}"):
        raise ValueError("Brace mismatch in generated .cam output!")

    out_cam_path.write_text(all_text, encoding="latin-1")
    print(
        f"[rf2_cam_gen] Wrote {out_cam_path} | preserved={len(kept_blocks)} "
        f"(remapped_g15={remapped_count}) | group{target_group}={len(new_texts)}",
        flush=True,
    )
    return backup_written


def audit_cam_group(
    cam_path: Path,
    track: AIWTrack,
    group_bit: int,
    geom: rf2_gmt.SpatialTrackGeometry | None = None,
) -> dict:
    """Simulate 3-line traversal around all AIW waypoints for a camera group and report diagnostics."""
    _, blocks = parse_existing_cam_blocks(cam_path)
    group_mask = 1 << (group_bit - 1)
    cams: list[dict] = []

    for ctype, cname, body in blocks:
        if ctype == "LocalCam":
            continue
        gm = re.search(r"Groups=(\d+)", body)
        gv = int(gm.group(1)) if gm else 0
        if not (gv & group_mask):
            continue
        pm = re.search(r"Position=\(([^)]+)\)", body)
        f1m = re.search(r"Flags1=\((\d+)\)", body)
        fovm = re.search(r"Fov=\(([^)]+)\)", body)
        if not pm:
            continue
        pos = -np.array([float(x) for x in pm.group(1).split(",")])
        acts = [-np.array([float(x) for x in m.split(",")]) for m in re.findall(r"ActivationLocation=\(([^)]+)\)", body)]
        rads = [float(x) for x in re.findall(r"ActivationRadius=\(([^)]+)\)", body)]
        f1 = int(f1m.group(1)) if f1m else 0
        fov = [float(x) for x in fovm.group(1).split(",")] if fovm else [35.0, 35.0]
        has_path = "MovementPath" in body and "ControlPoint=" in body
        cams.append(
            {
                "type": ctype,
                "name": cname,
                "groups": gv,
                "pos": pos,
                "acts": list(zip(acts, rads)),
                "flags1": f1,
                "fov": fov,
                "has_path": has_path,
            }
        )

    n = len(track.pts)
    lines = {
        "center": track.pts,
        "left": track.pts + track.lat_left * np.maximum(0.5, track.width[:, 0] - 0.5)[:, None],
        "right": track.pts - track.lat_left * np.maximum(0.5, track.width[:, 1] - 0.5)[:, None],
    }

    disconnected_hits = 0
    disconnected_names: list[str] = []
    cam_primary_wp: list[int] = []
    for c in cams:
        hits = np.zeros(n, dtype=bool)
        for act_p, rad in c["acts"]:
            hits |= np.linalg.norm(track.pts - act_p[None, :], axis=1) <= rad
        idx_h = np.where(hits)[0]
        if len(idx_h) == 0:
            cam_primary_wp.append(-1)
            continue
        diffs = np.diff(idx_h)
        runs = int(np.sum(diffs > 1)) + 1
        if runs > 1 and idx_h[0] == 0 and idx_h[-1] == n - 1:
            runs -= 1
        if runs > 1:
            disconnected_hits += 1
            disconnected_names.append(c["name"])
        cam_primary_wp.append(int(idx_h[0]))

    order = sorted([i for i, w in enumerate(cam_primary_wp) if w >= 0], key=lambda i: cam_primary_wp[i])

    overlap_wps = 0
    line_stats: dict[str, dict] = {}
    for lname, traj in lines.items():
        active_counts = np.zeros(n, dtype=np.int32)
        hit_cam_at_wp = np.full(n, -1, dtype=np.int32)
        for rank, cidx in enumerate(order):
            c = cams[cidx]
            h = np.zeros(n, dtype=bool)
            for act_p, rad in c["acts"]:
                h |= np.linalg.norm(traj - act_p[None, :], axis=1) <= rad
            active_counts += h.astype(np.int32)
            hit_cam_at_wp[h] = rank

        ov = int(np.sum(active_counts > 1))
        if lname == "center":
            overlap_wps = ov

        seq: list[int] = []
        for wi in range(n):
            rc = int(hit_cam_at_wp[wi])
            if rc >= 0 and (not seq or seq[-1] != rc):
                seq.append(rc)

        missed = len(order) - len(set(seq))
        mono_viol = 0
        if len(order) > 0:
            for a, b in zip(seq, seq[1:]):
                if b != (a + 1) % len(order):
                    mono_viol += 1
            if len(seq) >= 2 and seq[0] not in (seq[-1], (seq[-1] + 1) % len(order)):
                mono_viol += 1
        line_stats[lname] = {
            "triggered": len(set(seq)),
            "missed": missed,
            "overlapping_wps": ov,
            "monotonic_violations": mono_viol,
        }

    dy_roads: list[float] = []
    dy_grounds: list[float] = []
    occluded_acts = 0
    for c in cams:
        wi = int(np.argmin(np.sum((track.pts - c["pos"][None, :]) ** 2, axis=1)))
        dy_roads.append(float(c["pos"][1] - track.pts[wi, 1]))
        if geom is not None:
            gy = geom.sample_ground_y(float(c["pos"][0]), float(c["pos"][2]), float(c["pos"][1] - 1.8), max_delta=8.0)
            if gy is not None:
                dy_grounds.append(float(c["pos"][1] - gy))
            if c["acts"]:
                tgt = (c["acts"][0][0] + np.array([0.0, 0.90, 0.0])).astype(np.float32)[None, :]
                if not bool(geom.batch_los_visible(c["pos"].astype(np.float32), tgt)[0]):
                    occluded_acts += 1

    flags_dist = {str(k): sum(1 for c in cams if c["flags1"] == k) for k in sorted({c["flags1"] for c in cams})}
    types_dist = {k: sum(1 for c in cams if c["type"] == k) for k in sorted({c["type"] for c in cams})}
    autozoom_cnt = sum(1 for c in cams if (c["flags1"] & 1) != 0)
    g15_cnt = sum(1 for c in cams if c["groups"] == 15)
    fp_cnt = sum(1 for c in cams if c["has_path"])

    return {
        "group_bit": group_bit,
        "total_cams": len(cams),
        "types": types_dist,
        "flightpath_count": fp_cnt,
        "flags1": flags_dist,
        "autozoom_enabled_count": autozoom_cnt,
        "groups_15_count": g15_cnt,
        "disconnected_sphere_hits": disconnected_hits,
        "disconnected_names": disconnected_names[:10],
        "overlapping_wps_center": overlap_wps,
        "occluded_at_activation": occluded_acts,
        "dy_road_median": round(float(np.median(dy_roads)), 2) if dy_roads else None,
        "dy_ground_median": round(float(np.median(dy_grounds)), 2) if dy_grounds else None,
        "lines": line_stats,
    }


def save_candidates_cache(path: Path, cands: list[CandidateCam]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for c in cands:
        d = asdict(c)
        d["pos"] = c.pos.tolist()
        rows.append(d)
    path.write_text(json.dumps(rows), encoding="utf-8")


def load_candidates_cache(path: Path) -> list[CandidateCam]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    out: list[CandidateCam] = []
    for r in rows:
        r["pos"] = np.asarray(r["pos"], dtype=np.float64)
        out.append(CandidateCam(**r))
    return out


def _group_counts_from_cam(cam_path: Path | None) -> dict[int, int]:
    counts = {1: 0, 2: 0, 3: 0, 4: 0}
    if cam_path is None or not cam_path.exists():
        return counts
    _, blocks = parse_existing_cam_blocks(cam_path)
    for ctype, _, body in blocks:
        if ctype == "LocalCam":
            continue
        gm = re.search(r"Groups=(\d+)", body)
        gv = int(gm.group(1)) if gm else 0
        for g in (1, 2, 3, 4):
            if gv & (1 << (g - 1)):
                counts[g] += 1
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate and audit rFactor 2 spectator & flightpath cameras.")
    parser.add_argument("--track", type=Path, help="Track folder (loose ModDev track/layout or .MAS Installed track)")
    parser.add_argument("--layout", type=str, help="Layout name filter when a track has multiple layouts")
    parser.add_argument("--track-dir", type=Path, help="Legacy alias for loose layout dir containing .AIW/.SCN/.CAM")
    parser.add_argument("--gmt-dir", type=Path, help="Optional extra GMT directory")
    parser.add_argument("--modmgr", type=Path, help="Optional path to rFactor 2 Bin64/ModMgr.exe for .MAS extraction")
    parser.add_argument("--cache", type=Path, help="Geometry cache .npz path (default: cache/<slug>/geom_cache.npz)")
    parser.add_argument("--cand-cache", type=Path, help="Candidate cache .json path (default: cache/<slug>/cands_cache.json)")
    parser.add_argument("--rebuild-geom", action="store_true")
    parser.add_argument("--rebuild-cands", action="store_true")
    parser.add_argument("--out-cam", type=Path, help="Destination .cam file path")
    parser.add_argument("--html-report", type=Path, help="Output self-contained HTML review map")
    parser.add_argument("--overrides", type=Path, help="Optional JSON overrides file")
    parser.add_argument("--audit-cam", type=Path, help="Audit an existing .cam file and print JSON stats")
    parser.add_argument("--group", type=int, default=2, choices=(1, 2, 3, 4), help="Target camera group (1..4)")
    parser.add_argument("--target-count", type=int, help="Target camera count (overrides --spacing)")
    parser.add_argument("--spacing", type=float, help=f"Target average meters per camera (default {DEFAULT_SPACING_M} m)")
    parser.add_argument("--eye-height", type=float, default=1.80)
    parser.add_argument("--static-ratio", type=float, default=0.13)
    parser.add_argument("--flightpath-ratio", type=float, default=0.10)
    parser.add_argument("--flightpath-style", choices=("dolly", "crane", "mixed", "off"), default="dolly")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()

    if args.audit_cam:
        track_src = args.track or args.track_dir or args.audit_cam.parent
        aiw_path = next(track_src.glob("*.AIW"), None) or next(track_src.glob("*.aiw"), None)
        if aiw_path is None:
            layout = rf2_tracks.select_single_layout(track_src, layout_filter=args.layout, modmgr_exe=args.modmgr)
            aiw_path = layout.aiw_path
            cache_p = args.cache or (layout.cache_dir / "geom_cache.npz")
        else:
            cache_p = args.cache or Path("cache/geom_cache.npz")
        track = parse_aiw_main_branch(aiw_path)
        geom = rf2_gmt.SpatialTrackGeometry.load_cache(cache_p) if cache_p.exists() else None
        res = audit_cam_group(args.audit_cam, track, args.group, geom=geom)
        print(json.dumps(res, indent=2))
        return 0

    track_input = args.track or args.track_dir
    if not track_input:
        parser.error("Provide --track <path> (or legacy --track-dir) unless using --audit-cam")

    layout = rf2_tracks.select_single_layout(
        track_input,
        layout_filter=args.layout,
        cache_root=Path("cache"),
        modmgr_exe=args.modmgr,
        explicit_gmt_dir=args.gmt_dir,
    )
    gmt_dirs = rf2_tracks.ensure_mas_gmts_extracted(layout, modmgr_exe=args.modmgr, rebuild=args.rebuild_geom)

    geom_cache = args.cache or (layout.cache_dir / "geom_cache.npz")
    cand_cache = args.cand_cache or (layout.cache_dir / "cands_cache.json")
    out_cam = args.out_cam or layout.default_out_cam

    track = parse_aiw_main_branch(layout.aiw_path)
    geom = rf2_gmt.build_or_load_track_geometry(layout.scn_path, gmt_dirs, geom_cache, rebuild=args.rebuild_geom)

    orig_blocks: list[tuple[str, str, str]] = []
    if layout.cam_path and layout.cam_path.exists():
        _, orig_blocks = parse_existing_cam_blocks(layout.cam_path)
    ref_world = extract_group_positions_world(orig_blocks, group_bit=1 if args.group != 1 else 2)
    g1_world = extract_group_positions_world(orig_blocks, group_bit=1)
    village_mask = detect_village_mask(track, geom)

    if cand_cache.exists() and not args.rebuild_cands and not args.rebuild_geom:
        cands = load_candidates_cache(cand_cache)
        print(f"[rf2_cam_gen] Loaded {len(cands)} cached candidates from {cand_cache} in {time.perf_counter()-t0:.2f}s")
    else:
        cands = generate_candidates(track, geom, ref_world, village_mask, eye_height=args.eye_height)
        print(f"[rf2_cam_gen] Evaluated valid candidates: {len(cands)} in {time.perf_counter()-t0:.2f}s")
        save_candidates_cache(cand_cache, cands)

    tgt_count = compute_target_count(track.total_len, args.target_count, args.spacing)
    chain = solve_lap_coverage(track, cands, target_count=tgt_count)
    ov_data = json.loads(args.overrides.read_text(encoding="utf-8")) if (args.overrides and args.overrides.exists()) else None
    placed = build_placed_cameras(
        track,
        geom,
        chain,
        village_mask,
        target_group=args.group,
        eye_height=args.eye_height,
        static_ratio=args.static_ratio,
        flightpath_ratio=args.flightpath_ratio,
        flightpath_style=args.flightpath_style,
        overrides=ov_data,
    )
    fp_cnt = sum(1 for c in placed if len(c.control_points) >= 2)
    st_cnt = sum(1 for c in placed if c.cam_type == "StaticCam")
    print(
        f"[rf2_cam_gen] {layout.display_name} ({layout.source_kind}) Group {args.group}: "
        f"placed={len(placed)} (StaticCam={st_cnt}, Flightpath={fp_cnt})"
    )

    if not args.dry_run:
        backup_dir = (layout.root_dir / "_backups") if layout.source_kind == "loose" else (layout.cache_dir / "export" / "_backups")
        write_cam_file(layout.cam_path, out_cam, placed, target_group=args.group, remap_g15_to_g1=True, backup_dir=backup_dir)
        audit_res = audit_cam_group(out_cam, track, args.group, geom=geom)
        print(f"[rf2_cam_gen] Group {args.group} Audit:", json.dumps(audit_res))

    if args.html_report:
        from rf2camtool.cam_viewer import write_html_review

        g_counts = _group_counts_from_cam(layout.cam_path)
        g_counts[args.group] = len(placed)
        write_html_review(
            args.html_report,
            track=track,
            placed=[asdict(c) for c in placed],
            g1_positions=g1_world,
            crowd_pts=geom.crowd_pts,
            track_name=layout.display_name,
            track_slug=layout.slug,
            source_kind=layout.source_kind,
            active_group=args.group,
            group_counts=g_counts,
            out_cam_path=str(out_cam),
            gen_params={
                "target_count": tgt_count,
                "spacing": round(track.total_len / max(1, len(placed)), 1),
                "eye_height": args.eye_height,
                "static_ratio": args.static_ratio,
                "flightpath_ratio": args.flightpath_ratio,
                "flightpath_style": args.flightpath_style,
            },
        )
        print(f"[rf2_cam_gen] Wrote interactive review HTML: {args.html_report}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
