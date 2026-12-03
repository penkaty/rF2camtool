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
from typing import Callable

import numpy as np

from rf2camtool import gmt as rf2_gmt
from rf2camtool import tracks as rf2_tracks

DEFAULT_SPACING_M = 240.0
RF2_MAX_TRACKING_CAMS = 512
RF2_MAX_STATIC_CAMS = 512
SWAP_NEAR_MARGIN_M = 2.0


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
    timing_sectors: dict | None = None
    fast_pts: np.ndarray | None = None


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
    prefer_static: bool = False
    static_dir: int = 0
    open_score: float = 0.0


@dataclass
class ActivationPoint:
    pos: np.ndarray
    radius: float
    wp_idx: int
    radius_is_manual: bool = True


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
    min_fov: float = 5.0
    max_zoom_factor: float = 0.10
    activation_points: list[ActivationPoint] = field(default_factory=list)
    clip_near: float = 0.0
    clip_far: float = 0.0


def default_clip_near(cam_type: str, flags1: int, tier: str, dy_road: float) -> float:
    if cam_type == "TrackingCam" and (flags1 & 1 or tier == "helicam" or dy_road > 12.0):
        return 1.0
    return 0.5


def default_clip_far(cam_type: str, flags1: int, tier: str, dy_road: float) -> float:
    if cam_type == "TrackingCam":
        return 3500.0 if (flags1 & 1 or tier == "helicam" or dy_road > 12.0) else 1450.0
    return 1950.0


def validate_clip_far(value: float) -> float:
    far = float(value)
    if not math.isfinite(far) or not 100.0 <= far <= 1_000_000.0:
        raise ValueError("Distance culling must be between 100 and 1,000,000 meters.")
    return far


def validate_clip_near(value: float) -> float:
    near = float(value)
    if not math.isfinite(near) or near <= 0.0:
        raise ValueError("Camera near clipping distance must be a positive finite number.")
    return near


def activation_points_for_cam(cam: PlacedCam) -> list[ActivationPoint]:
    if cam.activation_points:
        return cam.activation_points
    return [ActivationPoint(cam.act_pos, cam.act_radius, cam.act_wp, radius_is_manual=False)]


def parse_activation_points(raw_points: list[dict], track: AIWTrack) -> list[ActivationPoint]:
    points: list[ActivationPoint] = []
    for raw in raw_points:
        raw_pos = raw.get("pos", raw.get("act"))
        raw_wp = raw.get("wp_idx", raw.get("act_wp"))
        if raw_pos is None and raw_wp is None:
            raise ValueError("Activation point needs a position or waypoint index.")
        if raw_pos is None:
            wp_idx = int(raw_wp) % len(track.pts)
            pos = track.pts[wp_idx].copy()
        else:
            pos = np.asarray(raw_pos, dtype=np.float64)
            if pos.shape != (3,) or not np.all(np.isfinite(pos)):
                raise ValueError("Activation point position must contain three finite coordinates.")
            wp_idx = (
                int(raw_wp) % len(track.pts)
                if raw_wp is not None
                else int(np.argmin(np.sum((track.pts - pos[None, :]) ** 2, axis=1)))
            )
        raw_radius = raw.get("radius", raw.get("rad", 14.0))
        radius = float(raw_radius)
        if not math.isfinite(radius) or radius <= 0.0:
            raise ValueError("Activation radius must be a positive finite number.")
        points.append(ActivationPoint(pos=pos, radius=radius, wp_idx=wp_idx))
    if not points:
        raise ValueError("At least one activation point is required.")
    return points


def _wp_nearest_s(track: AIWTrack, target_s: float) -> int:
    delta = np.abs(track.s - (target_s % track.total_len))
    return int(np.argmin(np.minimum(delta, track.total_len - delta)))


def _wp_midpoint(track: AIWTrack, start_wp: int, end_wp: int) -> int:
    start_s = float(track.s[int(start_wp) % len(track.pts)])
    end_s = float(track.s[int(end_wp) % len(track.pts)])
    span = (end_s - start_s) % track.total_len
    return _wp_nearest_s(track, start_s + span * 0.5)


def activation_segments_for_anchors(
    track: AIWTrack,
    anchors: list[tuple[int, int, int]],
) -> dict[tuple[int, int], tuple[int, int, float]]:
    ordered = sorted(
        (float(track.s[int(wp_idx) % len(track.pts)]), cam_idx, point_idx)
        for cam_idx, point_idx, wp_idx in anchors
    )
    if not ordered:
        return {}
    n = len(track.pts)
    if len(ordered) == 1:
        _s, cam_idx, point_idx = ordered[0]
        return {(cam_idx, point_idx): (0, n - 1, track.total_len)}
    else:
        segments: dict[tuple[int, int], tuple[int, int, float]] = {}
        for idx, (point_s, cam_idx, point_idx) in enumerate(ordered):
            prev_s = ordered[idx - 1][0]
            next_s = ordered[(idx + 1) % len(ordered)][0]
            prev_gap = (point_s - prev_s) % track.total_len
            next_gap = (next_s - point_s) % track.total_len
            start_s = (point_s - prev_gap * 0.5) % track.total_len
            end_s = (point_s + next_gap * 0.5) % track.total_len
            segments[(cam_idx, point_idx)] = (
                _wp_nearest_s(track, start_s),
                _wp_nearest_s(track, end_s),
                (prev_gap + next_gap) * 0.5,
            )
        return segments


def update_activation_segments(track: AIWTrack, cams: list[PlacedCam]) -> None:
    anchors = [
        (cam_idx, point_idx, int(point.wp_idx))
        for cam_idx, cam in enumerate(cams)
        for point_idx, point in enumerate(activation_points_for_cam(cam))
    ]
    segments = activation_segments_for_anchors(track, anchors)
    if not segments:
        return
    n = len(track.pts)
    for cam_idx, cam in enumerate(cams):
        points = activation_points_for_cam(cam)
        first = points[0]
        cam.act_pos = first.pos.copy()
        cam.act_radius = float(first.radius)
        cam.act_wp = int(first.wp_idx) % n
        start_wp, end_wp, span_m = segments[(cam_idx, 0)]
        cam.seg_start_wp = start_wp
        cam.seg_end_wp = end_wp
        cam.vis_span_m = round(span_m, 1)


PRESET_DEFAULTS: dict[str, dict] = {
    "spectator": {
        "label": "Spectator Eye-Level",
        "eye_height": 1.80,
        "spacing": 240.0,
        "static_ratio": 0.13,
        "auto_zoom_ratio": 0.0,
        "flightpath_ratio": 0.10,
        "flightpath_style": "dolly",
        "helicam_ratio": 0.0,
        "heli_altitude": 35.0,
        "heli_offset": 24.0,
        "heli_auto_zoom": True,
        "straight_boost": 1.0,
        "path_move_mode": "chase",
    },
    "tv": {
        "label": "TV Broadcast Cameras",
        "eye_height": 6.50,
        "spacing": 280.0,
        "static_ratio": 0.18,
        "auto_zoom_ratio": 0.50,
        "flightpath_ratio": 0.10,
        "flightpath_style": "crane",
        "helicam_ratio": 0.0,
        "heli_altitude": 35.0,
        "heli_offset": 24.0,
        "heli_auto_zoom": True,
        "straight_boost": 1.55,
        "path_move_mode": "chase",
    },
    "helicam": {
        "label": "Helicam Aerial Sweeps",
        "eye_height": 35.0,
        "spacing": 650.0,
        "static_ratio": 0.0,
        "auto_zoom_ratio": 1.0,
        "flightpath_ratio": 1.0,
        "flightpath_style": "helicam",
        "helicam_ratio": 1.0,
        "heli_altitude": 35.0,
        "heli_offset": 24.0,
        "heli_auto_zoom": True,
        "straight_boost": 1.0,
        "path_move_mode": "chase",
    },
    "tv_helicam": {
        "label": "TV Broadcast + Helicam",
        "eye_height": 6.50,
        "spacing": 280.0,
        "static_ratio": 0.16,
        "auto_zoom_ratio": 0.50,
        "flightpath_ratio": 0.08,
        "flightpath_style": "crane",
        "helicam_ratio": 0.30,
        "heli_altitude": 35.0,
        "heli_offset": 24.0,
        "heli_auto_zoom": True,
        "straight_boost": 1.55,
        "path_move_mode": "chase",
    },
}


def get_preset_defaults(preset: str, total_len: float) -> dict:
    """Return scaled default generation parameters for one of the 4 supported camera presets."""
    key = preset if preset in PRESET_DEFAULTS else "spectator"
    base = dict(PRESET_DEFAULTS[key])
    tlen = max(200.0, float(total_len))
    if key in ("tv", "tv_helicam"):
        spacing = min(340.0, max(160.0, tlen / max(6, int(round(tlen / 280.0)))))
        if tlen < 1600.0:
            spacing = max(90.0, tlen / 8.0)
        target_count = max(6, int(round(tlen / spacing)))
    elif key == "helicam":
        spacing = min(750.0, max(260.0, tlen / max(3, int(round(tlen / 650.0)))))
        if tlen < 1600.0:
            spacing = max(220.0, tlen / 3.0)
        target_count = max(2, int(round(tlen / spacing)))
    else:
        spacing = min(260.0, max(120.0, tlen / max(6, int(round(tlen / DEFAULT_SPACING_M)))))
        if tlen < 1600.0:
            spacing = max(85.0, tlen / 8.0)
        target_count = max(4, int(round(tlen / spacing)))
    base["preset"] = key
    base["spacing"] = round(spacing, 1)
    base["target_count"] = target_count
    return base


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


def _build_timing_sectors_dict(
    s_arr: np.ndarray,
    total_len: float,
    boundaries_wp: tuple[int, int, int],
    *,
    source: str,
) -> dict:
    """Build normalized timing sectors payload dict anchored at Start/Finish (`sf_wp`)."""
    n = len(s_arr)
    tlen = max(1e-3, float(total_len))
    sf_wp, s2_wp, s3_wp = (int(boundaries_wp[0]) % n, int(boundaries_wp[1]) % n, int(boundaries_wp[2]) % n)
    sf_s = float(s_arr[sf_wp])
    d2 = float((float(s_arr[s2_wp]) - sf_s) % tlen)
    d3 = float((float(s_arr[s3_wp]) - sf_s) % tlen)
    if d2 <= 0.0:
        d2 = tlen / 3.0
    if d3 <= d2:
        d3 = (2.0 * tlen) / 3.0
    edges = [
        (1, "S1", sf_wp, s2_wp, 0.0, d2),
        (2, "S2", s2_wp, s3_wp, d2, d3),
        (3, "S3", s3_wp, sf_wp, d3, tlen),
    ]
    sectors = []
    for sid, label, w0, w1, m0, m1 in edges:
        seg_len = max(0.0, m1 - m0)
        sectors.append(
            {
                "id": sid,
                "label": label,
                "start_wp": int(w0),
                "end_wp": int(w1),
                "start_lap_m": round(m0, 3),
                "end_lap_m": round(m1, 3),
                "len_m": round(seg_len, 3),
                "frac": round(seg_len / tlen, 6),
            }
        )
    return {
        "source": source,
        "sf_wp": sf_wp,
        "boundaries_wp": [sf_wp, s2_wp, s3_wp],
        "sectors": sectors,
    }


def _nearest_wp_index_for_s(s_arr: np.ndarray, total_len: float, target_s: float) -> int:
    """Find main-branch waypoint index nearest cyclically along arc-length array `s_arr`."""
    tlen = max(1e-3, float(total_len))
    target = float(target_s) % tlen
    idx = int(np.searchsorted(s_arr, target)) % len(s_arr)
    cand = [(idx - 1) % len(s_arr), idx]
    return min(cand, key=lambda i: float(cyclic_ds(float(s_arr[i]), target, tlen)))


def _extract_aiw_timing_sectors(
    s_arr: np.ndarray,
    total_len: float,
    wp_scores: list[tuple[int, float] | None],
    sector_1_len: float | None,
    sector_2_len: float | None,
) -> dict:
    """Resolve S1/S2/S3 AIW timing sector boundaries with validation and equal-thirds fallback."""
    n = len(s_arr)
    tlen = max(1.0, float(total_len))
    min_sec_m = min(10.0, tlen * 0.05)

    # 1. Exact per-waypoint wp_score transitions on main branch: (!=0 -> 0), (0 -> 1), (1 -> 2)
    if len(wp_scores) == n and all(sc is not None for sc in wp_scores):
        sf_wp = None
        s2_wp = None
        s3_wp = None
        for i in range(n):
            prev_sid = wp_scores[(i - 1) % n][0]
            cur_sid = wp_scores[i][0]
            if cur_sid == 0 and prev_sid != 0 and sf_wp is None:
                sf_wp = i
            elif cur_sid == 1 and prev_sid == 0 and s2_wp is None:
                s2_wp = i
            elif cur_sid == 2 and prev_sid == 1 and s3_wp is None:
                s3_wp = i
        if sf_wp is not None and s2_wp is not None and s3_wp is not None:
            sf_s = float(s_arr[sf_wp])
            d2 = float((float(s_arr[s2_wp]) - sf_s) % tlen)
            d3 = float((float(s_arr[s3_wp]) - sf_s) % tlen)
            if d2 >= min_sec_m and (d3 - d2) >= min_sec_m and (tlen - d3) >= min_sec_m:
                return _build_timing_sectors_dict(
                    s_arr, total_len, (sf_wp, s2_wp, s3_wp), source="aiw_wp_score"
                )

    # 2. Header sector_1_length / sector_2_length anchored at S/F
    sf_wp = 0
    if len(wp_scores) == n:
        s0_wps = [i for i, sc in enumerate(wp_scores) if sc is not None and sc[0] == 0]
        if s0_wps:
            sf_wp = min(s0_wps, key=lambda i: float(wp_scores[i][1]))
    if (
        sector_1_len is not None
        and sector_2_len is not None
        and sector_1_len >= min_sec_m
        and (sector_2_len - sector_1_len) >= min_sec_m
        and (tlen - sector_2_len) >= min_sec_m
    ):
        sf_s = float(s_arr[sf_wp])
        s2_wp = _nearest_wp_index_for_s(s_arr, total_len, sf_s + float(sector_1_len))
        s3_wp = _nearest_wp_index_for_s(s_arr, total_len, sf_s + float(sector_2_len))
        if len({sf_wp, s2_wp, s3_wp}) == 3:
            d2 = float((float(s_arr[s2_wp]) - sf_s) % tlen)
            d3 = float((float(s_arr[s3_wp]) - sf_s) % tlen)
            if d2 >= min_sec_m and (d3 - d2) >= min_sec_m and (tlen - d3) >= min_sec_m:
                return _build_timing_sectors_dict(
                    s_arr, total_len, (sf_wp, s2_wp, s3_wp), source="aiw_header"
                )

    # 3. Equal-thirds fallback
    s2_wp = _nearest_wp_index_for_s(s_arr, total_len, float(s_arr[sf_wp]) + tlen / 3.0)
    s3_wp = _nearest_wp_index_for_s(s_arr, total_len, float(s_arr[sf_wp]) + (2.0 * tlen) / 3.0)
    return _build_timing_sectors_dict(
        s_arr, total_len, (sf_wp, s2_wp, s3_wp), source="fallback"
    )


def get_track_timing_sectors(track: AIWTrack) -> dict:
    """Return validated S1/S2/S3 timing sector metadata for a loaded track."""
    if isinstance(getattr(track, "timing_sectors", None), dict) and track.timing_sectors.get("sectors"):
        return json.loads(json.dumps(track.timing_sectors))
    tlen = float(getattr(track, "total_len", 0.0) or 0.0)
    s_arr = getattr(track, "s", None)
    if s_arr is None or len(s_arr) == 0 or tlen <= 0.0:
        return {
            "source": "fallback",
            "sf_wp": 0,
            "boundaries_wp": [0, 0, 0],
            "sectors": [],
        }
    s2_wp = _nearest_wp_index_for_s(s_arr, tlen, tlen / 3.0)
    s3_wp = _nearest_wp_index_for_s(s_arr, tlen, (2.0 * tlen) / 3.0)
    return _build_timing_sectors_dict(s_arr, tlen, (0, s2_wp, s3_wp), source="fallback")


def validate_timing_sector_boundaries(
    track: AIWTrack,
    boundaries_wp: tuple[int, int, int] | list[int],
    *,
    source: str = "custom",
) -> dict:
    """Validate `(sf_wp, s2_wp, s3_wp)` cyclic order and minimum spacing, returning normalized sectors dict."""
    s_arr = getattr(track, "s", None)
    tlen = float(getattr(track, "total_len", 0.0) or 0.0)
    if s_arr is None or len(s_arr) < 3 or tlen <= 0.0:
        raise ValueError("Track has insufficient waypoints for timing sectors.")
    if len(boundaries_wp) != 3:
        raise ValueError("Timing sector boundaries must have 3 waypoint indices (S/F, S2, S3).")
    n = len(s_arr)
    sf_wp, s2_wp, s3_wp = (int(boundaries_wp[0]) % n, int(boundaries_wp[1]) % n, int(boundaries_wp[2]) % n)
    if len({sf_wp, s2_wp, s3_wp}) != 3:
        raise ValueError("Timing sector boundaries (S/F, S2, S3) must be distinct waypoints.")
    min_sec_m = min(10.0, tlen * 0.05)
    sf_s = float(s_arr[sf_wp])
    d2 = float((float(s_arr[s2_wp]) - sf_s) % tlen)
    d3 = float((float(s_arr[s3_wp]) - sf_s) % tlen)
    if d2 < min_sec_m or (d3 - d2) < min_sec_m or (tlen - d3) < min_sec_m:
        raise ValueError(
            f"Timing sectors must preserve cyclic order S/F < S2 < S3 with at least {min_sec_m:.1f}m per sector."
        )
    return _build_timing_sectors_dict(s_arr, tlen, (sf_wp, s2_wp, s3_wp), source=source)


def _rewrite_aiw_scalar_line(line: str, key: str, new_val_str: str) -> str:
    """Replace the value on a `key=val` or `key=(val)` AIW line while preserving indent, comment, and newline."""
    eol = "\r\n" if line.endswith("\r\n") else ("\n" if line.endswith("\n") else "")
    body = line[: len(line) - len(eol)] if eol else line
    code_part, comment_sep, comment_tail = body.partition("//")
    m = re.match(rf"^(\s*{re.escape(key)}\s*=\s*)(\(?[^)\s]+?\)?)(\s*)$", code_part)
    if not m:
        return line
    prefix, old_val, ws_after = m.groups()
    if old_val.startswith("(") and old_val.endswith(")") and not new_val_str.startswith("("):
        formatted = f"({new_val_str})"
    else:
        formatted = new_val_str
    rebuilt = f"{prefix}{formatted}{ws_after}"
    if comment_sep:
        rebuilt += f"{comment_sep}{comment_tail}"
    return rebuilt + eol


def write_aiw_timing_sectors(
    aiw_path: Path,
    track: AIWTrack,
    boundaries_wp: tuple[int, int, int] | list[int],
    *,
    make_backup: bool = True,
) -> dict:
    """Patch `sector_1_length`, `sector_2_length`, and main-branch `wp_score` in an rF2 `.AIW` file."""
    sec_dict = validate_timing_sector_boundaries(track, boundaries_wp, source="aiw_wp_score")
    sf_wp, s2_wp, s3_wp = sec_dict["boundaries_wp"]
    d2 = float(sec_dict["sectors"][0]["end_lap_m"])
    d3 = float(sec_dict["sectors"][1]["end_lap_m"])
    tlen = float(track.total_len)
    s_arr = track.s
    sf_s = float(s_arr[sf_wp])

    raw_bytes = aiw_path.read_bytes()
    lines = raw_bytes.decode("latin-1").splitlines(keepends=True)

    out_lines: list[str] = []
    block_lines: list[str] = []
    in_wp_block = False
    main_idx = 0

    def flush_wp_block() -> None:
        nonlocal main_idx, block_lines
        if not block_lines:
            return
        branch = 0
        for bl in block_lines:
            code = bl.split("//", 1)[0].strip()
            if code.startswith("wp_branchID="):
                try:
                    branch = int(code.split("=", 1)[1].strip("()").split(",")[0])
                except ValueError:
                    branch = 0
                break
        if branch == 0:
            if main_idx < len(s_arr):
                lap_dist = 0.0 if main_idx == sf_wp else float((float(s_arr[main_idx]) - sf_s) % tlen)
                sector_id = 0 if lap_dist < (d2 - 1e-6) else (1 if lap_dist < (d3 - 1e-6) else 2)
                for idx_l, bl in enumerate(block_lines):
                    if bl.split("//", 1)[0].strip().startswith("wp_score="):
                        block_lines[idx_l] = _rewrite_aiw_scalar_line(
                            bl, "wp_score", f"({sector_id},{lap_dist:.4f})"
                        )
            main_idx += 1
        out_lines.extend(block_lines)
        block_lines = []

    for line in lines:
        code = line.split("//", 1)[0].strip()
        if code.startswith("wp_pos="):
            if in_wp_block:
                flush_wp_block()
            in_wp_block = True
            block_lines.append(line)
            continue
        if in_wp_block:
            if code.startswith("["):
                flush_wp_block()
                in_wp_block = False
            else:
                block_lines.append(line)
                continue
        if code.startswith("sector_1_length="):
            out_lines.append(_rewrite_aiw_scalar_line(line, "sector_1_length", f"{d2:.4f}"))
        elif code.startswith("sector_2_length="):
            out_lines.append(_rewrite_aiw_scalar_line(line, "sector_2_length", f"{d3:.4f}"))
        else:
            out_lines.append(line)

    if in_wp_block:
        flush_wp_block()

    if main_idx != len(s_arr):
        raise ValueError(
            f"AIW main-branch waypoint count mismatch ({main_idx} in file vs {len(s_arr)} loaded); aborted write."
        )

    bak_path = aiw_path.with_suffix(aiw_path.suffix + ".bak")
    if make_backup and not bak_path.exists():
        bak_path.write_bytes(raw_bytes)

    aiw_path.write_bytes("".join(out_lines).encode("latin-1", errors="replace"))
    return {
        "ok": True,
        "aiw_path": str(aiw_path),
        "backup_path": str(bak_path) if bak_path.exists() else "",
        "sectors": sec_dict,
    }


def parse_aiw_main_branch(aiw_path: Path) -> AIWTrack:
    """Parse main-branch (wp_branchID=0) geometry from an rF2 .AIW file."""
    wps: list[list[float]] = []
    perps: list[list[float]] = []
    normals: list[list[float]] = []
    widths: list[list[float]] = []
    dwidths: list[list[float]] = []
    wp_scores: list[tuple[int, float] | None] = []
    fast_lats: list[float] = []
    sector_1_len: float | None = None
    sector_2_len: float | None = None
    cur: dict = {}

    def flush() -> None:
        if "pos" in cur and cur.get("branch", 0) == 0:
            wps.append(cur["pos"])
            perps.append(cur.get("perp", [1.0, 0.0, 0.0]))
            normals.append(cur.get("normal", [0.0, 1.0, 0.0]))
            widths.append(cur.get("width", [3.5, 3.5, 4.0, 4.0]))
            dwidths.append(cur.get("dwidth", [4.0, 4.0, 0.0, 0.0]))
            wp_scores.append(cur.get("wp_score"))
            fast_lats.append(float(cur.get("fast_lat", 0.0)))

    with aiw_path.open("r", encoding="latin-1", errors="replace") as fh:
        for raw in fh:
            s = raw.split("//")[0].strip()
            if not s:
                continue
            if s.startswith("sector_1_length="):
                try:
                    sector_1_len = float(s.split("=", 1)[1].strip("()").split(",")[0])
                except ValueError:
                    pass
            elif s.startswith("sector_2_length="):
                try:
                    sector_2_len = float(s.split("=", 1)[1].strip("()").split(",")[0])
                except ValueError:
                    pass
            elif s.startswith("wp_pos="):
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
            elif s.startswith("wp_score="):
                try:
                    parts = s.split("=", 1)[1].strip("()").split(",")
                    if len(parts) >= 2:
                        cur["wp_score"] = (int(float(parts[0])), float(parts[1]))
                except ValueError:
                    pass
            elif s.startswith("wp_pathinfo2="):
                try:
                    parts = s.split("=", 1)[1].strip("()").split(",")
                    if len(parts) >= 2 and int(float(parts[0])) == 0:
                        cur["fast_lat"] = float(parts[1])
                except ValueError:
                    pass
            elif s.startswith("wp_path=") and "fast_lat" not in cur:
                try:
                    parts = s.split("=", 1)[1].strip("()").split(",")
                    if len(parts) >= 1 and parts[0].strip():
                        cur["fast_lat"] = float(parts[0])
                except ValueError:
                    pass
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

    timing_sectors = _extract_aiw_timing_sectors(
        s_arr, total_len, wp_scores, sector_1_len, sector_2_len
    )

    fast_lat_arr = np.asarray(fast_lats, dtype=np.float64)
    fast_lat_arr = np.where(np.isfinite(fast_lat_arr), fast_lat_arr, 0.0)
    max_left = np.maximum(np.maximum(width[:, 0], width[:, 2]), 1.0) + 1.5
    max_right = np.maximum(np.maximum(width[:, 1], width[:, 3]), 1.0) + 1.5
    fast_lat_arr = np.clip(fast_lat_arr, -max_left, max_right)
    fast_pts = pts + fast_lat_arr[:, None] * perp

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
        timing_sectors=timing_sectors,
        fast_pts=fast_pts,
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


def compute_track_edge_offsets(track: AIWTrack) -> np.ndarray:
    """Return (N, 4) horizontal XZ offsets [dlx, dlz, drx, drz] for left and right audit lines."""
    w_l = np.maximum(0.5, track.width[:, 0] - 0.5)
    w_r = np.maximum(0.5, track.width[:, 1] - 0.5)
    return np.column_stack(
        [
            -track.lat_left[:, 0] * w_l,
            -track.lat_left[:, 2] * w_l,
            track.lat_left[:, 0] * w_r,
            track.lat_left[:, 2] * w_r,
        ]
    )


def analyze_activation_swap_risks(
    track: AIWTrack,
    anchors: list[dict],
    near_margin_m: float = SWAP_NEAR_MARGIN_M,
) -> dict:
    """Emulate rF2 signed-distance camera switching (dist_3D - ActivationRadius) across 3 lines.

    Flags activation points involved in multi-camera swaps, out-of-order reversals,
    near-ties within ``near_margin_m``, or complete shadowing by another camera.
    """
    n = len(track.pts)
    if n == 0 or len(anchors) < 2:
        return {
            "swap_risk_point_count": 0,
            "swap_risk_camera_count": 0,
            "swap_risk_cameras": [],
            "swap_risk_details": [],
            "all_details": [],
        }

    sorted_anchors = sorted(
        anchors,
        key=lambda a: (
            float(track.s[int(a["wp_idx"]) % n]),
            int(a["cam_idx"]),
            int(a["point_idx"]),
        ),
    )
    if len({int(a["cam_idx"]) for a in sorted_anchors}) < 2:
        return {
            "swap_risk_point_count": 0,
            "swap_risk_camera_count": 0,
            "swap_risk_cameras": [],
            "swap_risk_details": [],
            "all_details": [],
        }

    m = len(sorted_anchors)
    act_pos = np.asarray([a["pos"] for a in sorted_anchors], dtype=np.float64)
    act_rad = np.asarray([float(a["radius"]) for a in sorted_anchors], dtype=np.float64)
    act_cam = np.asarray([int(a["cam_idx"]) for a in sorted_anchors], dtype=np.int32)
    act_wp = np.asarray([int(a["wp_idx"]) % n for a in sorted_anchors], dtype=np.int32)
    act_name = [str(a["camera"]) for a in sorted_anchors]

    offsets = compute_track_edge_offsets(track)
    left_pts = track.pts.copy()
    left_pts[:, 0] += offsets[:, 0]
    left_pts[:, 2] += offsets[:, 1]
    right_pts = track.pts.copy()
    right_pts[:, 0] += offsets[:, 2]
    right_pts[:, 2] += offsets[:, 3]
    lines = {
        "left": left_pts,
        "center": track.pts,
        "right": right_pts,
    }

    reasons_by_idx: list[set[str]] = [set() for _ in range(m)]
    peers_by_idx: list[set[str]] = [set() for _ in range(m)]
    lines_by_idx: list[set[str]] = [set() for _ in range(m)]

    def _flag(idx: int, reason: str, lname: str, peer_idx: int | None = None) -> None:
        reasons_by_idx[idx].add(reason)
        lines_by_idx[idx].add(lname)
        if peer_idx is not None and act_cam[peer_idx] != act_cam[idx]:
            peers_by_idx[idx].add(act_name[peer_idx])

    batch_size = max(1, min(n, 2_000_000 // max(1, m)))
    for lname, traj in lines.items():
        winner = np.empty(n, dtype=np.int32)
        near_mask = np.empty((n, m), dtype=bool)
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            diff = traj[start:end, None, :] - act_pos[None, :, :]
            scores_b = np.linalg.norm(diff, axis=2) - act_rad[None, :]
            win_b = np.argmin(scores_b, axis=1).astype(np.int32)
            best_b = scores_b[np.arange(end - start), win_b]
            winner[start:end] = win_b
            near_mask[start:end] = scores_b <= (best_b[:, None] + near_margin_m)

        winner_cam = act_cam[winner]

        # 1. Shadowed / skipped activation points
        win_counts = np.bincount(winner, minlength=m)
        for a_idx in range(m):
            if win_counts[a_idx] == 0:
                w_home = int(act_wp[a_idx])
                w_win = int(winner[w_home])
                if act_cam[w_win] != act_cam[a_idx]:
                    _flag(a_idx, "shadowed", lname, w_win)

        # 2. Exact multi-swap / out-of-order reversal across cyclic same-camera runs
        runs: list[dict] = []
        for wi in range(n):
            a_win = int(winner[wi])
            c_win = int(act_cam[a_win])
            if not runs or runs[-1]["cam_idx"] != c_win:
                runs.append(
                    {
                        "cam_idx": c_win,
                        "start_wp": wi,
                        "end_wp": wi,
                        "first_anchor": a_win,
                        "last_anchor": a_win,
                        "anchors": {a_win},
                    }
                )
            else:
                runs[-1]["end_wp"] = wi
                runs[-1]["last_anchor"] = a_win
                runs[-1]["anchors"].add(a_win)

        if len(runs) >= 2 and runs[0]["cam_idx"] == runs[-1]["cam_idx"]:
            runs[0] = {
                "cam_idx": runs[0]["cam_idx"],
                "start_wp": runs[-1]["start_wp"],
                "end_wp": runs[0]["end_wp"],
                "first_anchor": runs[-1]["first_anchor"],
                "last_anchor": runs[0]["last_anchor"],
                "anchors": runs[-1]["anchors"] | runs[0]["anchors"],
            }
            runs.pop()

        if len(runs) >= 3:
            if m == 2:
                _flag(0, "swap", lname, 1)
                _flag(1, "swap", lname, 0)
            elif m >= 3:
                n_runs = len(runs)
                for t in range(n_runs):
                    u = runs[t]["last_anchor"]
                    v = runs[(t + 1) % n_runs]["first_anchor"]
                    if act_cam[u] != act_cam[v] and ((v - u + m) % m) > (m * 0.5):
                        _flag(u, "swap", lname, v)
                        _flag(v, "swap", lname, u)

                runs_for_anchor: list[list[int]] = [[] for _ in range(m)]
                for t, run in enumerate(runs):
                    for a_idx in run["anchors"]:
                        runs_for_anchor[a_idx].append(t)

                for a_idx, r_idxs in enumerate(runs_for_anchor):
                    if len(r_idxs) < 2:
                        continue
                    s_home = float(track.s[act_wp[a_idx]])
                    best_t = min(
                        r_idxs,
                        key=lambda t: min(
                            float(cyclic_ds(float(track.s[runs[t]["start_wp"]]), s_home, track.total_len)),
                            float(cyclic_ds(float(track.s[runs[t]["end_wp"]]), s_home, track.total_len)),
                        ),
                    )
                    for t in r_idxs:
                        if t == best_t:
                            continue
                        prev_a = runs[(t - 1) % n_runs]["last_anchor"]
                        next_a = runs[(t + 1) % n_runs]["first_anchor"]
                        _flag(a_idx, "swap", lname, prev_a)
                        _flag(a_idx, "swap", lname, next_a)
                        _flag(prev_a, "swap", lname, a_idx)
                        _flag(next_a, "swap", lname, a_idx)

        # 3. Near-swap within near_margin_m (merging gaps won only by the same camera)
        if near_margin_m > 0.0:
            for a_idx in range(m):
                near_wps = np.where(near_mask[:, a_idx])[0]
                if len(near_wps) == 0 or len(near_wps) == n:
                    continue
                a_cam = int(act_cam[a_idx])
                intervals: list[list[int]] = [[int(near_wps[0])]]
                for w_raw in near_wps[1:]:
                    w = int(w_raw)
                    w_prev = intervals[-1][-1]
                    if w == w_prev + 1 or bool(np.all(winner_cam[w_prev + 1 : w] == a_cam)):
                        intervals[-1].append(w)
                    else:
                        intervals.append([w])

                if len(intervals) >= 2:
                    first_w = intervals[0][0]
                    last_w = intervals[-1][-1]
                    tail_ok = last_w == n - 1 or bool(np.all(winner_cam[last_w + 1 : n] == a_cam))
                    head_ok = first_w == 0 or bool(np.all(winner_cam[0:first_w] == a_cam))
                    if tail_ok and head_ok:
                        intervals[0] = intervals[-1] + intervals[0]
                        intervals.pop()

                if len(intervals) >= 2:
                    w_home = int(act_wp[a_idx])
                    s_home = float(track.s[w_home])
                    home_iv = 0
                    best_iv_dist = float("inf")
                    for iv_i, iv in enumerate(intervals):
                        iv_arr = np.asarray(iv, dtype=np.int32)
                        if w_home in iv:
                            home_iv = iv_i
                            break
                        d_iv = float(np.min(cyclic_ds(track.s[iv_arr], s_home, track.total_len)))
                        if d_iv < best_iv_dist:
                            best_iv_dist = d_iv
                            home_iv = iv_i

                    for iv_i, iv in enumerate(intervals):
                        if iv_i == home_iv:
                            continue
                        _flag(a_idx, "near-swap", lname)
                        for w in iv:
                            b_idx = int(winner[w])
                            if act_cam[b_idx] != a_cam:
                                _flag(a_idx, "near-swap", lname, b_idx)
                                _flag(b_idx, "near-swap", lname, a_idx)

    details: list[dict] = []
    flagged_cameras: list[str] = []
    seen_cams: set[str] = set()
    for a_idx, anchor in enumerate(sorted_anchors):
        if not reasons_by_idx[a_idx]:
            continue
        cname = str(anchor["camera"])
        if cname not in seen_cams:
            seen_cams.add(cname)
            flagged_cameras.append(cname)
        details.append(
            {
                "camera": cname,
                "point": int(anchor["point_idx"]) + 1,
                "reasons": sorted(reasons_by_idx[a_idx]),
                "peers": sorted(peers_by_idx[a_idx]),
                "lines": sorted(lines_by_idx[a_idx]),
            }
        )

    return {
        "swap_risk_point_count": len(details),
        "swap_risk_camera_count": len(flagged_cameras),
        "swap_risk_cameras": flagged_cameras[:20],
        "swap_risk_details": details[:20],
        "all_details": details,
    }


def resolve_activation_swap_risks(
    track: AIWTrack,
    anchors: list[dict],
    target_cameras: set[str],
    geom: rf2_gmt.SpatialTrackGeometry | None = None,
    near_margin_m: float = SWAP_NEAR_MARGIN_M,
) -> dict:
    """Chronologically tune ActivationLocation (act_wp) and ActivationRadius to resolve swap risks.

    Tries adjusting only ``target_cameras`` first; if conflicts remain, expands the local solve
    to directly conflicting peer cameras. Never moves camera positions.
    """
    n = len(track.pts)
    if n == 0 or len(anchors) < 2 or not target_cameras:
        return {
            "ok": True,
            "resolved": True,
            "expanded_to_peers": False,
            "adjusted_cameras": [],
            "remaining_conflicts": 0,
            "updates": [],
        }

    base = []
    for a in anchors:
        wp = int(a["wp_idx"]) % n
        base.append(
            {
                **a,
                "wp_idx": wp,
                "pos": np.asarray(a["pos"], dtype=np.float64).copy(),
                "radius": float(a["radius"]),
                "orig_wp": wp,
                "orig_rad": float(a["radius"]),
            }
        )

    init_res = analyze_activation_swap_risks(track, base, near_margin_m=near_margin_m)
    init_target_cnt = sum(1 for d in init_res["all_details"] if d["camera"] in target_cameras)
    if init_target_cnt == 0:
        return {
            "ok": True,
            "resolved": True,
            "expanded_to_peers": False,
            "adjusted_cameras": [],
            "remaining_conflicts": 0,
            "updates": [],
        }

    def _safe_radius_at(wp_idx: int, pos: np.ndarray, cam_idx: int, cur_anchors: list[dict]) -> float:
        r_floor = max(4.0, min(max(float(track.width[wp_idx, 0]), float(track.width[wp_idx, 1])) + 1.5, 10.0))
        d_other = compute_nonlocal_clearance(pos, wp_idx, track, local_arc_guard=35.0)
        peer_dists = [
            float(np.linalg.norm(other["pos"] - pos))
            for other in cur_anchors
            if int(other["cam_idx"]) != cam_idx
        ]
        d_peer = min(peer_dists) if peer_dists else 999.0
        tight_cap = min(14.0, d_other - 4.0, 0.5 * d_peer - 3.0)
        if tight_cap < 4.0:
            return 4.0
        return float(min(14.0, max(r_floor, tight_cap) if tight_cap >= r_floor else tight_cap))

    def _eval_state(cur_anchors: list[dict], focus_cams: set[str]) -> tuple[int, int, dict]:
        res = analyze_activation_swap_risks(track, cur_anchors, near_margin_m=near_margin_m)
        focus_cnt = sum(1 for d in res["all_details"] if d["camera"] in focus_cams)
        return focus_cnt, int(res["swap_risk_point_count"]), res

    def _run_local_solve(movable_cams: set[str]) -> tuple[int, int, list[dict], dict]:
        cur = [{**a, "pos": a["pos"].copy()} for a in base]
        focus_cams = target_cameras | movable_cams
        best_focus, best_total, best_res = _eval_state(cur, focus_cams)

        # Pass 1: safe radius-only tuning
        r_cand = [{**a, "pos": a["pos"].copy()} for a in cur]
        for a in r_cand:
            if a["camera"] in movable_cams:
                a["radius"] = _safe_radius_at(a["wp_idx"], a["pos"], int(a["cam_idx"]), r_cand)
        f1, t1, res1 = _eval_state(r_cand, focus_cams)
        if (f1, t1) <= (best_focus, best_total):
            cur, best_focus, best_total, best_res = r_cand, f1, t1, res1
            if best_focus == 0:
                return best_focus, best_total, cur, best_res

        # Pass 2: chronological coordinate descent on (wp_idx, radius)
        wp_step = max(1, int(round(10.0 / max(1.0, track.wp_step_m))))
        for _rnd in range(3):
            if best_focus == 0:
                break
            changed = False
            order = sorted(
                range(len(cur)),
                key=lambda idx: (
                    float(track.s[cur[idx]["wp_idx"]]),
                    int(cur[idx]["cam_idx"]),
                    int(cur[idx]["point_idx"]),
                ),
            )
            m_len = len(order)
            for pos_i, idx in enumerate(order):
                a = cur[idx]
                if a["camera"] not in movable_cams:
                    continue
                prev_a = cur[order[(pos_i - 1) % m_len]]
                next_a = cur[order[(pos_i + 1) % m_len]]
                cur_s = float(track.s[a["wp_idx"]])
                prev_s = float(track.s[prev_a["wp_idx"]])
                next_s = float(track.s[next_a["wp_idx"]])
                gap_bwd = (cur_s - prev_s) % track.total_len
                gap_fwd = (next_s - cur_s) % track.total_len
                if gap_bwd <= 1e-6:
                    gap_bwd = track.total_len * 0.5
                if gap_fwd <= 1e-6:
                    gap_fwd = track.total_len * 0.5
                guard_bwd = min(20.0, 0.25 * gap_bwd)
                guard_fwd = min(20.0, 0.25 * gap_fwd)
                max_bwd = max(0.0, min(140.0, gap_bwd - guard_bwd))
                max_fwd = max(0.0, min(140.0, gap_fwd - guard_fwd))

                max_bwd_wps = int(max_bwd / max(1.0, track.wp_step_m))
                max_fwd_wps = int(max_fwd / max(1.0, track.wp_step_m))
                cand_wps_set = {a["wp_idx"]}
                for rel in range(-max_bwd_wps, max_fwd_wps + 1, wp_step):
                    cand_wps_set.add((a["wp_idx"] + rel) % n)
                cand_wps = sorted(cand_wps_set)

                los_flags: dict[int, bool] = {}
                if geom is not None and a.get("cam_pos") is not None and cand_wps:
                    cam_p = np.asarray(a["cam_pos"], dtype=np.float32)
                    tgts = track.pts[cand_wps].astype(np.float32) + np.array([0.0, 0.90, 0.0], dtype=np.float32)
                    vis_arr = geom.batch_los_visible(cam_p, tgts)
                    for wi, ok_v in zip(cand_wps, vis_arr):
                        los_flags[wi] = bool(ok_v)

                orig_wp = a["orig_wp"]
                orig_s = float(track.s[orig_wp])
                orig_rad = a["orig_rad"]
                cam_p64 = np.asarray(a.get("cam_pos", a["pos"]), dtype=np.float64)

                saved_wp = a["wp_idx"]
                saved_pos = a["pos"].copy()
                saved_rad = a["radius"]

                cur_los_ok = los_flags.get(saved_wp, True)
                cur_shift = float(cyclic_ds(float(track.s[saved_wp]), orig_s, track.total_len))
                cur_cam_d = float(np.linalg.norm(saved_pos - cam_p64))
                best_cand_key = (
                    best_focus,
                    best_total,
                    0 if cur_los_ok else 1,
                    cur_shift + 0.25 * cur_cam_d + 0.5 * abs(saved_rad - orig_rad),
                )
                best_choice = (saved_wp, saved_rad)

                for wp_c in cand_wps:
                    pos_c = track.pts[wp_c]
                    r_safe = _safe_radius_at(wp_c, pos_c, int(a["cam_idx"]), cur)
                    rad_opts = []
                    for r_opt in (saved_rad, r_safe, 8.0, 12.0):
                        r_val = round(float(max(4.0, min(14.0, r_opt))), 2)
                        if r_val not in rad_opts:
                            rad_opts.append(r_val)
                    los_ok = los_flags.get(wp_c, True)
                    r_shift = float(cyclic_ds(float(track.s[wp_c]), orig_s, track.total_len))
                    c_dist = float(np.linalg.norm(pos_c - cam_p64))
                    for rad_c in rad_opts:
                        a["wp_idx"] = wp_c
                        a["pos"] = pos_c
                        a["radius"] = rad_c
                        f_c, t_c, _ = _eval_state(cur, focus_cams)
                        cand_key = (
                            f_c,
                            t_c,
                            0 if los_ok else 1,
                            r_shift + 0.25 * c_dist + 0.5 * abs(rad_c - orig_rad),
                        )
                        if cand_key < best_cand_key:
                            best_cand_key = cand_key
                            best_choice = (wp_c, rad_c)

                if best_choice != (saved_wp, saved_rad):
                    a["wp_idx"] = best_choice[0]
                    a["pos"] = track.pts[best_choice[0]].copy()
                    a["radius"] = best_choice[1]
                    best_focus, best_total, best_res = _eval_state(cur, focus_cams)
                    changed = True
                else:
                    a["wp_idx"] = saved_wp
                    a["pos"] = saved_pos
                    a["radius"] = saved_rad

            if not changed:
                break
        return best_focus, best_total, cur, best_res

    f_sel, t_sel, cur_sel, res_sel = _run_local_solve(set(target_cameras))
    rem_sel = sum(1 for d in res_sel["all_details"] if d["camera"] in target_cameras)
    chosen_cur = cur_sel
    chosen_res = res_sel
    expanded_to_peers = False

    if rem_sel > 0:
        direct_peers: set[str] = set()
        for det in list(init_res["all_details"]) + list(res_sel["all_details"]):
            if det["camera"] in target_cameras:
                direct_peers.update(det.get("peers") or [])
            elif any(p in target_cameras for p in (det.get("peers") or [])):
                direct_peers.add(det["camera"])
        if direct_peers - target_cameras:
            expanded_set = target_cameras | direct_peers
            f_exp, t_exp, cur_exp, res_exp = _run_local_solve(expanded_set)
            rem_exp = sum(1 for d in res_exp["all_details"] if d["camera"] in target_cameras)
            if (rem_exp, f_exp, t_exp) < (rem_sel, f_sel, t_sel):
                chosen_cur = cur_exp
                chosen_res = res_exp
                expanded_to_peers = True

    updates: list[dict] = []
    for a in chosen_cur:
        if a["wp_idx"] != a["orig_wp"] or abs(a["radius"] - a["orig_rad"]) > 1e-3:
            p = track.pts[a["wp_idx"]]
            updates.append(
                {
                    "camera": str(a["camera"]),
                    "point_idx": int(a["point_idx"]),
                    "act_wp": int(a["wp_idx"]),
                    "act": [round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)],
                    "rad": round(float(a["radius"]), 2),
                }
            )
    adjusted_cameras = sorted({u["camera"] for u in updates})
    remaining = sum(1 for d in chosen_res["all_details"] if d["camera"] in target_cameras)
    return {
        "ok": True,
        "resolved": remaining == 0,
        "expanded_to_peers": expanded_to_peers,
        "adjusted_cameras": adjusted_cameras,
        "remaining_conflicts": int(remaining),
        "updates": updates,
    }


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
        act_matches = re.findall(r"ActivationLocation=\(([^)]+)\)", body)
        if not pm or not act_matches:
            continue
        pos = -np.array([float(x) for x in pm.group(1).split(",")], dtype=np.float64)
        act_positions = [
            -np.array([float(x) for x in match.split(",")], dtype=np.float64)
            for match in act_matches
        ]
        radius_matches = re.findall(r"ActivationRadius=\(([^)]+)\)", body)
        act_radii = [float(radius) for radius in radius_matches]
        activation_points = [
            ActivationPoint(
                pos=act_p,
                radius=act_radii[idx] if idx < len(act_radii) else 14.0,
                wp_idx=int(np.argmin(np.sum((track.pts - act_p[None, :]) ** 2, axis=1))),
            )
            for idx, act_p in enumerate(act_positions)
        ]
        act_p = activation_points[0].pos
        act_rad = activation_points[0].radius
        fovm = re.search(r"Fov=\(([^)]+)\)", body)
        fov_vals = [float(x) for x in fovm.group(1).split(",")] if fovm else [35.0, 35.0]
        f1m = re.search(r"Flags1=\((\d+)\)", body)
        flags1 = int(f1m.group(1)) if f1m else 0
        trm = re.search(r"TrackingRate=\(([^)]+)\)", body)
        tr_rate = float(trm.group(1)) if trm else 18.0
        mrm = re.search(r"MovementRate=\(([^)]+)\)", body)
        mov_rate = float(mrm.group(1)) if mrm else 0.0
        mfovm = re.search(r"MinimumFOV=\(([^)]+)\)", body)
        min_fov = float(mfovm.group(1)) if mfovm else 5.0
        mzm = re.search(r"MaximumZoomFactor=\(([^)]+)\)", body)
        max_zoom = float(mzm.group(1)) if mzm else 0.10
        clipm = re.search(r"ClipPlanes=\(([^,]+),\s*([^)]+)\)", body)
        clip_near = float(clipm.group(1)) if clipm else 0.0
        clip_far = float(clipm.group(2)) if clipm else 0.0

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
                act_wp=activation_points[0].wp_idx,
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
                min_fov=min_fov,
                max_zoom_factor=max_zoom,
                activation_points=activation_points,
                clip_near=clip_near,
                clip_far=clip_far,
            )
        )

    placed.sort(key=lambda c: c.act_wp)
    update_activation_segments(track, placed)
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
    *,
    preset: str = "spectator",
    progress_cb: Callable[[str, float], None] | None = None,
) -> list[CandidateCam]:
    """Generate and 3D-raycast preset-aware trackside candidates (spectator or elevated TV crane) with foliage & crowd checks."""
    n = len(track.pts)
    wstep = track.wp_step_m
    is_tv = preset in ("tv", "tv_helicam")
    raw_specs: list[tuple[int, int, str, np.ndarray, float, float]] = []

    # --- Tier 1: Crowd-anchored candidates (placed in front of 2D crowd/foliage cutouts for spectator mode) ---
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
            if d < road_min + 0.1 or d > (28.0 if is_tv else 22.0):
                continue
            p = cpts[idx].astype(np.float64)
            dy_road = float(p[1] - track.pts[wi, 1])
            if is_tv:
                if dy_road < 1.0 or dy_road > 12.0:
                    continue
            elif dy_road < -0.6 or dy_road > 6.5:
                continue
            b_id = wi // bin_wps
            pref = abs(d - (10.0 if is_tv else 5.5)) + (0.0 if dy_road >= 0.0 else 2.0)
            bin_buckets.setdefault(b_id, []).append((pref, wi, p))

        for _b_id, items in sorted(bin_buckets.items()):
            items.sort(key=lambda x: x[0])
            _pref, wi, p = items[0]
            c_eye = max(2.2, eye_height * 0.6) if is_tv else eye_height
            if is_tv:
                cam_p = np.array([p[0], p[1] + c_eye, p[2]], dtype=np.float64)
                raw_specs.append((wi, 0, "crowd", cam_p, float(p[1]), float(cam_p[1] - track.pts[wi, 1])))
            else:
                p_road = track.pts[wi]
                lat = track.lat_left[wi]
                dot_side = float((p[0] - p_road[0]) * lat[0] + (p[2] - p_road[2]) * lat[2])
                c_side = 1 if dot_side >= 0.0 else -1
                road_w = float(track.width[wi, 0] if c_side == 1 else track.width[wi, 1])
                front_extra = geom.nearest_crowd_or_foliage_edge(p_road, c_side * lat, track.tang[wi], road_w)
                max_front = min(2.2, max(0.20, front_extra if front_extra is not None else 2.2))
                front_candidates = [0.20, 0.65, 1.25]
                if front_extra is not None and front_extra >= 0.15:
                    front_candidates.insert(0, round(min(max_front, 0.90), 2))
                chosen_cam = None
                chosen_gy = float(p_road[1])
                tgt32 = (p_road + np.array([0.0, 0.80, 0.0])).astype(np.float32)
                for ex in front_candidates:
                    pxz = p_road + c_side * lat * (road_w + ex)
                    gy_p = geom.sample_ground_y(float(pxz[0]), float(pxz[2]), float(p_road[1]), max_delta=4.0)
                    gy_use = float(p_road[1]) if gy_p is None else float(gy_p)
                    cand_p = np.array([pxz[0], gy_use + c_eye, pxz[2]], dtype=np.float64)
                    c32 = cand_p.astype(np.float32)
                    if (
                        not geom.check_point_in_crowd(c32, min_dist=1.8)
                        and not geom.check_point_in_foliage(c32, full_canopy=True)
                        and geom.count_crowd_hits(c32, tgt32) == 0
                    ):
                        chosen_cam = cand_p
                        chosen_gy = gy_use
                        break
                if chosen_cam is not None:
                    raw_specs.append((wi, c_side, "crowd", chosen_cam, chosen_gy, float(chosen_cam[1] - p_road[1])))

    # --- Tier 2: Roadside / embankment / elevated broadcast crane candidates ---
    dense_m = 15.0 if track.total_len < 12000.0 else 20.0
    sample_step = max(1, int(round(dense_m / wstep)))
    for k_i, wi in enumerate(range(0, n, sample_step)):
        if not (track.is_hairpin[wi] or village_mask[wi]) and (k_i % 2 != 0):
            continue
        p_road = track.pts[wi]
        lat = track.lat_left[wi]
        if is_tv:
            offsets_tiers = (
                (4.5, eye_height, "tv_crane"),
                (10.0, eye_height, "tv_crane"),
                (10.0, min(9.5, eye_height + 2.5), "tv_crane"),
                (18.0, min(9.5, eye_height + 2.5), "tv_crane"),
                (26.0, eye_height, "tv_crane"),
            )
        else:
            raw_offs = (0.20, 0.65, 1.50, 3.00, 5.20) if (village_mask[wi] or track.is_hairpin[wi]) else (0.25, 0.85, 1.90, 4.00, 7.50)
            offsets_tiers = tuple((ex, eye_height, "bank") for ex in raw_offs)

        for side in (1, -1):
            coll_w = float(track.dwidth[wi, 0] if side == 1 else track.dwidth[wi, 1])
            road_w = float(track.width[wi, 0] if side == 1 else track.width[wi, 1])
            base_w = min(max(coll_w, road_w), road_w + 2.5) if is_tv else road_w
            front_extra = None if is_tv else geom.nearest_crowd_or_foliage_edge(p_road, side * lat, track.tang[wi], road_w)
            side_tiers = list(offsets_tiers)
            if not is_tv and front_extra is not None and front_extra >= 0.12:
                hug_ex = round(max(0.12, min(front_extra, 2.2)), 2)
                side_tiers.insert(0, (hug_ex, eye_height, "bank"))

            for extra, cam_h, c_tier in side_tiers:
                if not is_tv and front_extra is not None and front_extra < 3.5 and (front_extra + 0.35 < extra < 3.8):
                    continue
                xz = p_road + side * lat * (base_w + extra)
                gy = geom.sample_ground_y(float(xz[0]), float(xz[2]), float(p_road[1]), max_delta=14.0 if is_tv else 10.0)
                if gy is None:
                    if (is_tv and extra <= 12.0) or (not is_tv and extra <= 3.0):
                        gy = float(p_road[1])
                    else:
                        continue
                dy_g = gy - float(p_road[1])
                if is_tv:
                    if dy_g < -2.0 or dy_g > 12.0:
                        continue
                elif dy_g < -0.8 or dy_g > 7.5:
                    continue
                cam_p = np.array([xz[0], gy + cam_h, xz[2]], dtype=np.float64)
                raw_specs.append((wi, side, c_tier, cam_p, gy, float(cam_p[1] - p_road[1])))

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

    if is_tv:
        max_app_wps = max(8, min(n // 2, int(round(min(480.0, track.total_len * 0.45) / wstep))))
        max_dep_wps = max(6, min(n // 2, int(round(min(380.0, track.total_len * 0.40) / wstep))))
    else:
        max_app_wps = max(8, min(n // 3, int(round(min(280.0, track.total_len * 0.35) / wstep))))
        max_dep_wps = max(6, min(n // 3, int(round(min(250.0, track.total_len * 0.32) / wstep))))
    vis_step = max(1, int(round(20.0 / wstep)))
    mid_step = max(1, int(round(10.0 / wstep)))
    fine_step = max(1, int(round(5.0 / wstep)))
    act_step = max(1, int(round(10.0 / wstep)))
    act_margin = max(2, int(round(20.0 / wstep)))
    is_short_circuit = track.total_len < 3000.0

    car_pts = (track.pts + np.array([0.0, 0.80, 0.0])).astype(np.float32)
    candidates: list[CandidateCam] = []
    cid = 0

    min_road_thresh = 1.0 if is_tv else 0.10
    total_raw = len(raw_specs)
    for idx, (wi, side, tier, cam_p, gy, dy_road) in enumerate(raw_specs):
        if idx > 0 and idx % 2000 == 0:
            print(f"[rf2_cam_gen]   LOS progress: {idx}/{total_raw} (valid={len(candidates)})", flush=True)
        if progress_cb is not None and (idx % 500 == 0 or idx == total_raw - 1):
            progress_cb(f"LOS progress: {idx}/{total_raw} (valid={len(candidates)})", (idx + 1) / max(1, total_raw))
        if min_road_clear[idx] < min_road_thresh:
            continue
        cp32 = cam_p.astype(np.float32)
        if geom.check_point_inside_building(cp32):
            continue
        if geom.check_point_in_foliage(cp32, full_canopy=(not is_tv)):
            continue
        if not is_tv and geom.check_point_in_crowd(cp32, min_dist=1.8):
            continue

        if not geom.is_segment_visible(cp32, car_pts[wi]):
            if not (geom.is_segment_visible(cp32, car_pts[(wi - 1) % n]) or geom.is_segment_visible(cp32, car_pts[(wi + 1) % n])):
                continue

        if not is_tv:
            if geom.count_crowd_hits(cp32, car_pts[wi], radius=1.4) > 0:
                continue
            if geom.count_near_foliage_hits(cp32, car_pts[wi], max_dist_m=7.5) > 0:
                continue

        # Strict continuous LOS walk (coarse 20m steps + 10m/5m boundary refinement, never skipping gaps).
        s_rel = 0
        for step in range(vis_step, max_app_wps + 1, vis_step):
            if geom.is_segment_visible(cp32, car_pts[(wi - step) % n]):
                s_rel = -step
            else:
                break
        if (-s_rel + mid_step) <= max_app_wps and geom.is_segment_visible(cp32, car_pts[(wi + s_rel - mid_step) % n]):
            s_rel -= mid_step
        if (-s_rel + fine_step) <= max_app_wps and geom.is_segment_visible(cp32, car_pts[(wi + s_rel - fine_step) % n]):
            s_rel -= fine_step

        e_rel = 0
        for step in range(vis_step, max_dep_wps + 1, vis_step):
            if geom.is_segment_visible(cp32, car_pts[(wi + step) % n]):
                e_rel = step
            else:
                break
        if (e_rel + mid_step) <= max_dep_wps and geom.is_segment_visible(cp32, car_pts[(wi + e_rel + mid_step) % n]):
            e_rel += mid_step
        if (e_rel + fine_step) <= max_dep_wps and geom.is_segment_visible(cp32, car_pts[(wi + e_rel + fine_step) % n]):
            e_rel += fine_step

        horiz_dist = float(math.hypot(cam_p[0] - track.pts[wi, 0], cam_p[2] - track.pts[wi, 2]))
        app_len = float(-s_rel * wstep)
        dep_len = float(e_rel * wstep)
        span_m = float((e_rel - s_rel) * wstep)
        min_req_span = 30.0 if is_short_circuit else (45.0 if (track.is_hairpin[wi] or village_mask[wi]) else 70.0)
        if span_m < min_req_span:
            continue

        min_app_track = 12.0 if is_short_circuit else (20.0 if (track.is_hairpin[wi] or village_mask[wi]) else 28.0)
        min_dep_track = 12.0 if is_short_circuit else (18.0 if (track.is_hairpin[wi] or village_mask[wi]) else 24.0)
        prefer_static = False
        static_dir = 0
        if app_len < min_app_track or dep_len < min_dep_track:
            if max(app_len, dep_len) >= (25.0 if is_short_circuit else 30.0):
                prefer_static = True
                if app_len > dep_len * 1.15:
                    static_dir = -1
                elif dep_len > app_len * 1.15:
                    static_dir = 1
                else:
                    static_dir = -1 if app_len >= dep_len else 1
            else:
                continue

        valid_acts: list[int] = []
        if prefer_static and static_dir == 1:
            # Downstream-aimed StaticCam: activate right near/at camera (-10..0 m) so preceding cam holds full pass.
            lo_r = max(s_rel, -max(1, int(round(10.0 / wstep))))
            hi_r = 0
            r_iter = range(lo_r, hi_r + 1, 1)
        elif prefer_static and static_dir == -1:
            # Upstream-aimed StaticCam: activate well ahead of camera (55-120 m on full tracks) for oncoming framing.
            hi_up_m = 15.0 if is_short_circuit else 35.0
            max_up_m = 60.0 if is_short_circuit else 120.0
            hi_r = min(-1, -max(1, int(round(hi_up_m / wstep))))
            lo_r = max(s_rel, -max(abs(hi_r), int(round(max_up_m / wstep))))
            if hi_r < lo_r:
                lo_r, hi_r = s_rel, min(e_rel - 1, -1)
            r_iter = range(lo_r, hi_r + 1, act_step)
        else:
            # TrackingCam: leave room after pass so camera doesn't activate right at cut-off.
            hi_r = min(e_rel - act_margin, -1)
            if hi_r < s_rel:
                hi_r = min(e_rel - 1, -1)
            lo_r = s_rel
            r_iter = range(lo_r, hi_r + 1, act_step)

        for r in r_iter:
            w_cand = (wi + r) % n
            r_min = float(half_ws[w_cand]) + 2.5
            if wp_nonlocal_clear[w_cand] > r_min + 4.2:
                valid_acts.append(r)
                if r + 1 <= hi_r and not (prefer_static and static_dir == 1):
                    w_next = (wi + r + 1) % n
                    rn_min = float(half_ws[w_next]) + 2.5
                    if wp_nonlocal_clear[w_next] > rn_min + 4.2:
                        valid_acts.append(r + 1)
        if not valid_acts and prefer_static and static_dir == 1:
            r_min = float(half_ws[wi]) + 2.5
            if wp_nonlocal_clear[wi] > r_min + 4.2:
                valid_acts.append(0)
        if not valid_acts:
            continue

        oblique_crowd_hits = 0
        if not is_tv:
            oblique_crowd_hits = (
                geom.count_crowd_hits(cp32, car_pts[(wi + s_rel // 2) % n], radius=1.4)
                + geom.count_crowd_hits(cp32, car_pts[(wi + e_rel // 2) % n], radius=1.4)
            )

        f_hits = (
            geom.count_foliage_hits(cp32, car_pts[wi])
            + geom.count_foliage_hits(cp32, car_pts[(wi + s_rel // 2) % n])
            + geom.count_foliage_hits(cp32, car_pts[(wi + e_rel // 2) % n])
        )

        score = 0.0
        span_wps = np.arange(s_rel, e_rel + 1)
        local_k = np.abs(track.kappa[(wi + span_wps) % n])
        local_hp = bool(np.any(track.is_hairpin[(wi + span_wps) % n]))
        app_curve = float(np.sum(np.abs(track.kappa[(wi + np.arange(s_rel, 1)) % n]))) if s_rel < 0 else 0.0
        dep_curve = float(np.sum(np.abs(track.kappa[(wi + np.arange(0, e_rel + 1)) % n]))) if e_rel > 0 else 0.0
        corner_wps = span_wps[local_k > 0.012]
        exit_clear_m = float((e_rel - int(corner_wps[-1])) * wstep) if len(corner_wps) > 0 else 0.0
        is_open = (not village_mask[wi]) and (not track.is_hairpin[wi]) and (abs(float(track.kappa[wi])) < 0.010)
        open_score = (min(span_m, 300.0) / 300.0) if is_open else 0.0
        road_w_wi = float(max(track.width[wi, 0], track.width[wi, 1]))
        edge_dist = horiz_dist - road_w_wi

        if is_tv:
            if tier == "tv_crane":
                score += 2.5
            elif tier == "crowd":
                score += 1.5
            if 8.0 <= horiz_dist <= 28.0:
                score += 3.0
            elif horiz_dist < 4.5:
                score -= 2.0
            if 4.0 <= dy_road <= 12.0:
                score += 2.8
            elif dy_road < 2.0:
                score -= 1.5
            score += min(app_len, 420.0) * 0.032 + min(dep_len, 280.0) * 0.016
            if not local_hp and abs(float(track.kappa[wi])) < 0.006 and span_m >= 180.0:
                score += 2.5
        else:
            if tier == "crowd":
                score += 2.8
            if 0.10 <= edge_dist <= 3.2:
                score += 4.0
            elif edge_dist <= 6.5:
                score += 2.2
            elif edge_dist > 8.5:
                score -= 1.5
            if 1.4 <= dy_road <= 4.5:
                score += 1.5
            score += min(app_len, 200.0) * 0.022 + min(dep_len, 180.0) * 0.024
            if prefer_static:
                score -= 0.4
            elif min(app_len, dep_len) >= 35.0:
                score += 1.8
            if is_open and span_m >= 140.0:
                score += 2.4 * open_score
        if len(corner_wps) > 0:
            if exit_clear_m >= 25.0 or (dep_len >= 28.0 and dep_curve >= app_curve * 0.85):
                score += 2.8 + min(exit_clear_m, 80.0) * 0.02
            elif dep_len < 18.0 and app_curve > dep_curve * 2.0 and not prefer_static:
                score -= 1.5
        if local_hp:
            hp_cov = float(np.sum(local_k))
            score += min(hp_cov * 18.0, 5.0)
        if ref_dist[idx] < 10.0:
            score -= 2.0
        score -= min(f_hits * 1.4, 7.0)
        score -= min(oblique_crowd_hits * 3.5, 10.5)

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
                prefer_static=prefer_static,
                static_dir=static_dir,
                open_score=open_score,
            )
        )
        cid += 1

    return candidates


def _compute_straight_mask(track: AIWTrack) -> np.ndarray:
    """Identify straight / fast low-curvature sections eligible for longer TV broadcast zoom shots."""
    n = len(track.pts)
    raw = (~track.is_hairpin) & (np.abs(track.kappa) < 0.006)
    win = max(1, min(n // 8, int(round(30.0 / track.wp_step_m))))
    smoothed = raw.copy()
    for shift in range(-win, win + 1):
        smoothed &= np.roll(raw, shift)
    return smoothed


def _solve_linear_dp(
    track: AIWTrack,
    candidates: list[CandidateCam],
    start_wp: int,
    cam_penalty: float,
    target_count: int,
    *,
    straight_boost: float = 1.0,
    open_boost: float = 1.0,
    village_mask: np.ndarray | None = None,
    bridge_max_m: float = 140.0,
) -> list[tuple[CandidateCam, int, int, int]] | None:
    """Solve minimum-cost sequential cover around [start_wp .. start_wp + N] with exact handoffs."""
    n = len(track.pts)
    wstep = track.wp_step_m
    avg_seg_m = track.total_len / max(4, target_count)
    ideal_default_wps = max(3.0, avg_seg_m / wstep)
    min_seg_base = max(2, int(round(max(18.0, avg_seg_m * 0.35) / wstep)))
    min_seg_hp = max(2, int(round(max(14.0, avg_seg_m * 0.25) / wstep)))
    has_boost = (straight_boost > 1.05) or (open_boost > 1.05)
    max_cap_m = min(680.0, max(320.0, avg_seg_m * 3.0)) if has_boost else min(500.0, max(240.0, avg_seg_m * 2.5))
    max_seg_wps = max(min_seg_base + 4, int(round(max_cap_m / wstep)))
    bridge_max = max(4, int(round(bridge_max_m / wstep)))
    wrap_shift_lim = min(n - 1, max(12, int(round(250.0 / wstep))))
    is_straight = _compute_straight_mask(track) if straight_boost > 1.05 else None
    if open_boost > 1.05:
        open_mask = (~track.is_hairpin) & (np.abs(track.kappa) < 0.010)
        if village_mask is not None:
            open_mask = open_mask & (~village_mask)
    else:
        open_mask = None
    min_dep_wps = max(2, int(round(18.0 / wstep)))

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
                    min_cw = u if (c.prefer_static and c.static_dir == 1) else (u + 1)
                    if cw >= min_cw and vb >= u + min_seg_hp:
                        act_at[u].append((c, cw, vb))

    for u in range(n):
        if len(act_at[u]) > 10:
            pref_lead = 0.35 * ideal_default_wps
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
        if track.is_hairpin[wi_u]:
            ideal_wps = max(3.0, ideal_default_wps * 0.65)
        elif is_straight is not None and is_straight[wi_u]:
            ideal_wps = max(3.0, ideal_default_wps * straight_boost)
        elif open_mask is not None and open_mask[wi_u]:
            ideal_wps = max(3.0, ideal_default_wps * open_boost)
        else:
            ideal_wps = ideal_default_wps

        for c, cw, vb in act_at[u][:8]:
            min_seg = min_seg_hp if track.is_hairpin[(start_wp + cw) % n] else min_seg_base
            if c.prefer_static and c.static_dir == -1:
                hi_v = min(n, vb, cw + max(2, int(round(22.0 / wstep))), u + max_seg_wps)
                lo_v = max(u + min_seg, cw + 1)
            elif c.prefer_static:
                hi_v = min(n, vb, u + max_seg_wps)
                lo_v = max(u + min_seg, cw + 1)
            else:
                hi_v = min(n, vb, u + max_seg_wps)
                req_dep = min_dep_wps if (cw + min_dep_wps) <= hi_v else 1
                lo_v = max(u + min_seg, cw + req_dep)
            base_cost = dp[u] + cam_penalty - c.score * 1.4
            if lo_v <= hi_v:
                min_hold_static = max(4, int(round(90.0 / wstep)))
                for v in range(lo_v, hi_v + 1):
                    if v != n and not act_at[v]:
                        continue
                    seg_wps = float(v - u)
                    len_pen = ((seg_wps - ideal_wps) / ideal_wps) ** 2 * 4.0
                    dep_pen = 0.0
                    if not c.prefer_static:
                        if (cw - u) < min_dep_wps:
                            dep_pen += 2.2
                        if (v - cw) < min_dep_wps:
                            dep_pen += 2.8
                    elif c.static_dir == 1:
                        if (v - cw) < min_dep_wps:
                            dep_pen += 2.0
                        elif (v - cw) >= min_hold_static:
                            dep_pen -= 1.8
                    tot = base_cost + len_pen + dep_pen
                    if tot < dp[v]:
                        dp[v] = tot
                        parent[v] = (u, c, cw, v)

            bridge_start = max(max(u + min_seg, cw + 1), hi_v + 1)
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
    *,
    straight_boost: float = 1.0,
    open_boost: float = 1.0,
    village_mask: np.ndarray | None = None,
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
    chosen_bridge_m = 140.0
    best_chain: list[tuple[CandidateCam, int, int, int]] | None = None
    best_diff = 10**9
    bridge_tiers = (140.0, 350.0, 800.0, max(1600.0, track.total_len * 0.25))
    for b_m in bridge_tiers:
        for s_wp in start_candidates[:6]:
            probe = _solve_linear_dp(
                track,
                candidates,
                s_wp,
                5.0,
                target_count=target_count,
                straight_boost=straight_boost,
                open_boost=open_boost,
                village_mask=village_mask,
                bridge_max_m=b_m,
            )
            if probe is not None:
                chosen_start = s_wp
                chosen_bridge_m = b_m
                best_chain = probe
                best_diff = abs(len(probe) - target_count)
                break
        if best_chain is not None:
            break

    lo_p, hi_p = -20.0, 80.0
    tol = max(1, int(round(target_count * 0.06)))

    for _ in range(12):
        mid = 0.5 * (lo_p + hi_p)
        chain = _solve_linear_dp(
            track,
            candidates,
            chosen_start,
            mid,
            target_count=target_count,
            straight_boost=straight_boost,
            open_boost=open_boost,
            village_mask=village_mask,
            bridge_max_m=chosen_bridge_m,
        )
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
        seg_start_wp = (chosen_start + u) % n
        seg_end_wp = (chosen_start + v) % n
        act_wp = _wp_midpoint(track, seg_start_wp, seg_end_wp)
        out.append((c, act_wp, seg_start_wp, seg_end_wp))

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
    *,
    seg_len_m: float = 120.0,
    path_move_mode: str = "chase",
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

    road_w_c = float(track.width[cand.wp_idx, 0] if side == 1 else track.width[cand.wp_idx, 1])
    lat_offset = max(road_w_c + 1.4, min(cand.horiz_dist, 14.0))
    anchors: list[list[float]] = []
    anchor_wps: list[int] = []

    for ai, offset_m in enumerate(span_offsets_m):
        wi = (cand.wp_idx + int(round(offset_m / wstep))) % n
        anchor_wps.append(wi)
        p_road = track.pts[wi]
        lat = track.lat_left[wi]
        rw_i = float(track.width[wi, 0] if side == 1 else track.width[wi, 1])
        xz = p_road + side * lat * max(rw_i + 1.4, lat_offset)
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
        if float(np.min(d_xz)) < 0.5:
            return None
        if geom.check_point_inside_building(cp):
            return None
        if geom.check_point_in_foliage(cp, full_canopy=True):
            return None
        if geom.check_point_in_crowd(cp, min_dist=2.2):
            return None
        car_tgt = (track.pts[nearest_wi] + np.array([0.0, 0.80, 0.0])).astype(np.float32)
        if not geom.is_segment_visible(cp, car_tgt):
            return None

    path_len = float(np.sum(np.linalg.norm(np.diff(ctrl_arr, axis=0), axis=1)))
    mode = (path_move_mode or "chase").lower()
    if mode == "fixed_mps":
        est_time_s = max(3.0, max(seg_len_m, path_len) / 38.0)
        mov_rate = round(float(np.clip(path_len / est_time_s, 1.8, 5.0)), 3)
    else:
        mov_rate = round(float(np.clip(path_len / max(seg_len_m, 45.0), 0.12, 0.30)), 4)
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
    flags1 = int(entry.get("flags1") if "flags1" in entry else (2 if ctrl_pts else 0))
    if ctrl_pts:
        pos = np.asarray(ctrl_pts[0], dtype=np.float64)
        mov_rate = float(entry.get("movement_rate") or (0.22 if (flags1 & 2) else 2.5))
    else:
        pos = np.asarray(entry.get("pos") or track.pts[0] + np.array([6.0, 1.8, 0.0]), dtype=np.float64)
        mov_rate = 0.0

    if "activation_points" in entry:
        activation_points = parse_activation_points(entry["activation_points"], track)
        awp = activation_points[0].wp_idx
        act_p = activation_points[0].pos.copy()
    else:
        awp = int(entry.get("act_wp") if "act_wp" in entry else np.argmin(np.sum((track.pts - pos[None, :]) ** 2, axis=1))) % n
        act_p = track.pts[awp].copy()
        activation_points = []
    aim_raw = entry.get("aim")
    aim = np.asarray(aim_raw, dtype=np.float64) if aim_raw else (act_p + np.array([0.0, 0.85, 0.0]))
    fov = float(entry.get("fov") or 34.0)

    fov_min = float(entry.get("fov_min") or fov)
    min_fov = float(entry.get("min_fov") or 5.0)
    max_zoom = float(entry.get("max_zoom") if "max_zoom" in entry else entry.get("max_zoom_factor", 0.10))

    r_min = float(min(max(track.width[awp, 2], track.width[awp, 3]), max(track.width[awp, 0], track.width[awp, 1]) + 2.5)) + 2.5
    d_other = compute_nonlocal_clearance(act_p, awp, track, local_arc_guard=35.0)
    r_safe = activation_points[0].radius if activation_points else max(r_min, min(14.0, d_other - 4.0))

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
        fov_min=fov_min,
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
        min_fov=min_fov,
        max_zoom_factor=max_zoom,
        activation_points=activation_points,
    )


def build_placed_cameras(
    track: AIWTrack,
    geom: rf2_gmt.SpatialTrackGeometry,
    chain: list[tuple[CandidateCam, int, int, int]],
    village_mask: np.ndarray,
    *,
    target_group: int = 2,
    preset: str = "spectator",
    eye_height: float = 1.80,
    static_ratio: float = 0.13,
    auto_zoom_ratio: float = 0.0,
    flightpath_ratio: float = 0.10,
    flightpath_style: str = "dolly",
    path_move_mode: str = "chase",
    overrides: dict | None = None,
) -> list[PlacedCam]:
    """Assign StaticCam/TrackingCam/Flightpath types, FOV/Auto-Zoom, Flags1, Groups bitmask, and safe ActivationRadius."""
    n = len(track.pts)
    m = len(chain)
    wstep = track.wp_step_m
    is_tv = preset in ("tv", "tv_helicam")
    eff_path_mode = (path_move_mode or "chase").lower()
    default_groups_mask = 1 << (target_group - 1)
    road_max = np.maximum(track.width[:, 0], track.width[:, 1])
    is_straight = _compute_straight_mask(track)

    ov_by_name: dict[str, dict] = {}
    if overrides and isinstance(overrides.get("cameras"), dict):
        ov_by_name = overrides["cameras"]

    # Score StaticCam suitability and auto-promote occluded one-sided candidates
    static_idxs: set[int] = {idx for idx, (c, _awp, _ss, _se) in enumerate(chain) if c.prefer_static}
    static_scores: list[tuple[float, int]] = []
    for idx, (c, act_wp, seg_s, seg_e) in enumerate(chain):
        if idx in static_idxs:
            continue
        seg_len_m = float(((seg_e - seg_s) % n) * wstep)
        max_st_h = 24.0 if is_tv else 16.0
        if seg_len_m > 265.0 or c.horiz_dist > max_st_h:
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
    for _sc, idx in static_scores:
        if len(static_idxs) >= target_statics:
            break
        if any(((idx - prev) % m) <= 2 or ((prev - idx) % m) <= 2 for prev in static_idxs):
            continue
        static_idxs.add(idx)

    # Score Auto-Zoom TrackingCam suitability (tv / tv_helicam / explicit auto_zoom_ratio > 0)
    zoom_idxs: set[int] = set()
    if auto_zoom_ratio > 0.0 and m >= 1:
        zoom_cands: list[tuple[float, int]] = []
        for idx, (c, _awp, seg_s, seg_e) in enumerate(chain):
            if idx in static_idxs:
                continue
            seg_len_m = float(((seg_e - seg_s) % n) * wstep)
            z_score = seg_len_m + 0.5 * c.vis_span_m + (120.0 if is_straight[c.wp_idx] else 0.0)
            zoom_cands.append((z_score, idx))
        zoom_cands.sort(reverse=True)
        n_track_avail = len(zoom_cands)
        n_zoom = min(n_track_avail, max(1, int(round(n_track_avail * min(1.0, auto_zoom_ratio))))) if n_track_avail else 0
        for _zsc, idx in zoom_cands[:n_zoom]:
            zoom_idxs.add(idx)

    # Score auto-flightpath TrackingCam suitability (clear straights/fast sweepers)
    fp_data_by_idx: dict[int, tuple[list[list[float]], list[list[float]], float]] = {}
    if flightpath_style not in ("off", "helicam") and flightpath_ratio > 0 and m >= 4:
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
            seg_len_m = float(((chain[idx][3] - chain[idx][2]) % n) * wstep)
            built = _build_auto_flightpath(
                track,
                geom,
                c,
                flightpath_style,
                eye_height,
                road_max,
                len(chosen_fps),
                seg_len_m=seg_len_m,
                path_move_mode=eff_path_mode,
            )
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
        is_zoom = (idx in zoom_idxs) and not is_static
        if is_static:
            name = f"STATIC{target_group}_{st_num:03d}"
            st_num += 1
        elif is_fp:
            name = f"FLIGHT{target_group}_{fp_num:03d}"
            fp_num += 1
        elif is_tv:
            name = f"TV{target_group}_{tr_num:03d}"
            tr_num += 1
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
                mov_rate = float(ov.get("movement_rate") or mov_rate or (2.5 if eff_path_mode == "fixed_mps" else 0.22))
            else:
                mov_rate = 0.0
        elif "movement_rate" in ov:
            mov_rate = float(ov["movement_rate"])

        has_manual_pos = ("pos" in ov and not ("flightpath_anchors" in ov and ctrl_pts)) or any(
            k in ov for k in ("dx", "dy", "dz")
        )
        if "pos" in ov and not ("flightpath_anchors" in ov and ctrl_pts):
            pos = np.asarray(ov["pos"], dtype=np.float64)
        elif "dx" in ov or "dy" in ov or "dz" in ov:
            pos = pos + np.array([float(ov.get("dx", 0.0)), float(ov.get("dy", 0.0)), float(ov.get("dz", 0.0))])

        activation_points = []
        if "activation_points" in ov:
            activation_points = parse_activation_points(ov["activation_points"], track)
            awp = activation_points[0].wp_idx
            act_p = activation_points[0].pos.copy()
        elif "act_wp" in ov:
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
        if activation_points:
            r_safe = activation_points[0].radius

        seg_len_m = float(((seg_e - seg_s) % n) * wstep)
        min_fov = 5.0
        max_zoom = 0.10
        if cam_type == "StaticCam":
            sdir = c.static_dir
            lead_m_dp = float(((c.wp_idx - awp) % n) * wstep)
            dep_m_dp = float(((seg_e - c.wp_idx) % n) * wstep)
            if sdir == 0:
                if dep_m_dp >= max(55.0, lead_m_dp * 0.85):
                    sdir = 1
                elif lead_m_dp > dep_m_dp * 1.15:
                    sdir = -1
                else:
                    app_m = float(-c.vis_start_rel * wstep)
                    dep_m = float(c.vis_end_rel * wstep)
                    if dep_m >= app_m * 0.9:
                        sdir = 1
                    else:
                        sdir = -1 if app_m > dep_m * 1.1 else (1 if idx % 2 == 0 else -1)
            if sdir < 0:
                app_wps = max(2, int(round(min(max(25.0, lead_m_dp * 0.55), 65.0) / wstep)))
                aim_wp = (c.wp_idx - app_wps) % n
                cone_chk_wp = (c.wp_idx - max(1, app_wps // 2)) % n
            else:
                span_past_c = max(2, (seg_e - c.wp_idx) % n)
                dep_wps = max(2, min(span_past_c, int(round(45.0 / wstep))))
                aim_wp = (c.wp_idx + dep_wps) % n
                cone_chk_wp = (c.wp_idx + max(1, min(span_past_c, dep_wps * 2))) % n
            aim = track.pts[aim_wp] + np.array([0.0, 0.75, 0.0])

            # Lower StaticCam into [0.50m, eye_height], stepping up +0.20m if a barrier/kerb occludes LOS.
            if not has_manual_pos and not is_fp:
                gy_s = geom.sample_ground_y(float(pos[0]), float(pos[2]), float(pos[1] - eye_height), max_delta=8.0)
                base_gy = float(gy_s) if gy_s is not None else float(c.ground_y)
                max_h = max(0.50, eye_height)
                hi_low = max(0.50, min(max_h, eye_height * 0.85 if eye_height > 0.65 else max_h))
                pref_h = round(0.50 + (0.25 + 0.55 * ((idx % 3) / 2.0)) * (hi_low - 0.50), 2)
                aim_tgt32 = aim.astype(np.float32)
                act_tgt32 = (act_p + np.array([0.0, 0.80, 0.0])).astype(np.float32)
                chosen_y = float(pos[1])
                h_try = pref_h
                while h_try <= max_h + 1e-4:
                    cand_p32 = np.array([pos[0], base_gy + h_try, pos[2]], dtype=np.float32)
                    if geom.is_segment_visible(cand_p32, aim_tgt32) and geom.is_segment_visible(cand_p32, act_tgt32):
                        chosen_y = base_gy + h_try
                        break
                    h_try = round(h_try + 0.20, 2)
                pos[1] = chosen_y

            fov_min = 29.0
            fov_max = float(np.clip(28.0 + (12.0 - min(c.horiz_dist, 12.0)) * 0.9 - (3.0 if seg_len_m > 120.0 else 0.0), 24.0, 42.0))
            aim_dir = aim - pos
            aim_dn = float(np.linalg.norm(aim_dir))
            if aim_dn > 1e-4:
                aim_dir_u = aim_dir / aim_dn
                for check_pt in (track.pts[c.wp_idx] + np.array([0.0, 0.75, 0.0]), track.pts[cone_chk_wp] + np.array([0.0, 0.75, 0.0])):
                    dv = check_pt - pos
                    dvn = float(np.linalg.norm(dv))
                    if dvn > 1e-4:
                        ang_deg = math.degrees(math.acos(float(np.clip(np.dot(aim_dir_u, dv / dvn), -1.0, 1.0))))
                        if ang_deg * 2.15 > fov_max:
                            fov_max = float(min(48.0, round(ang_deg * 2.15, 1)))
        elif is_zoom:
            fov_min = 38.0
            fov_max = float(np.clip(30.0 - seg_len_m * 0.025, 16.0, 28.0))
            min_fov = float(np.clip(8.0 - seg_len_m * 0.012, 2.5, 7.0))
            max_zoom = 0.10 if seg_len_m >= 260.0 else 0.06
            aim = act_p + np.array([0.0, 0.85, 0.0])
        else:
            fov_min = 38.0
            fov_max = float(np.clip(36.0 - c.horiz_dist * 0.65, 18.0, 35.0)) if is_tv else float(np.clip(40.0 - c.horiz_dist * 0.95, 21.0, 38.0))
            aim = act_p + np.array([0.0, 0.85, 0.0])

        if "aim" in ov and ov["aim"]:
            aim = np.asarray(ov["aim"], dtype=np.float64)
        if "fov" in ov:
            fov_max = float(ov["fov"])
        if "fov_min" in ov:
            fov_min = float(ov["fov_min"])
        if "min_fov" in ov:
            min_fov = float(ov["min_fov"])
        if "max_zoom" in ov:
            max_zoom = float(ov["max_zoom"])

        if "flags1" in ov:
            flags1 = int(ov["flags1"])
        else:
            if is_zoom:
                flags1 = 1
            elif is_tv:
                flags1 = 0
            elif idx % 19 == 7 and c.horiz_dist <= 11.0:
                flags1 = 12
            elif idx % 9 == 3:
                flags1 = 4
            elif (c.tier == "crowd" and idx % 3 == 1) or (village_mask[c.wp_idx] and idx % 4 == 2):
                flags1 = 8
            else:
                flags1 = 0
            if len(ctrl_pts) >= 2 and eff_path_mode != "fixed_mps":
                flags1 |= 2

        if is_tv:
            tr_rate = float(np.clip(12.0 + max(0.0, 18.0 - c.horiz_dist) * 0.35, 12.0, 18.0))
        else:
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
                min_fov=min_fov,
                max_zoom_factor=max_zoom,
                activation_points=activation_points,
            )
        )

    # Adjust downstream StaticCams so they activate near the camera without truncating the preceding camera
    if len(placed) >= 2:
        half_ws_all = np.minimum(
            np.maximum(track.width[:, 2], track.width[:, 3]),
            np.maximum(track.width[:, 0], track.width[:, 1]) + 2.5,
        )
        m_p = len(placed)
        for idx, cur in enumerate(placed):
            if cur.cam_type != "StaticCam" or cur.name in ov_by_name or len(cur.control_points) >= 2:
                continue
            cam_wp = int(np.argmin(np.sum((track.pts - cur.pos[None, :]) ** 2, axis=1)))
            aim_xz = np.array([cur.aim[0] - cur.pos[0], 0.0, cur.aim[2] - cur.pos[2]], dtype=np.float64)
            tang_xz = np.array([track.tang[cam_wp, 0], 0.0, track.tang[cam_wp, 2]], dtype=np.float64)
            an = float(np.linalg.norm(aim_xz))
            tn = float(np.linalg.norm(tang_xz))
            if an <= 1e-4 or tn <= 1e-4:
                continue
            if float(np.dot(aim_xz / an, tang_xz / tn)) <= 0.20:
                continue  # upstream or side-aimed static cam keeps its approach activation
            lead_wps = (cam_wp - cur.act_wp) % n
            if lead_wps * wstep <= 16.0:
                continue
            prev_c = placed[(idx - 1) % m_p]
            next_c = placed[(idx + 1) % m_p]
            target_back_wps = max(0, int(round(6.0 / wstep)))
            pos32 = cur.pos.astype(np.float32)
            for back_off in range(target_back_wps, -1, -1):
                cand_awp = (cam_wp - back_off) % n
                if ((cand_awp - prev_c.act_wp) % n) < 2 or ((next_c.act_wp - cand_awp) % n) < 4:
                    continue
                d_clr = compute_nonlocal_clearance(track.pts[cand_awp], cand_awp, track, local_arc_guard=35.0)
                if d_clr <= float(half_ws_all[cand_awp]) + 6.7:
                    continue
                tgt32 = (track.pts[cand_awp] + np.array([0.0, 0.80, 0.0])).astype(np.float32)
                if not geom.is_segment_visible(pos32, tgt32):
                    continue
                cur.act_wp = cand_awp
                cur.act_pos = track.pts[cand_awp].copy()
                cur.seg_start_wp = cand_awp
                cur.dy_road = float(cur.pos[1] - track.pts[cand_awp, 1])
                cur.vis_span_m = round(((cur.seg_end_wp - cur.act_wp) % n) * wstep, 1)
                prev_c.seg_end_wp = cand_awp
                prev_c.vis_span_m = round(((cand_awp - prev_c.act_wp) % n) * wstep, 1)
                break

    # Append brand-new cameras added interactively in UI
    if overrides and isinstance(overrides.get("added_cameras"), list):
        for entry in overrides["added_cameras"]:
            if isinstance(entry, dict) and not entry.get("delete"):
                placed.append(_placed_from_override_entry(entry, track, geom, target_group))
        placed.sort(key=lambda cam: cam.act_wp)

    return _finalize_activation_layout(track, placed)


def _recompute_peer_activation_radii(track: AIWTrack, cams: list[PlacedCam]) -> list[PlacedCam]:
    """Ensure activation spheres around the lap satisfy local road bounds without hairpin or peer overlap."""
    if not cams:
        return cams
    all_points = [
        (cam_idx, point)
        for cam_idx, cam in enumerate(cams)
        for point in activation_points_for_cam(cam)
    ]
    for cam_idx, cam in enumerate(cams):
        points = activation_points_for_cam(cam)
        for point_idx, point in enumerate(points):
            awp = int(point.wp_idx) % len(track.pts)
            r_min = float(
                min(max(track.width[awp, 2], track.width[awp, 3]), max(track.width[awp, 0], track.width[awp, 1]) + 2.5)
            ) + 2.5
            d_other = compute_nonlocal_clearance(point.pos, awp, track, local_arc_guard=35.0)
            peer_dists = [
                float(np.linalg.norm(other.pos - point.pos))
                for other_cam_idx, other in all_points
                if other_cam_idx != cam_idx
            ]
            d_peer = min(peer_dists) if peer_dists else 999.0
            r_safe = min(14.0, d_other - 4.0, 0.5 * d_peer - 3.0)
            r_safe = max(r_min, r_safe)
            if not point.radius_is_manual:
                point.radius = float(r_safe)
            if point_idx == 0:
                cam.act_pos = point.pos.copy()
                cam.act_wp = awp
                cam.act_radius = float(point.radius)
                cam.hairpin_clearance = float(d_other)
    return cams


def _finalize_activation_layout(track: AIWTrack, cams: list[PlacedCam]) -> list[PlacedCam]:
    _recompute_peer_activation_radii(track, cams)
    update_activation_segments(track, cams)
    return cams


def _pick_hairpin_safe_act_wp(track: AIWTrack, start_wp: int, max_fwd_wps: int) -> int:
    """Find an activation waypoint at or shortly after start_wp with clean non-local clearance."""
    n = len(track.pts)
    road_max = np.maximum(track.width[:, 0], track.width[:, 1])
    far_max = np.maximum(track.width[:, 2], track.width[:, 3])
    half_ws = np.minimum(far_max, road_max + 2.5)
    for off in range(0, max(1, max_fwd_wps) + 1):
        w = (start_wp + off) % n
        r_min = float(half_ws[w]) + 2.5
        d_other = compute_nonlocal_clearance(track.pts[w], w, track, local_arc_guard=35.0)
        if d_other > r_min + 4.2:
            return w
    return start_wp % n


def _pick_hairpin_safe_act_wp_around(
    track: AIWTrack,
    swp: int,
    target_off: int,
    lo_off: int,
    hi_off: int,
    max_offset_wps: int,
) -> int:
    """Find an activation waypoint near swp + target_off (within [lo_off, hi_off]) with clean non-local clearance."""
    n = len(track.pts)
    road_max = np.maximum(track.width[:, 0], track.width[:, 1])
    far_max = np.maximum(track.width[:, 2], track.width[:, 3])
    half_ws = np.minimum(far_max, road_max + 2.5)
    base_off = max(lo_off, min(hi_off, target_off))
    offsets = [0]
    for d in range(1, max(0, max_offset_wps) + 1):
        offsets.extend((d, -d))
    for delta in offsets:
        cand_off = base_off + delta
        if cand_off < lo_off or cand_off > hi_off:
            continue
        w = (swp + cand_off) % n
        r_min = float(half_ws[w]) + 2.5
        d_other = compute_nonlocal_clearance(track.pts[w], w, track, local_arc_guard=35.0)
        if d_other > r_min + 4.2:
            return w
    return (swp + base_off) % n


def _build_helicam_pass(
    track: AIWTrack,
    geom: rf2_gmt.SpatialTrackGeometry,
    start_wp: int,
    end_wp: int,
    *,
    name: str,
    target_group: int,
    altitude: float = 35.0,
    lateral_offset: float = 24.0,
    side: int = 1,
    auto_zoom: bool = True,
    path_move_mode: str = "chase",
) -> PlacedCam:
    """Construct a prolonged aerial helicopter TrackingCam pass spanning [start_wp .. end_wp]."""
    n = len(track.pts)
    wstep = track.wp_step_m
    swp = int(start_wp) % n
    ewp = int(end_wp) % n
    span_wps = (ewp - swp) % n
    if span_wps < 4:
        span_wps = max(8, n // 2)
    span_m = float(span_wps * wstep)

    # Intercept sweep: start ~16% into sector and end at ~78% so car closes on and passes heli cleanly.
    k_anchors = max(3, min(7, int(round(span_m / 110.0)) + 1))
    start_frac, end_frac = 0.16, 0.78
    profiles = [
        (side, float(lateral_offset), 0.03),
        (-side, float(lateral_offset), 0.03),
        (side, min(10.0, float(lateral_offset) * 0.4), 0.0),
    ]
    best_choice: tuple[float, list[list[float]], list[list[float]]] | None = None
    for p_side, p_lat, tie_bonus in profiles:
        cand_anchors: list[list[float]] = []
        lifted_flags: list[bool] = []
        anchor_cars: list[np.ndarray] = []
        for k in range(k_anchors):
            frac = start_frac + (end_frac - start_frac) * (k / max(1, k_anchors - 1))
            wi = (swp + int(round(frac * span_wps))) % n
            p_road = track.pts[wi]
            lat = track.lat_left[wi]
            car_tgt = (p_road + np.array([0.0, 0.85, 0.0])).astype(np.float32)
            anchor_cars.append(car_tgt)
            chosen_pt: list[float] | None = None
            was_lifted = False
            for off_scale in (1.0, 0.5):
                xz = p_road + p_side * lat * (p_lat * off_scale)
                gy = geom.sample_ground_y(float(xz[0]), float(xz[2]), float(p_road[1]), max_delta=40.0)
                base_y = max(float(p_road[1]), gy) if gy is not None else float(p_road[1])
                cand_y = base_y + float(altitude)
                for step_i in range(6):
                    pt32 = np.array([xz[0], cand_y, xz[2]], dtype=np.float32)
                    clear = (
                        not geom.check_point_inside_building(pt32)
                        and not geom.check_point_in_foliage(pt32, full_canopy=True)
                        and geom.is_segment_visible(pt32, car_tgt)
                    )
                    if clear:
                        chosen_pt = [round(float(xz[0]), 3), round(float(cand_y), 3), round(float(xz[2]), 3)]
                        was_lifted = step_i > 0 or off_scale < 1.0
                        break
                    cand_y += 10.0
                if chosen_pt is not None:
                    break
            if chosen_pt is None:
                xz = p_road + p_side * lat * (p_lat * 0.4)
                chosen_pt = [round(float(xz[0]), 3), round(float(p_road[1] + altitude + 30.0), 3), round(float(xz[2]), 3)]
                was_lifted = True
            cand_anchors.append(chosen_pt)
            lifted_flags.append(was_lifted)

        # Single vertical smoothing pass (preserving lifted minimums) so altitude glides over ridges
        if len(cand_anchors) >= 3:
            ys = [pt[1] for pt in cand_anchors]
            for k in range(1, len(cand_anchors) - 1):
                sm_y = 0.25 * ys[k - 1] + 0.50 * ys[k] + 0.25 * ys[k + 1]
                cand_anchors[k][1] = round(max(ys[k] if lifted_flags[k] else sm_y, sm_y), 3)

        c_pts = interpolate_flightpath(cand_anchors, samples_per_seg=4, max_points=28)
        m_pts = max(1, len(c_pts))
        vis_ok = 0
        for ci, cp in enumerate(c_pts):
            cfrac = start_frac + (end_frac - start_frac) * (ci / max(1, m_pts - 1))
            wi_c = (swp + int(round(cfrac * span_wps))) % n
            car_tgt = (track.pts[wi_c] + np.array([0.0, 0.85, 0.0])).astype(np.float32)
            if geom.is_segment_visible(np.asarray(cp, dtype=np.float32), car_tgt):
                vis_ok += 1
        vis_ratio = vis_ok / m_pts
        score_p = vis_ratio + (tie_bonus if vis_ratio >= 0.92 else 0.0)
        if best_choice is None or score_p > best_choice[0]:
            best_choice = (score_p, cand_anchors, c_pts)

    assert best_choice is not None
    _, anchors, ctrl_pts = best_choice
    ctrl_arr = np.asarray(ctrl_pts, dtype=np.float64)
    path_len = float(np.sum(np.linalg.norm(np.diff(ctrl_arr, axis=0), axis=1)))
    mode = (path_move_mode or "chase").lower()
    if mode == "fixed_mps":
        est_time_s = max(4.0, span_m / 42.0)
        mov_rate = round(float(np.clip(path_len / est_time_s, 18.0, 32.0)), 3)
        heli_flags1 = 1 if auto_zoom else 0
    else:
        mov_rate = round(float(np.clip((path_len / max(span_m, 40.0)) * 0.82, 0.40, 0.65)), 4)
        heli_flags1 = (1 if auto_zoom else 0) | 2

    # Place beginning / middle / end activation points symmetrically inside [swp .. swp + span_wps]
    if span_wps < 6:
        act_fracs: tuple[float, ...] = (0.50,)
    elif span_m < 140.0 or span_wps < 12:
        act_fracs = (0.25, 0.75)
    else:
        act_fracs = (0.16, 0.50, 0.84)

    k_act = len(act_fracs)
    max_off = min(6, max(1, span_wps // 12))
    act_wps: list[int] = []
    prev_off = 0
    for i, f_i in enumerate(act_fracs):
        target_off = int(round(f_i * span_wps))
        lo_off = (prev_off + 1) if i > 0 else (1 if k_act > 1 else 0)
        hi_off = span_wps - (k_act - i)
        w = _pick_hairpin_safe_act_wp_around(track, swp, target_off, lo_off, hi_off, max_off)
        act_wps.append(w)
        prev_off = (w - swp) % n

    activation_points: list[ActivationPoint] = []
    first_r_safe = 14.0
    first_d_other = 999.0
    for pt_i, w in enumerate(act_wps):
        pt_p = track.pts[w].copy()
        r_min_w = float(
            min(max(track.width[w, 2], track.width[w, 3]), max(track.width[w, 0], track.width[w, 1]) + 2.5)
        ) + 2.5
        d_other_w = compute_nonlocal_clearance(pt_p, w, track, local_arc_guard=35.0)
        r_safe_w = max(r_min_w, min(14.0, d_other_w - 4.0))
        if pt_i == 0:
            first_r_safe = r_safe_w
            first_d_other = d_other_w
        activation_points.append(
            ActivationPoint(pos=pt_p, radius=float(r_safe_w), wp_idx=w, radius_is_manual=False)
        )

    pos = ctrl_arr[0].copy()
    awp = act_wps[0]
    act_p = track.pts[awp].copy()
    aim = act_p + np.array([0.0, 0.85, 0.0])

    gy0 = geom.sample_ground_y(float(pos[0]), float(pos[2]), float(track.pts[awp, 1]), max_delta=45.0)
    dy_ground = float(pos[1] - gy0) if gy0 is not None else float(altitude)
    dy_road = float(pos[1] - track.pts[awp, 1])
    h_dist = float(math.hypot(pos[0] - track.pts[awp, 0], pos[2] - track.pts[awp, 2]))

    return PlacedCam(
        name=name,
        cam_type="TrackingCam",
        group=target_group,
        groups_mask=1 << (target_group - 1),
        pos=pos,
        aim=aim,
        act_pos=act_p,
        act_radius=float(first_r_safe),
        act_wp=awp,
        seg_start_wp=swp,
        seg_end_wp=ewp,
        fov_min=38.0,
        fov_max=26.0,
        flags1=heli_flags1,
        tracking_rate=10.0,
        tier="helicam",
        dy_ground=dy_ground,
        dy_road=dy_road,
        horiz_dist=h_dist,
        vis_span_m=round(span_m, 1),
        hairpin_clearance=first_d_other,
        is_hairpin=bool(track.is_hairpin[awp]),
        is_village=False,
        foliage_hits=0,
        movement_rate=mov_rate,
        flightpath_anchors=anchors,
        control_points=ctrl_pts,
        min_fov=7.0,
        max_zoom_factor=0.035,
        activation_points=activation_points,
    )


def generate_helicam_group(
    track: AIWTrack,
    geom: rf2_gmt.SpatialTrackGeometry,
    *,
    target_group: int = 2,
    target_count: int | None = None,
    spacing: float | None = None,
    altitude: float = 35.0,
    lateral_offset: float = 24.0,
    auto_zoom: bool = True,
    path_move_mode: str = "chase",
) -> list[PlacedCam]:
    """Partition the lap into prolonged aerial helicopter flightpath sectors."""
    n = len(track.pts)
    defs = get_preset_defaults("helicam", track.total_len)
    if target_count is not None:
        k_cams = max(2, int(target_count))
    elif spacing is not None:
        k_cams = max(2, int(round(track.total_len / max(150.0, float(spacing)))))
    else:
        k_cams = max(2, int(defs["target_count"]))
    k_cams = min(k_cams, max(2, n // 8))

    boundaries: list[int] = []
    search_rad = max(2, min(n // (3 * k_cams), int(round(60.0 / track.wp_step_m))))
    for idx in range(k_cams):
        base_w = int(round((idx / k_cams) * n)) % n
        best_w = base_w
        best_clr = -1e9
        for off in range(-search_rad, search_rad + 1):
            w = (base_w + off) % n
            clr = compute_nonlocal_clearance(track.pts[w], w, track, local_arc_guard=35.0)
            pen = 0.0 if not track.is_hairpin[w] else -50.0
            if clr + pen > best_clr:
                best_clr = clr + pen
                best_w = w
        boundaries.append(best_w)

    boundaries = sorted(set(boundaries))
    if len(boundaries) < 2:
        boundaries = [0, n // 2]

    placed: list[PlacedCam] = []
    for idx, swp in enumerate(boundaries):
        ewp = boundaries[(idx + 1) % len(boundaries)]
        span_wps = (ewp - swp) % n
        mid_wps = np.array([(swp + k) % n for k in range(max(1, span_wps))], dtype=np.int32)
        mean_k = float(np.mean(track.kappa[mid_wps]))
        side = (-1 if mean_k > 0.0 else 1) if abs(mean_k) > 0.002 else (1 if idx % 2 == 0 else -1)
        placed.append(
            _build_helicam_pass(
                track,
                geom,
                swp,
                ewp,
                name=f"HELI{target_group}_{idx + 1:03d}",
                target_group=target_group,
                altitude=altitude,
                lateral_offset=lateral_offset,
                side=side,
                auto_zoom=auto_zoom,
                path_move_mode=path_move_mode,
            )
        )
    return _finalize_activation_layout(track, placed)


def _blend_tv_helicam(
    track: AIWTrack,
    geom: rf2_gmt.SpatialTrackGeometry,
    tv_placed: list[PlacedCam],
    *,
    target_group: int,
    helicam_ratio: float = 0.30,
    altitude: float = 35.0,
    lateral_offset: float = 24.0,
    auto_zoom: bool = True,
    path_move_mode: str = "chase",
) -> list[PlacedCam]:
    """Merge selected sweeping non-hairpin TV camera runs into prolonged Helicam aerial passes."""
    m = len(tv_placed)
    if m < 3 or helicam_ratio <= 0.0:
        return tv_placed

    n = len(track.pts)
    wstep = track.wp_step_m
    target_m = float(track.total_len) * float(np.clip(helicam_ratio, 0.1, 0.7))
    min_run_m = min(260.0, track.total_len * 0.20)

    candidates: list[tuple[float, int, int]] = []
    for run_len in (3, 2):
        if m <= run_len:
            continue
        for i in range(0, m - run_len + 1):
            sub = tv_placed[i : i + run_len]
            swp = sub[0].seg_start_wp
            ewp = tv_placed[(i + run_len) % m].seg_start_wp
            span_wps = (ewp - swp) % n
            if span_wps <= 4:
                swp = sub[0].act_wp
                ewp = tv_placed[(i + run_len) % m].act_wp
                span_wps = (ewp - swp) % n
            if span_wps <= 4:
                continue
            span_m = float(span_wps * wstep)
            if span_m < min_run_m:
                continue
            hp_cnt = sum(1 for c in sub if c.is_hairpin)
            vil_cnt = sum(1 for c in sub if c.is_village)
            fp_cnt = sum(1 for c in sub if c.tier == "flightpath")
            # Prefer sweeping scenic runs without village buildings; lightly avoid WP 0 pit-straight if i == 0
            score = span_m - hp_cnt * 180.0 - vil_cnt * 120.0 - fp_cnt * 40.0 - (60.0 if i == 0 else 0.0)
            candidates.append((score, i, i + run_len))

    candidates.sort(reverse=True)
    covered_idxs: set[int] = set()
    chosen_runs: list[tuple[int, int]] = []
    covered_m = 0.0
    for _sc, a, b in candidates:
        idxs = set(range(a, b))
        # Leave at least 1 gap between separate Helicam runs so TV cranes frame transitions
        guard_idxs = set(range(max(0, a - 1), min(m, b + 1)))
        if guard_idxs & covered_idxs:
            continue
        swp = tv_placed[a].seg_start_wp
        ewp = tv_placed[b % m].seg_start_wp
        if ((ewp - swp) % n) <= 4:
            swp = tv_placed[a].act_wp
            ewp = tv_placed[b % m].act_wp
        span_m = float(((ewp - swp) % n) * wstep)
        chosen_runs.append((a, b))
        covered_idxs |= idxs
        covered_m += span_m
        if covered_m >= target_m:
            break

    if not chosen_runs:
        return tv_placed

    run_by_start = {a: b for a, b in chosen_runs}
    out: list[PlacedCam] = []
    heli_idx = 1
    i = 0
    while i < m:
        if i in run_by_start:
            b = run_by_start[i]
            swp = tv_placed[i].seg_start_wp
            ewp = tv_placed[b % m].seg_start_wp
            if ((ewp - swp) % n) <= 4:
                swp = tv_placed[i].act_wp
                ewp = tv_placed[b % m].act_wp
            span_wps = (ewp - swp) % n
            mid_wps = np.array([(swp + k) % n for k in range(max(1, span_wps))], dtype=np.int32)
            mean_k = float(np.mean(track.kappa[mid_wps]))
            side = (-1 if mean_k > 0.0 else 1) if abs(mean_k) > 0.002 else (1 if heli_idx % 2 == 1 else -1)
            out.append(
                _build_helicam_pass(
                    track,
                    geom,
                    swp,
                    ewp,
                    name=f"HELI{target_group}_{heli_idx:03d}",
                    target_group=target_group,
                    altitude=altitude,
                    lateral_offset=lateral_offset,
                    side=side,
                    auto_zoom=auto_zoom,
                    path_move_mode=path_move_mode,
                )
            )
            heli_idx += 1
            i = b
        else:
            out.append(tv_placed[i])
            i += 1
    return _finalize_activation_layout(track, out)


def generate_preset_group(
    track: AIWTrack,
    geom: rf2_gmt.SpatialTrackGeometry,
    ref_world_pos: np.ndarray,
    village_mask: np.ndarray,
    *,
    preset: str = "spectator",
    target_group: int = 2,
    target_count: int | None = None,
    spacing: float | None = None,
    eye_height: float | None = None,
    static_ratio: float | None = None,
    auto_zoom_ratio: float | None = None,
    flightpath_ratio: float | None = None,
    flightpath_style: str | None = None,
    helicam_ratio: float | None = None,
    heli_altitude: float | None = None,
    heli_offset: float | None = None,
    heli_auto_zoom: bool | None = None,
    path_move_mode: str | None = None,
    clip_far: float | None = None,
    cand_cache_dir: Path | None = None,
    overrides: dict | None = None,
    progress_cb: Callable[[str, float], None] | None = None,
) -> tuple[list[PlacedCam], dict]:
    """Generate a full-lap camera group using one of spectator, tv, helicam, or tv_helicam presets."""
    defs = get_preset_defaults(preset, track.total_len)
    pkey = defs["preset"]
    eff_eye = float(eye_height if eye_height is not None else defs["eye_height"])
    eff_static = float(static_ratio if static_ratio is not None else defs["static_ratio"])
    eff_zoom = float(auto_zoom_ratio if auto_zoom_ratio is not None else defs["auto_zoom_ratio"])
    eff_fp_r = float(flightpath_ratio if flightpath_ratio is not None else defs["flightpath_ratio"])
    eff_fp_style = str(flightpath_style if flightpath_style is not None else defs["flightpath_style"])
    eff_heli_r = float(helicam_ratio if helicam_ratio is not None else defs["helicam_ratio"])
    eff_heli_alt = float(heli_altitude if heli_altitude is not None else defs["heli_altitude"])
    eff_heli_off = float(heli_offset if heli_offset is not None else defs["heli_offset"])
    eff_heli_zoom = bool(defs["heli_auto_zoom"] if heli_auto_zoom is None else heli_auto_zoom)
    eff_path_mode = str(path_move_mode if path_move_mode is not None else defs.get("path_move_mode", "chase")).lower()
    if eff_path_mode not in ("chase", "fixed_mps"):
        eff_path_mode = "chase"
    eff_clip_far = validate_clip_far(clip_far) if clip_far is not None else None
    eff_spacing = float(spacing if spacing is not None else defs["spacing"])
    eff_count = (
        max(2 if pkey == "helicam" else 4, int(target_count))
        if target_count is not None
        else compute_target_count(track.total_len, None, eff_spacing)
    )
    if pkey == "helicam" and target_count is None:
        eff_count = max(2, int(round(track.total_len / max(150.0, eff_spacing))))

    if pkey == "helicam":
        placed = generate_helicam_group(
            track,
            geom,
            target_group=target_group,
            target_count=eff_count,
            spacing=eff_spacing,
            altitude=eff_heli_alt,
            lateral_offset=eff_heli_off,
            auto_zoom=eff_heli_zoom,
            path_move_mode=eff_path_mode,
        )
    else:
        cand_family = "tv" if pkey in ("tv", "tv_helicam") else "spectator"
        cache_file = (
            cand_cache_dir / f"cands_v4_{cand_family}_{int(round(eff_eye * 10))}.json"
            if cand_cache_dir is not None
            else None
        )
        if cache_file is not None and cache_file.exists():
            if progress_cb is not None:
                progress_cb("Loading cached LOS candidates...", 0.75)
            cands = load_candidates_cache(cache_file)
        else:
            cands = generate_candidates(
                track,
                geom,
                ref_world_pos,
                village_mask,
                eye_height=eff_eye,
                preset=pkey,
                progress_cb=progress_cb,
            )
            if cache_file is not None:
                save_candidates_cache(cache_file, cands)

        if progress_cb is not None:
            progress_cb("Solving lap camera coverage...", 0.88)

        chain = solve_lap_coverage(
            track,
            cands,
            target_count=eff_count,
            straight_boost=float(defs.get("straight_boost", 1.0)),
            open_boost=(1.35 if pkey == "spectator" else 1.0),
            village_mask=village_mask,
        )
        placed = build_placed_cameras(
            track,
            geom,
            chain,
            village_mask,
            target_group=target_group,
            preset=pkey,
            eye_height=eff_eye,
            static_ratio=eff_static,
            auto_zoom_ratio=eff_zoom,
            flightpath_ratio=eff_fp_r,
            flightpath_style=eff_fp_style,
            path_move_mode=eff_path_mode,
            overrides=overrides,
        )
        if pkey == "tv_helicam":
            placed = _blend_tv_helicam(
                track,
                geom,
                placed,
                target_group=target_group,
                helicam_ratio=eff_heli_r,
                altitude=eff_heli_alt,
                lateral_offset=eff_heli_off,
                auto_zoom=eff_heli_zoom,
                path_move_mode=eff_path_mode,
            )

    if eff_clip_far is not None:
        for cam in placed:
            cam.clip_far = eff_clip_far

    params_used = {
        "preset": pkey,
        "target_count": eff_count,
        "spacing": round(float(track.total_len) / max(1, len(placed)), 1),
        "eye_height": eff_eye,
        "static_ratio": eff_static,
        "auto_zoom_ratio": eff_zoom,
        "flightpath_ratio": eff_fp_r,
        "flightpath_style": eff_fp_style,
        "helicam_ratio": eff_heli_r,
        "heli_altitude": eff_heli_alt,
        "heli_offset": eff_heli_off,
        "heli_auto_zoom": eff_heli_zoom,
        "path_move_mode": eff_path_mode,
        "clip_far": eff_clip_far,
    }
    return placed, params_used


def _solve_sector_dp(
    track: AIWTrack,
    candidates: list[CandidateCam],
    start_wp: int,
    span_wps: int,
    target_count: int,
    *,
    straight_boost: float = 1.0,
    open_boost: float = 1.0,
    village_mask: np.ndarray | None = None,
) -> list[tuple[CandidateCam, int, int, int]]:
    """Solve sequential camera coverage inside a linear sub-sector [start_wp .. start_wp + span_wps]."""
    n = len(track.pts)
    wstep = track.wp_step_m
    span_m = max(wstep, span_wps * wstep)
    k_tgt = max(1, min(span_wps, int(target_count)))
    ideal_default_wps = max(2.0, span_wps / k_tgt)
    min_seg_wps = max(2, min(span_wps, int(round(max(14.0, (span_m / k_tgt) * 0.30) / wstep))))
    max_seg_wps = max(min_seg_wps + 2, span_wps)
    is_straight = _compute_straight_mask(track) if straight_boost > 1.05 else None
    if open_boost > 1.05:
        open_mask = (~track.is_hairpin) & (np.abs(track.kappa) < 0.010)
        if village_mask is not None:
            open_mask = open_mask & (~village_mask)
    else:
        open_mask = None

    act_at: list[list[tuple[CandidateCam, int, int]]] = [[] for _ in range(span_wps + 1)]
    for c in candidates:
        cw = (c.wp_idx - start_wp) % n
        if cw > span_wps + max(4, int(round(40.0 / wstep))):
            continue
        vb = min(span_wps, cw + c.vis_end_rel)
        for r in c.valid_act_rels:
            u = cw + r
            if 0 <= u < span_wps and cw >= u and vb >= u + 1:
                act_at[u].append((c, min(cw, span_wps - 1), vb))

    # Fallback seeding at u=0 if no candidate had an exact activation WP on start_wp
    if not act_at[0]:
        local_cands = []
        for c in candidates:
            cw = (c.wp_idx - start_wp) % n
            if 0 < cw <= span_wps:
                local_cands.append((abs(cw - ideal_default_wps * 0.5), c, min(cw, span_wps - 1)))
        local_cands.sort(key=lambda x: x[0])
        for _d, c, cw in local_cands[:4]:
            vb = min(span_wps, max(1, cw + max(2, c.vis_end_rel)))
            act_at[0].append((c, cw, vb))

    INF = 1e18
    dp = [INF] * (span_wps + 1)
    parent: list[tuple[int, CandidateCam, int, int] | None] = [None] * (span_wps + 1)
    dp[0] = 0.0

    for u in range(span_wps):
        if dp[u] >= INF * 0.5 or not act_at[u]:
            continue
        wi_u = (start_wp + u) % n
        if track.is_hairpin[wi_u]:
            ideal_wps = max(2.0, ideal_default_wps * 0.65)
        elif is_straight is not None and is_straight[wi_u]:
            ideal_wps = max(2.0, ideal_default_wps * straight_boost)
        elif open_mask is not None and open_mask[wi_u]:
            ideal_wps = max(2.0, ideal_default_wps * open_boost)
        else:
            ideal_wps = ideal_default_wps

        act_at[u].sort(key=lambda x: x[0].score, reverse=True)
        for c, cw, vb in act_at[u][:8]:
            lo_v = min(span_wps, u + min_seg_wps)
            hi_v = min(span_wps, max(lo_v, vb), u + max_seg_wps)
            base_cost = dp[u] + 6.0 - c.score * 1.4
            for v in range(lo_v, hi_v + 1):
                if v != span_wps and not act_at[v]:
                    continue
                len_pen = ((float(v - u) - ideal_wps) / ideal_wps) ** 2 * 4.0
                tot = base_cost + len_pen
                if tot < dp[v]:
                    dp[v] = tot
                    parent[v] = (u, c, cw, v)
            if hi_v < span_wps:
                for v in range(hi_v + 1, span_wps + 1):
                    if v != span_wps and not act_at[v]:
                        continue
                    gap_pen = 25.0 + (v - hi_v) * 6.0
                    tot = base_cost + gap_pen
                    if tot < dp[v]:
                        dp[v] = tot
                        parent[v] = (u, c, cw, v)
                    break

    if dp[span_wps] < INF * 0.5:
        chain: list[tuple[CandidateCam, int, int, int]] = []
        cur = span_wps
        while cur > 0:
            p = parent[cur]
            assert p is not None
            u, c, _cw, v = p
            seg_start_wp = (start_wp + u) % n
            seg_end_wp = (start_wp + v) % n
            chain.append((c, _wp_midpoint(track, seg_start_wp, seg_end_wp), seg_start_wp, seg_end_wp))
            cur = u
        chain.reverse()
        return chain

    # Resilient evenly-spaced fallback if the sector has sparse/occluded candidates
    in_sec = [c for c in candidates if ((c.wp_idx - start_wp) % n) <= span_wps]
    pool = in_sec or candidates
    out_fb: list[tuple[CandidateCam, int, int, int]] = []
    for idx in range(k_tgt):
        u = int(round((idx / k_tgt) * span_wps))
        v = int(round(((idx + 1) / k_tgt) * span_wps)) if idx + 1 < k_tgt else span_wps
        v = max(u + 1, min(span_wps, v))
        tgt_wp = (start_wp + (u + v) // 2) % n
        best_c = min(pool, key=lambda c: (abs(((c.wp_idx - tgt_wp + n // 2) % n) - n // 2), -c.score))
        seg_start_wp = (start_wp + u) % n
        seg_end_wp = (start_wp + v) % n
        out_fb.append((best_c, _wp_midpoint(track, seg_start_wp, seg_end_wp), seg_start_wp, seg_end_wp))
    return out_fb


def regenerate_selected_sectors(
    track: AIWTrack,
    geom: rf2_gmt.SpatialTrackGeometry,
    existing_cams: list[PlacedCam],
    selected_names: set[str],
    ref_world_pos: np.ndarray,
    village_mask: np.ndarray,
    *,
    preset: str = "spectator",
    target_group: int = 2,
    target_count: int | None = None,
    spacing: float | None = None,
    eye_height: float | None = None,
    static_ratio: float | None = None,
    auto_zoom_ratio: float | None = None,
    flightpath_ratio: float | None = None,
    flightpath_style: str | None = None,
    helicam_ratio: float | None = None,
    heli_altitude: float | None = None,
    heli_offset: float | None = None,
    heli_auto_zoom: bool | None = None,
    path_move_mode: str | None = None,
    clip_far: float | None = None,
    cand_cache_dir: Path | None = None,
    progress_cb: Callable[[str, float], None] | None = None,
) -> tuple[list[PlacedCam], list[str], dict]:
    """Regenerate only the lap sector(s) spanned by selected_names, keeping unselected cameras intact."""
    ordered = sorted(existing_cams, key=lambda c: c.act_wp)
    sel_ordered = [c for c in ordered if c.name in selected_names]
    if not ordered or not sel_ordered or len(sel_ordered) >= len(ordered):
        placed, p_used = generate_preset_group(
            track,
            geom,
            ref_world_pos,
            village_mask,
            preset=preset,
            target_group=target_group,
            target_count=target_count,
            spacing=spacing,
            eye_height=eye_height,
            static_ratio=static_ratio,
            auto_zoom_ratio=auto_zoom_ratio,
            flightpath_ratio=flightpath_ratio,
            flightpath_style=flightpath_style,
            helicam_ratio=helicam_ratio,
            heli_altitude=heli_altitude,
            heli_offset=heli_offset,
            heli_auto_zoom=heli_auto_zoom,
            path_move_mode=path_move_mode,
            clip_far=clip_far,
            cand_cache_dir=cand_cache_dir,
            progress_cb=progress_cb,
        )
        return placed, [c.name for c in placed], p_used

    n = len(track.pts)
    m = len(ordered)
    defs = get_preset_defaults(preset, track.total_len)
    pkey = defs["preset"]
    eff_eye = float(eye_height if eye_height is not None else defs["eye_height"])
    eff_static = float(static_ratio if static_ratio is not None else defs["static_ratio"])
    eff_zoom = float(auto_zoom_ratio if auto_zoom_ratio is not None else defs["auto_zoom_ratio"])
    eff_fp_r = float(flightpath_ratio if flightpath_ratio is not None else defs["flightpath_ratio"])
    eff_fp_style = str(flightpath_style if flightpath_style is not None else defs["flightpath_style"])
    eff_heli_r = float(helicam_ratio if helicam_ratio is not None else defs["helicam_ratio"])
    eff_heli_alt = float(heli_altitude if heli_altitude is not None else defs["heli_altitude"])
    eff_heli_off = float(heli_offset if heli_offset is not None else defs["heli_offset"])
    eff_heli_zoom = bool(defs["heli_auto_zoom"] if heli_auto_zoom is None else heli_auto_zoom)
    eff_path_mode = str(path_move_mode if path_move_mode is not None else defs.get("path_move_mode", "chase")).lower()
    eff_clip_far = validate_clip_far(clip_far) if clip_far is not None else None
    if eff_path_mode not in ("chase", "fixed_mps"):
        eff_path_mode = "chase"
    eff_spacing = float(spacing if spacing is not None else defs["spacing"])

    # Find first unselected camera and rotate so contiguous wrap-around selections merge cleanly
    first_unsel = next(i for i, c in enumerate(ordered) if c.name not in selected_names)
    rot_cams = ordered[first_unsel:] + ordered[:first_unsel]

    kept_cams: list[PlacedCam] = []
    runs: list[tuple[int, int]] = []
    i = 0
    while i < m:
        c = rot_cams[i]
        if c.name not in selected_names:
            kept_cams.append(c)
            i += 1
            continue
        j = i
        while j < m and rot_cams[j].name in selected_names:
            j += 1
        swp = rot_cams[i].seg_start_wp
        next_c = rot_cams[j % m]
        ewp = next_c.seg_start_wp
        if ((ewp - swp) % n) < 2:
            swp = rot_cams[i].act_wp
            ewp = next_c.act_wp
        runs.append((swp, ewp))
        i = j

    cands: list[CandidateCam] = []
    if pkey != "helicam":
        cand_family = "tv" if pkey in ("tv", "tv_helicam") else "spectator"
        cache_file = (
            cand_cache_dir / f"cands_v4_{cand_family}_{int(round(eff_eye * 10))}.json"
            if cand_cache_dir is not None
            else None
        )
        if cache_file is not None and cache_file.exists():
            if progress_cb is not None:
                progress_cb("Loading cached LOS candidates...", 0.75)
            cands = load_candidates_cache(cache_file)
        else:
            cands = generate_candidates(
                track,
                geom,
                ref_world_pos,
                village_mask,
                eye_height=eff_eye,
                preset=pkey,
                progress_cb=progress_cb,
            )
            if cache_file is not None:
                save_candidates_cache(cache_file, cands)

    used_names = {c.name for c in kept_cams}
    counters: dict[str, int] = {}

    def _unique_name(raw_name: str) -> str:
        prefix = re.sub(r"_\d+$", "", raw_name)
        idx = counters.get(prefix, 1)
        while True:
            cand_n = f"{prefix}_{idx:03d}"
            idx += 1
            if cand_n not in used_names:
                counters[prefix] = idx
                used_names.add(cand_n)
                return cand_n

    new_sector_cams: list[PlacedCam] = []
    total_run_m = sum(max(track.wp_step_m, float(((ewp - swp) % n) * track.wp_step_m)) for swp, ewp in runs)
    for r_idx, (swp, ewp) in enumerate(runs):
        span_wps = (ewp - swp) % n
        if span_wps < 2:
            span_wps = max(6, int(round(40.0 / track.wp_step_m)))
        run_m = float(span_wps * track.wp_step_m)
        if target_count is not None:
            k_run = max(1, int(round(int(target_count) * (run_m / max(1.0, total_run_m)))))
        elif pkey == "helicam":
            k_run = max(1, int(round(run_m / max(150.0, eff_spacing))))
        else:
            k_run = max(1, int(round(run_m / max(40.0, eff_spacing))))

        if pkey == "helicam":
            for h_i in range(k_run):
                h_s = (swp + int(round((h_i / k_run) * span_wps))) % n
                h_e = (swp + int(round(((h_i + 1) / k_run) * span_wps))) % n if h_i + 1 < k_run else ewp
                mid_wps = np.array([(h_s + k) % n for k in range(max(1, (h_e - h_s) % n))], dtype=np.int32)
                mean_k = float(np.mean(track.kappa[mid_wps]))
                side = (-1 if mean_k > 0.0 else 1) if abs(mean_k) > 0.002 else (1 if (r_idx + h_i) % 2 == 0 else -1)
                hc = _build_helicam_pass(
                    track,
                    geom,
                    h_s,
                    h_e,
                    name=_unique_name(f"HELI{target_group}_001"),
                    target_group=target_group,
                    altitude=eff_heli_alt,
                    lateral_offset=eff_heli_off,
                    side=side,
                    auto_zoom=eff_heli_zoom,
                    path_move_mode=eff_path_mode,
                )
                new_sector_cams.append(hc)
        else:
            sec_chain = _solve_sector_dp(
                track,
                cands,
                swp,
                span_wps,
                k_run,
                straight_boost=float(defs.get("straight_boost", 1.0)),
                open_boost=(1.35 if pkey == "spectator" else 1.0),
                village_mask=village_mask,
            )
            sec_placed = build_placed_cameras(
                track,
                geom,
                sec_chain,
                village_mask,
                target_group=target_group,
                preset=pkey,
                eye_height=eff_eye,
                static_ratio=eff_static if len(sec_chain) >= 4 else 0.0,
                auto_zoom_ratio=eff_zoom,
                flightpath_ratio=eff_fp_r if len(sec_chain) >= 4 else 0.0,
                flightpath_style=eff_fp_style,
                path_move_mode=eff_path_mode,
            )
            if pkey == "tv_helicam" and len(sec_placed) >= 2 and eff_heli_r > 0.0:
                mid_wps = np.array([(swp + k) % n for k in range(max(1, span_wps))], dtype=np.int32)
                mean_k = float(np.mean(track.kappa[mid_wps]))
                side = (-1 if mean_k > 0.0 else 1) if abs(mean_k) > 0.002 else 1
                sec_placed = [
                    _build_helicam_pass(
                        track,
                        geom,
                        swp,
                        ewp,
                        name=_unique_name(f"HELI{target_group}_001"),
                        target_group=target_group,
                        altitude=eff_heli_alt,
                        lateral_offset=eff_heli_off,
                        side=side,
                        auto_zoom=eff_heli_zoom,
                        path_move_mode=eff_path_mode,
                    )
                ]
            for sc in sec_placed:
                sc.name = _unique_name(sc.name)
                new_sector_cams.append(sc)

    new_names = [c.name for c in new_sector_cams]
    if eff_clip_far is not None:
        for cam in new_sector_cams:
            cam.clip_far = eff_clip_far
    merged = kept_cams + new_sector_cams
    merged.sort(key=lambda c: c.act_wp)
    _finalize_activation_layout(track, merged)

    params_used = {
        "preset": pkey,
        "target_count": len(new_sector_cams),
        "spacing": round(total_run_m / max(1, len(new_sector_cams)), 1),
        "eye_height": eff_eye,
        "static_ratio": eff_static,
        "auto_zoom_ratio": eff_zoom,
        "flightpath_ratio": eff_fp_r,
        "flightpath_style": eff_fp_style,
        "helicam_ratio": eff_heli_r,
        "heli_altitude": eff_heli_alt,
        "heli_offset": eff_heli_off,
        "heli_auto_zoom": eff_heli_zoom,
        "path_move_mode": eff_path_mode,
        "clip_far": eff_clip_far,
    }
    return merged, new_names, params_used


def format_cam_block(cam: PlacedCam) -> str:
    """Format a PlacedCam into an rFactor 2 .CAM text block with negated world coordinates & optional MovementPath."""
    p_cam = -cam.pos
    pitch, yaw, roll = compute_rf2_orientation(cam.pos, cam.aim)
    clip_near = validate_clip_near(
        cam.clip_near if cam.clip_near > 0 else default_clip_near(cam.cam_type, cam.flags1, cam.tier, cam.dy_road)
    )
    clip_far = validate_clip_far(
        cam.clip_far if cam.clip_far > 0 else default_clip_far(cam.cam_type, cam.flags1, cam.tier, cam.dy_road)
    )
    if clip_far <= clip_near:
        raise ValueError("Camera far clipping distance must be greater than its near clipping distance.")
    lines = [
        f"{cam.cam_type}={cam.name}",
        "{",
        f"  Fov=({cam.fov_min:.6f}, {cam.fov_max:.6f})",
        "  Clear=FALSE",
        "  Color=(0, 0, 0)",
    ]
    if cam.cam_type == "TrackingCam":
        long_range = bool((cam.flags1 & 1) or cam.tier == "helicam" or cam.dy_road > 12.0)
        lines.extend(
            [
                f"  ClipPlanes=({clip_near:.6f}, {clip_far:.6f})",
                "  LODMultiplier=(8.000000)" if long_range else "  LODMultiplier=(6.000000)",
            ]
        )
    else:
        lines.extend(
            [
                f"  ClipPlanes=({clip_near:.6f}, {clip_far:.6f})",
                "  LODMultiplier=(3.000000)",
            ]
        )
    has_path = cam.cam_type == "TrackingCam" and len(cam.control_points) >= 2 and cam.movement_rate > 0.0
    lines.extend(
        [
            "  Size=(1.000000, 1.000000)",
            "  Center=(0.500000, 0.500000)",
            "  MipmapLODBias=(0.000000)",
            f"  Flags1=({cam.flags1})",
            "  Flags2=(0)",
        ]
    )
    if not has_path:
        lines.append("  ValidPaths=(0)")
    lines.extend(
        [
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
        ]
    )
    for point in activation_points_for_cam(cam):
        p_act = -point.pos
        lines.extend(
            [
                f"  ActivationLocation=({p_act[0]:.6f}, {p_act[1]:.6f}, {p_act[2]:.6f})",
                f"  ActivationRadius=({point.radius:.6f})",
            ]
        )
    lines.extend(
        [
            f"  ListenerVol=({1.4 if cam.cam_type == 'StaticCam' else 1.2:.6f})",
            "  RainVol=(1.000000)",
            f"  Groups={int(cam.groups_mask)}",
        ]
    )
    if cam.cam_type == "TrackingCam":
        lines.extend(
            [
                f"  TrackingRate=({cam.tracking_rate:.6f})",
                "  PositionOffset=(0.000000, 0.000000, 0.000000)",
                f"  MovementRate=({cam.movement_rate:.6f})" if has_path else "  MovementRate=(0.000000)",
                f"  MinimumFOV=({cam.min_fov:.6f})",
                f"  MaximumZoomFactor=({cam.max_zoom_factor:.6f})",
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
    kept_meta: list[tuple[str, str]] = []
    remapped_count = 0

    for ctype, cname, full in blocks:
        if cname in new_names and ctype != "LocalCam":
            continue
        gm = re.search(r"Groups=(\d+)", full)
        gv = int(gm.group(1)) if gm else 1
        if ctype != "LocalCam" and (gv & target_bit):
            if remap_g15_to_g1 and target_group != 1 and gv == 15:
                new_gv = gv & ~target_bit
                full = re.sub(r"Groups=15\b", f"Groups={new_gv if target_group != 2 else 1}", full)
                remapped_count += 1
            else:
                remaining_gv = gv & ~target_bit
                if remaining_gv == 0:
                    continue
                full = re.sub(r"Groups=\d+\b", f"Groups={remaining_gv}", full, count=1)
        kept_blocks.append(full.strip())
        kept_meta.append((ctype, cname))

    out_cam_path.parent.mkdir(parents=True, exist_ok=True)
    new_texts = [format_cam_block(c) for c in new_cams]
    all_text = header.rstrip() + "\n" + "\n".join(kept_blocks + new_texts) + "\n"

    if all_text.count("{") != all_text.count("}"):
        raise ValueError("Brace mismatch in generated .cam output!")

    tracking_total = 0
    static_total = 0
    first_ignored_name: str | None = None
    for ctype, cname in kept_meta + [(c.cam_type, c.name) for c in new_cams]:
        if ctype == "TrackingCam":
            tracking_total += 1
            if tracking_total > RF2_MAX_TRACKING_CAMS and first_ignored_name is None:
                first_ignored_name = cname
        elif ctype == "StaticCam":
            static_total += 1

    out_cam_path.write_text(all_text, encoding="latin-1")
    print(
        f"[rf2_cam_gen] Wrote {out_cam_path} | preserved={len(kept_blocks)} "
        f"(remapped_g15={remapped_count}) | group{target_group}={len(new_texts)} | "
        f"tracking_total={tracking_total}/{RF2_MAX_TRACKING_CAMS} | static_total={static_total}",
        flush=True,
    )
    if tracking_total > RF2_MAX_TRACKING_CAMS:
        excess = tracking_total - RF2_MAX_TRACKING_CAMS
        print(
            f"[rf2_cam_gen] WARNING: total TrackingCam count ({tracking_total}) exceeds rFactor 2's "
            f"{RF2_MAX_TRACKING_CAMS} limit by {excess}; cameras from {first_ignored_name} onward "
            f"will be silently ignored at runtime!",
            flush=True,
        )
    return backup_written


def audit_cam_group(
    cam_path: Path,
    track: AIWTrack,
    group_bit: int,
    geom: rf2_gmt.SpatialTrackGeometry | None = None,
) -> dict:
    """Simulate nearest-activation-point handoffs on 3 AIW lines and report diagnostics."""
    _, blocks = parse_existing_cam_blocks(cam_path)
    group_mask = 1 << (group_bit - 1)
    cams: list[dict] = []
    file_tracking_total = 0
    file_static_total = 0
    ignored_in_group: list[str] = []

    for ctype, cname, body in blocks:
        if ctype == "LocalCam":
            continue
        if ctype == "TrackingCam":
            file_tracking_total += 1
        elif ctype == "StaticCam":
            file_static_total += 1
        gm = re.search(r"Groups=(\d+)", body)
        gv = int(gm.group(1)) if gm else 0
        if not (gv & group_mask):
            continue
        if ctype == "TrackingCam" and file_tracking_total > RF2_MAX_TRACKING_CAMS:
            ignored_in_group.append(cname)
        pm = re.search(r"Position=\(([^)]+)\)", body)
        f1m = re.search(r"Flags1=\((\d+)\)", body)
        fovm = re.search(r"Fov=\(([^)]+)\)", body)
        if not pm:
            continue
        pos = -np.array([float(x) for x in pm.group(1).split(",")])
        acts = [-np.array([float(x) for x in m.split(",")]) for m in re.findall(r"ActivationLocation=\(([^)]+)\)", body)]
        rads = [float(x) for x in re.findall(r"ActivationRadius=\(([^)]+)\)", body)]
        if not acts:
            continue
        points = [
            (
                act_p,
                rads[idx] if idx < len(rads) else 14.0,
                int(np.argmin(np.sum((track.pts - act_p[None, :]) ** 2, axis=1))),
            )
            for idx, act_p in enumerate(acts)
        ]
        f1 = int(f1m.group(1)) if f1m else 0
        fov = [float(x) for x in fovm.group(1).split(",")] if fovm else [35.0, 35.0]
        has_path = "MovementPath" in body and "ControlPoint=" in body
        cams.append(
            {
                "type": ctype,
                "name": cname,
                "groups": gv,
                "pos": pos,
                "acts": points,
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

    activation_order: list[tuple[float, int, int, int]] = []
    for cam_idx, cam in enumerate(cams):
        for point_idx, (_act_p, _rad, wp_idx) in enumerate(cam["acts"]):
            activation_order.append((float(track.s[wp_idx]), cam_idx, point_idx, wp_idx))
    activation_order.sort()
    activation_s = np.asarray([entry[0] for entry in activation_order], dtype=np.float64)
    if len(activation_order):
        route_delta = np.abs(track.s[:, None] - activation_s[None, :])
        nearest_anchor = np.argmin(np.minimum(route_delta, track.total_len - route_delta), axis=1)
        anchor_camera_idx = np.asarray([entry[1] for entry in activation_order], dtype=np.int32)

    disconnected_hits = 0
    disconnected_names: list[str] = []
    all_points = [
        (cam_idx, act_p, rad, wp_idx, point_idx)
        for cam_idx, cam in enumerate(cams)
        for point_idx, (act_p, rad, wp_idx) in enumerate(cam["acts"])
    ]
    radius_warnings: list[dict] = []
    for cam_idx, act_p, radius, wp_idx, point_idx in all_points:
        # Keep sphere intersections diagnostic; camera ownership is route-nearest, not radius-based.
        sphere_hits = np.linalg.norm(track.pts - act_p[None, :], axis=1) <= radius
        hit_indices = np.where(sphere_hits)[0]
        if len(hit_indices):
            runs = int(np.sum(np.diff(hit_indices) > 1)) + 1
            if runs > 1 and hit_indices[0] == 0 and hit_indices[-1] == n - 1:
                runs -= 1
            if runs > 1:
                disconnected_hits += 1
                disconnected_names.append(f"{cams[cam_idx]['name']}[{point_idx + 1}]")

        peer_distances = [
            float(np.linalg.norm(other_pos - act_p))
            for other_idx, other_pos, _other_rad, _other_wp, _other_point_idx in all_points
            if other_idx != cam_idx
        ]
        d_peer = min(peer_distances) if peer_distances else 999.0
        d_other = compute_nonlocal_clearance(act_p, wp_idx, track, local_arc_guard=35.0)
        r_min = float(
            min(max(track.width[wp_idx, 2], track.width[wp_idx, 3]), max(track.width[wp_idx, 0], track.width[wp_idx, 1]) + 2.5)
        ) + 2.5
        safe_radius = max(r_min, min(14.0, d_other - 4.0, 0.5 * d_peer - 3.0))
        if radius > safe_radius + 1e-3:
            radius_warnings.append(
                {
                    "camera": cams[cam_idx]["name"],
                    "point": point_idx + 1,
                    "radius_m": round(float(radius), 2),
                    "safe_radius_m": round(float(safe_radius), 2),
                }
            )

    overlap_wps = 0
    line_stats: dict[str, dict] = {}
    for lname, traj in lines.items():
        sphere_counts = np.zeros(n, dtype=np.int32)
        for _cam_idx, act_p, radius, _wp_idx, _point_idx in all_points:
            sphere_counts += (np.linalg.norm(traj - act_p[None, :], axis=1) <= radius).astype(np.int32)

        ov = int(np.sum(sphere_counts > 1))
        if lname == "center":
            overlap_wps = ov

        seq: list[int] = []
        for wi in range(n):
            rc = int(nearest_anchor[wi]) if len(activation_order) else -1
            if rc >= 0 and (not seq or seq[-1] != rc):
                seq.append(rc)

        expected_cameras = {entry[1] for entry in activation_order}
        triggered_cameras = {int(anchor_camera_idx[rank]) for rank in seq}
        missed = len(expected_cameras - triggered_cameras)
        mono_viol = 0
        if len(activation_order) > 0:
            for a, b in zip(seq, seq[1:]):
                if b != (a + 1) % len(activation_order):
                    mono_viol += 1
            if len(seq) >= 2 and seq[0] not in (seq[-1], (seq[-1] + 1) % len(activation_order)):
                mono_viol += 1
        line_stats[lname] = {
            "triggered": len(triggered_cameras),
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
            for act_p, _rad, _wp_idx in c["acts"]:
                tgt = (act_p + np.array([0.0, 0.90, 0.0])).astype(np.float32)[None, :]
                if not bool(geom.batch_los_visible(c["pos"].astype(np.float32), tgt)[0]):
                    occluded_acts += 1

    swap_anchors = [
        {
            "cam_idx": cam_idx,
            "camera": cams[cam_idx]["name"],
            "point_idx": point_idx,
            "pos": act_p,
            "radius": radius,
            "wp_idx": wp_idx,
        }
        for cam_idx, act_p, radius, wp_idx, point_idx in all_points
    ]
    swap_risk = analyze_activation_swap_risks(track, swap_anchors)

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
        "activation_radius_warnings": radius_warnings[:20],
        "activation_radius_warning_count": len(radius_warnings),
        "swap_risk_point_count": swap_risk["swap_risk_point_count"],
        "swap_risk_camera_count": swap_risk["swap_risk_camera_count"],
        "swap_risk_cameras": swap_risk["swap_risk_cameras"],
        "swap_risk_details": swap_risk["swap_risk_details"],
        "occluded_at_activation": occluded_acts,
        "dy_road_median": round(float(np.median(dy_roads)), 2) if dy_roads else None,
        "dy_ground_median": round(float(np.median(dy_grounds)), 2) if dy_grounds else None,
        "file_tracking_cams_total": file_tracking_total,
        "file_static_cams_total": file_static_total,
        "file_tracking_limit": RF2_MAX_TRACKING_CAMS,
        "tracking_cams_over_limit": len(ignored_in_group),
        "ignored_tracking_cams": ignored_in_group[:10],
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
