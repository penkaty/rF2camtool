"""Self-contained interactive HTML5 Canvas + WebGL 3D GMT camera reviewer and local mesh server."""

from __future__ import annotations

import argparse
import json
import struct
import sys
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np

from rf2camtool import gmt as rf2_gmt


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
    # 8 unit cube corners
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
            [0, 1, 2], [0, 2, 3],  # -Z
            [5, 4, 7], [5, 7, 6],  # +Z
            [4, 0, 3], [4, 3, 7],  # -X
            [1, 5, 6], [1, 6, 2],  # +X
            [3, 2, 6], [3, 6, 7],  # +Y top
            [4, 5, 1], [4, 1, 0],  # -Y bottom
        ],
        dtype=np.int32,
    )
    face_shades = np.array([0.75, 0.75, 0.85, 0.85, 0.68, 0.68, 0.92, 0.92, 1.0, 1.0, 0.5, 0.5], dtype=np.float32)

    # (K, 12, 3, 3)
    tris = centers[:, None, None, :] + unit_v[faces][None, :, :, :]
    cols = base_color[None, None, :] * face_shades[None, :, None]
    return tris.reshape(-1, 3, 3).astype(np.float32), np.broadcast_to(cols, (len(centers), 12, 3)).reshape(-1, 3).astype(np.float32)


def extract_local_gmt_mesh(
    geom: rf2_gmt.SpatialTrackGeometry,
    cx: float,
    cy: float,
    cz: float,
    radius: float = 230.0,
    max_tris: int = 55000,
) -> bytes:
    """Extract shaded local GMT triangles + nearby crowd markers as compact binary buffer.

    Format: uint32 tri_count + float32[tri_count, 3, 6] (x, y, z, r, g, b).
    """
    tri_ids = geom._query_box_tris(cx - radius, cx + radius, cz - radius, cz + radius)
    if len(tri_ids) == 0:
        return struct.pack("<I", 0)

    # Filter by 3D distance of triangle midpoint to (cx, cy, cz)
    mids = 0.5 * (geom.tri_min[tri_ids] + geom.tri_max[tri_ids])
    d2 = (mids[:, 0] - cx) ** 2 + (mids[:, 2] - cz) ** 2
    in_r = (d2 <= radius * radius) & (np.abs(mids[:, 1] - cy) <= 140.0)
    tri_ids = tri_ids[in_r]
    d2 = d2[in_r]

    bldg_mask = tri_ids >= geom.n_ground_tris
    bldg_ids = tri_ids[bldg_mask]
    gnd_ids = tri_ids[~bldg_mask]
    gnd_d2 = d2[~bldg_mask]

    # Budget: keep buildings first (up to 25k), then near ground (<100m), then strided far ground
    if len(bldg_ids) > 25000:
        step_b = max(1, len(bldg_ids) // 25000)
        bldg_ids = bldg_ids[::step_b][:25000]

    crowd_tris = np.empty((0, 3, 3), dtype=np.float32)
    crowd_cols = np.empty((0, 3), dtype=np.float32)
    if len(geom.crowd_pts) > 0:
        cd2 = (geom.crowd_pts[:, 0] - cx) ** 2 + (geom.crowd_pts[:, 2] - cz) ** 2
        c_near = geom.crowd_pts[(cd2 <= 160.0 * 160.0) & (np.abs(geom.crowd_pts[:, 1] - cy) <= 60.0)]
        if len(c_near) > 150:
            c_near = c_near[:: max(1, len(c_near) // 150)][:150]
        crowd_tris, crowd_cols = _make_box_tris(
            c_near.astype(np.float32),
            np.array([0.32, 0.88, 0.32], dtype=np.float32),
            np.array([0.24, 0.82, 0.36], dtype=np.float32),
        )

    rem_budget = max(5000, max_tris - len(bldg_ids) - len(crowd_tris))
    if len(gnd_ids) > rem_budget:
        near_g = gnd_d2 <= 105.0 * 105.0
        g_near = gnd_ids[near_g]
        g_far = gnd_ids[~near_g]
        if len(g_near) >= rem_budget:
            step_g = max(1, len(g_near) // rem_budget)
            gnd_ids = g_near[::step_g][:rem_budget]
        else:
            left = rem_budget - len(g_near)
            step_f = max(1, len(g_far) // max(1, left))
            gnd_ids = np.concatenate([g_near, g_far[::step_f][:left]])

    sun = np.array([0.45, 0.82, 0.35], dtype=np.float32)
    sun /= np.linalg.norm(sun)

    tri_chunks: list[np.ndarray] = []
    col_chunks: list[np.ndarray] = []

    if len(gnd_ids) > 0:
        gt = geom.tris[gnd_ids]
        gv0, gv1, gv2 = geom.verts[gt[:, 0]], geom.verts[gt[:, 1]], geom.verts[gt[:, 2]]
        nrm = np.cross(gv1 - gv0, gv2 - gv0)
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-6)
        shade = (0.40 + 0.60 * np.abs(nrm @ sun))[:, None]
        slope_steep = np.abs(nrm[:, 1]) < 0.78
        base_g = np.where(
            slope_steep[:, None],
            np.array([[0.46, 0.42, 0.33]], dtype=np.float32),
            np.array([[0.34, 0.43, 0.29]], dtype=np.float32),
        )
        tri_chunks.append(np.stack([gv0, gv1, gv2], axis=1))
        col_chunks.append((base_g * shade).astype(np.float32))

    if len(bldg_ids) > 0:
        bt = geom.tris[bldg_ids]
        bv0, bv1, bv2 = geom.verts[bt[:, 0]], geom.verts[bt[:, 1]], geom.verts[bt[:, 2]]
        nrm = np.cross(bv1 - bv0, bv2 - bv0)
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-6)
        shade = (0.42 + 0.58 * np.abs(nrm @ sun))[:, None]
        base_b = np.array([[0.78, 0.64, 0.50]], dtype=np.float32)
        tri_chunks.append(np.stack([bv0, bv1, bv2], axis=1))
        col_chunks.append((base_b * shade).astype(np.float32))

    if len(crowd_tris) > 0:
        tri_chunks.append(crowd_tris)
        col_chunks.append(crowd_cols)

    if not tri_chunks:
        return struct.pack("<I", 0)

    all_tris = np.concatenate(tri_chunks, axis=0).astype(np.float32, copy=False)  # (T, 3, 3)
    all_cols = np.concatenate(col_chunks, axis=0).astype(np.float32, copy=False)  # (T, 3)
    t_cnt = len(all_tris)
    packed = np.empty((t_cnt, 3, 6), dtype=np.float32)
    packed[:, :, :3] = all_tris
    packed[:, :, 3:] = all_cols[:, None, :]
    return struct.pack("<I", t_cnt) + packed.tobytes()


def write_html_review(
    out_path: Path,
    *,
    track: Any,
    placed: list[dict],
    g1_positions: np.ndarray,
    crowd_pts: np.ndarray,
) -> None:
    """Generate a single-file offline HTML5 Canvas + WebGL 3D peek reviewer + overrides.json exporter."""
    step = 2  # every 10 m (~7,080 pts)
    pts_sub = track.pts[::step]
    hp_sub = track.is_hairpin[::step]

    cam_records = []
    for idx, c in enumerate(placed):
        pos = _to_json_safe(c["pos"])
        act = _to_json_safe(c["act_pos"])
        aim = _to_json_safe(c["aim"])
        cam_records.append(
            {
                "idx": idx,
                "name": c["name"],
                "type": c["cam_type"],
                "pos": [round(pos[0], 2), round(pos[1], 2), round(pos[2], 2)],
                "aim": [round(aim[0], 2), round(aim[1], 2), round(aim[2], 2)],
                "act": [round(act[0], 2), round(act[1], 2), round(act[2], 2)],
                "rad": round(float(c["act_radius"]), 2),
                "act_wp": int(c["act_wp"]),
                "seg_s": int(c["seg_start_wp"]),
                "seg_e": int(c["seg_end_wp"]),
                "km": round(float(track.s[int(c["act_wp"])]) / 1000.0, 3),
                "fov": round(float(c["fov_max"]), 1),
                "flags1": int(c["flags1"]),
                "tier": c["tier"],
                "dy_g": round(float(c["dy_ground"]), 2),
                "dy_r": round(float(c["dy_road"]), 2),
                "h_dist": round(float(c["horiz_dist"]), 2),
                "vis_m": round(float(c["vis_span_m"]), 1),
                "hp_clr": round(float(c["hairpin_clearance"]), 1),
                "is_hp": bool(c["is_hairpin"]),
                "is_vil": bool(c["is_village"]),
            }
        )

    payload = {
        "n_wp": len(track.pts),
        "step": step,
        "track_xyz": np.round(pts_sub, 1).tolist(),
        "track_hp": hp_sub.astype(int).tolist(),
        "g1_xz": np.round(g1_positions[:, [0, 2]], 1).tolist() if len(g1_positions) else [],
        "crowd_xz": np.round(crowd_pts[::4, [0, 2]], 1).tolist() if len(crowd_pts) else [],
        "cams": cam_records,
    }
    data_json = json.dumps(payload, separators=(",", ":"))

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Targa Florio '73 — Group 2 Spectator Camera Review</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: #0f1216; color: #e6edf3; display: grid; grid-template-columns: 350px 1fr 400px; height: 100vh; overflow: hidden; }}
  body.wide3d {{ grid-template-columns: 320px 1fr 580px; }}
  .panel {{ background: #161b22; border-right: 1px solid #30363d; display: flex; flex-direction: column; overflow: hidden; }}
  .panel-right {{ border-right: none; border-left: 1px solid #30363d; }}
  .hdr {{ padding: 10px 14px; border-bottom: 1px solid #30363d; display: flex; justify-content: space-between; align-items: center; gap: 8px; }}
  .hdr-col {{ flex-direction: column; align-items: stretch; }}
  .hdr h1 {{ margin: 0 0 4px; font-size: 14px; font-weight: 600; }}
  .stats {{ font-size: 11px; color: #8b949e; line-height: 1.4; }}
  .filters {{ display: flex; flex-wrap: wrap; gap: 5px; padding: 7px 12px; border-bottom: 1px solid #30363d; }}
  .btn {{ background: #21262d; color: #c9d1d9; border: 1px solid #30363d; border-radius: 5px; padding: 4px 8px; font-size: 11px; cursor: pointer; }}
  .btn:hover {{ background: #30363d; }}
  .btn.active {{ background: #1f6feb; color: #fff; border-color: #388bfd; }}
  .btn-primary {{ background: #238636; border-color: #2ea043; color: #fff; font-weight: 600; padding: 6px 10px; font-size: 12px; }}
  .btn-primary:hover {{ background: #2ea043; }}
  #search {{ width: calc(100% - 24px); margin: 7px 12px 4px; padding: 5px 8px; background: #0d1117; border: 1px solid #30363d; border-radius: 5px; color: #e6edf3; font-size: 12px; }}
  .list {{ flex: 1; overflow-y: auto; padding: 4px 8px; }}
  .item {{ padding: 6px 9px; border-radius: 6px; margin-bottom: 3px; cursor: pointer; border: 1px solid transparent; font-size: 12px; }}
  .item:hover {{ background: #21262d; }}
  .item.sel {{ background: #1c2d42; border-color: #388bfd; }}
  .item .top {{ display: flex; justify-content: space-between; font-weight: 600; }}
  .item .sub {{ font-size: 11px; color: #8b949e; margin-top: 2px; }}
  .badge {{ display: inline-block; padding: 1px 5px; border-radius: 4px; font-size: 10px; font-weight: 600; margin-left: 3px; }}
  .b-static {{ background: #8957e5; color: #fff; }}
  .b-hp {{ background: #d29922; color: #000; }}
  .b-crowd {{ background: #238636; color: #fff; }}
  .b-flag {{ background: #30363d; color: #c9d1d9; }}
  #canvasWrap {{ position: relative; background: #0b0e12; overflow: hidden; }}
  #map {{ display: block; width: 100%; height: 100%; cursor: grab; }}
  #map:active {{ cursor: grabbing; }}
  .overlay-bar {{ position: absolute; top: 10px; left: 10px; display: flex; gap: 6px; flex-wrap: wrap; background: rgba(22,27,34,0.9); padding: 7px 10px; border-radius: 8px; border: 1px solid #30363d; font-size: 11px; align-items: center; }}
  .overlay-bar label {{ display: flex; align-items: center; gap: 4px; cursor: pointer; }}
  .legend {{ position: absolute; bottom: 10px; left: 10px; background: rgba(22,27,34,0.88); padding: 6px 10px; border-radius: 6px; border: 1px solid #30363d; font-size: 11px; color: #8b949e; }}
  .peek-wrap {{ padding: 8px 12px; border-bottom: 1px solid #30363d; background: #0d1117; }}
  #glPeek {{ width: 100%; aspect-ratio: 16 / 9; display: block; border-radius: 6px; border: 1px solid #30363d; background: #101820; }}
  .scrub-row {{ display: flex; align-items: center; gap: 6px; margin-top: 6px; font-size: 11px; color: #8b949e; }}
  .scrub-row input[type=range] {{ flex: 1; }}
  .form-body {{ padding: 10px 12px; overflow-y: auto; flex: 1; font-size: 12px; }}
  .kv {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px 8px; margin-bottom: 10px; background: #0d1117; padding: 8px; border-radius: 6px; border: 1px solid #30363d; }}
  .kv div span {{ display: block; font-size: 10px; color: #8b949e; }}
  .field {{ margin-bottom: 7px; }}
  .field label {{ display: block; font-size: 11px; color: #8b949e; margin-bottom: 2px; }}
  .field input, .field select {{ width: 100%; padding: 4px 7px; background: #0d1117; border: 1px solid #30363d; border-radius: 5px; color: #e6edf3; font-size: 12px; }}
  .row3 {{ display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 6px; }}
</style>
</head>
<body>
<div class="panel">
  <div class="hdr hdr-col">
    <h1>Group 2 Spectator Cameras</h1>
    <div id="summary" class="stats">Loading...</div>
  </div>
  <input id="search" type="text" placeholder="Filter by name, km, hairpin, village..." />
  <div class="filters">
    <button class="btn active" data-f="all">All</button>
    <button class="btn" data-f="hp">Hairpins</button>
    <button class="btn" data-f="static">StaticCam</button>
    <button class="btn" data-f="flags">Flags1!=0</button>
    <button class="btn" data-f="crowd">Crowd</button>
    <button class="btn" data-f="tight">Tight Clear</button>
  </div>
  <div id="camList" class="list"></div>
</div>

<div id="canvasWrap">
  <canvas id="map"></canvas>
  <div class="overlay-bar">
    <label><input type="checkbox" id="chkG1" /> Group 1</label>
    <label><input type="checkbox" id="chkCrowd" /> Crowd</label>
    <label><input type="checkbox" id="chkHP" checked /> Hairpins</label>
    <label><input type="checkbox" id="chkAct" checked /> Activation Spheres</label>
    <button class="btn" id="btnFit">Fit Full Lap</button>
    <button class="btn" id="btnFocus">Focus Selected</button>
  </div>
  <div class="legend">Wheel: Zoom · Drag: Pan · Click cam/sphere: Select · Green=Crowd · Purple=StaticCam · Cyan=TrackingCam</div>
</div>

<div class="panel panel-right">
  <div class="hdr">
    <div>
      <h1 id="selTitle">Select a Camera</h1>
      <div id="selSub" class="stats">Click any list item or map marker</div>
    </div>
    <button class="btn" id="btnWide3d">Expand 3D</button>
  </div>
  <div class="peek-wrap">
    <canvas id="glPeek" width="640" height="360"></canvas>
    <div class="scrub-row">
      <button class="btn" id="btnPlay">Play</button>
      <input type="range" id="carScrub" min="0" max="100" value="35" />
      <span id="meshStatus">Road preview</span>
    </div>
  </div>
  <div class="form-body" id="inspectorBody" style="display:none;">
    <div class="kv" id="selMetrics"></div>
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
      <div class="field"><label>Act WP</label><input type="number" step="1" id="ovActWp" /></div>
    </div>
    <div class="field"><label>Flags1</label>
      <select id="ovFlags">
        <option value="0">0 — Clean Fixed Tripod</option>
        <option value="4">4 — Shake</option>
        <option value="8">8 — Handheld</option>
        <option value="12">12 — Handheld + Shake</option>
      </select>
    </div>
    <div style="display:flex; gap:6px; margin-top:8px;">
      <button class="btn btn-primary" id="btnSaveOv" style="flex:1;">Save Override</button>
      <button class="btn" id="btnDelCam" style="color:#f85149;">Toggle Delete</button>
    </div>
    <hr style="border:none;border-top:1px solid #30363d;margin:10px 0;">
    <div style="display:flex; justify-content:space-between; align-items:center;">
      <span id="ovCount" class="stats">0 overrides queued</span>
      <button class="btn btn-primary" id="btnDownloadOv">Export overrides.json</button>
    </div>
  </div>
</div>

<script>
const DATA = {data_json};
const cams = DATA.cams;
const N_WP = DATA.n_wp;
const STEP = DATA.step;
const overrides = {{}};
let filterMode = "all";
let searchQ = "";
let selectedIdx = 0;

// Stats summary
const nStatic = cams.filter(c => c.type === "StaticCam").length;
const nCrowd = cams.filter(c => c.tier === "crowd").length;
const nFlags = cams.filter(c => c.flags1 !== 0).length;
const minClr = Math.min(...cams.map(c => c.hp_clr));
document.getElementById("summary").innerHTML =
  `Total: <b>${{cams.length}}</b> (Tracking: ${{cams.length-nStatic}}, Static: ${{nStatic}})<br>` +
  `Crowd: ${{nCrowd}} · Flags1!=0: ${{nFlags}} · Min hairpin clear: <b>${{minClr.toFixed(1)}} m</b>`;

// ======================== 2D MAP (NORTH-UP: +X=East, +Z=North UP) ========================
const canvas = document.getElementById("map");
const ctx = canvas.getContext("2d");
let view = {{ cx: 0, cz: 0, scale: 0.05 }};

function computeBounds() {{
  let minX=1e9, maxX=-1e9, minZ=1e9, maxZ=-1e9;
  for (const [x,_y,z] of DATA.track_xyz) {{
    if (x<minX) minX=x; if (x>maxX) maxX=x;
    if (z<minZ) minZ=z; if (z>maxZ) maxZ=z;
  }}
  return {{ minX, maxX, minZ, maxZ }};
}}
const BOUNDS = computeBounds();

function fitLap() {{
  const w = canvas.width, h = canvas.height;
  const spanX = BOUNDS.maxX - BOUNDS.minX, spanZ = BOUNDS.maxZ - BOUNDS.minZ;
  view.cx = 0.5 * (BOUNDS.minX + BOUNDS.maxX);
  view.cz = 0.5 * (BOUNDS.minZ + BOUNDS.maxZ);
  view.scale = 0.88 * Math.min(w / spanX, h / spanZ);
  draw();
}}

function focusCam(c) {{
  view.cx = 0.5 * (c.pos[0] + c.act[0]);
  view.cz = 0.5 * (c.pos[2] + c.act[2]);
  view.scale = Math.max(view.scale, 1.8);
  draw();
}}

// +X = East (right), +Z = North (up, so screen Y negates Z!)
function w2s(x, z) {{
  return [(x - view.cx) * view.scale + canvas.width * 0.5, -(z - view.cz) * view.scale + canvas.height * 0.5];
}}
function s2w(sx, sy) {{
  return [(sx - canvas.width * 0.5) / view.scale + view.cx, -(sy - canvas.height * 0.5) / view.scale + view.cz];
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

  // North arrow pointing UP
  ctx.fillStyle = "#f85149";
  ctx.beginPath();
  ctx.moveTo(cx, cy - 14);
  ctx.lineTo(cx - 5, cy + 2);
  ctx.lineTo(cx, cy - 1);
  ctx.lineTo(cx + 5, cy + 2);
  ctx.closePath();
  ctx.fill();

  ctx.fillStyle = "#e6edf3";
  ctx.font = "bold 10px system-ui, sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText("N", cx, cy + 11);
  ctx.fillStyle = "#8b949e";
  ctx.font = "9px system-ui, sans-serif";
  ctx.fillText("E", cx + 15, cy);
  ctx.fillText("W", cx - 15, cy);
  ctx.restore();
}}

function draw() {{
  const w = canvas.width, h = canvas.height;
  ctx.fillStyle = "#0b0e12";
  ctx.fillRect(0, 0, w, h);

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
  ctx.closePath();
  ctx.stroke();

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

  const showAct = document.getElementById("chkAct").checked;
  for (const c of cams) {{
    const [cx, cz] = w2s(c.pos[0], c.pos[2]);
    const [ax, az] = w2s(c.act[0], c.act[2]);
    const isSel = c.idx === selectedIdx;
    if (!isSel && cx < -80 && ax < -80) continue;
    if (!isSel && cx > w+80 && ax > w+80) continue;
    if (!isSel && cz < -80 && az < -80) continue;
    if (!isSel && cz > h+80 && az > h+80) continue;

    if (showAct && (view.scale > 0.25 || isSel)) {{
      ctx.strokeStyle = isSel ? "#58a6ff" : "rgba(88,166,255,0.28)";
      ctx.lineWidth = isSel ? 2 : 1;
      ctx.beginPath();
      ctx.arc(ax, az, Math.max(2, c.rad * view.scale), 0, Math.PI*2);
      ctx.stroke();

      ctx.strokeStyle = isSel ? "rgba(255,255,255,0.8)" : "rgba(139,148,158,0.22)";
      ctx.beginPath(); ctx.moveTo(cx, cz); ctx.lineTo(ax, az); ctx.stroke();
    }}

    ctx.fillStyle = isSel ? "#ffffff" : (c.type === "StaticCam" ? "#a371f7" : (c.tier === "crowd" ? "#3fb950" : "#58a6ff"));
    const rDot = isSel ? 5.5 : (view.scale > 0.4 ? 3.8 : 2.5);
    ctx.beginPath(); ctx.arc(cx, cz, rDot, 0, Math.PI*2); ctx.fill();
    if (isSel) {{
      ctx.strokeStyle = "#f85149";
      ctx.lineWidth = 2;
      ctx.stroke();
    }}
  }}

  drawCompass(w);
}}

// Pan & Zoom
let dragging = false, dragX = 0, dragY = 0, moved = false;
canvas.addEventListener("mousedown", e => {{ dragging = true; dragX = e.clientX; dragY = e.clientY; moved = false; }});
window.addEventListener("mouseup", e => {{
  if (dragging && !moved) {{
    const rect = canvas.getBoundingClientRect();
    const [wx, wz] = s2w(e.clientX - rect.left, e.clientY - rect.top);
    let best = -1, bestD = 1e9;
    for (const c of cams) {{
      const d = Math.hypot(c.pos[0] - wx, c.pos[2] - wz);
      if (d < bestD) {{ bestD = d; best = c.idx; }}
    }}
    if (best >= 0 && bestD * view.scale < 25) selectCam(best, false);
  }}
  dragging = false;
}});
window.addEventListener("mousemove", e => {{
  if (!dragging) return;
  const dx = e.clientX - dragX, dy = e.clientY - dragY;
  if (Math.hypot(dx, dy) > 3) moved = true;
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

// ======================== WEBGL 3D GMT CAMERA PEEK ========================
const glCanvas = document.getElementById("glPeek");
const gl = glCanvas.getContext("webgl", {{ antialias: true }});
let glProg = null, locPos = -1, locCol = -1, locMvp = null;
let gmtBuf = null, gmtVerts = 0;
let dynBuf = null;
const meshCache = new Map();
let playTimer = null;

if (gl) {{
  const vsSrc = `
    attribute vec3 a_pos;
    attribute vec3 a_col;
    uniform mat4 u_mvp;
    varying vec3 v_col;
    void main() {{
      // Convert rF2 LH world (X, Y-up, Z-north) to WebGL RH (X, Y, -Z)
      vec3 p = vec3(a_pos.x, a_pos.y, -a_pos.z);
      gl_Position = u_mvp * vec4(p, 1.0);
      v_col = a_col;
    }}
  `;
  const fsSrc = `
    precision mediump float;
    varying vec3 v_col;
    void main() {{
      gl_FragColor = vec4(v_col, 1.0);
    }}
  `;
  function compile(type, src) {{
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    return s;
  }}
  glProg = gl.createProgram();
  gl.attachShader(glProg, compile(gl.VERTEX_SHADER, vsSrc));
  gl.attachShader(glProg, compile(gl.FRAGMENT_SHADER, fsSrc));
  gl.linkProgram(glProg);
  gl.useProgram(glProg);
  locPos = gl.getAttribLocation(glProg, "a_pos");
  locCol = gl.getAttribLocation(glProg, "a_col");
  locMvp = gl.getUniformLocation(glProg, "u_mvp");
  gmtBuf = gl.createBuffer();
  dynBuf = gl.createBuffer();
  gl.enable(gl.DEPTH_TEST);
  gl.disable(gl.CULL_FACE);
}}

function mat4Mul(a, b) {{
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) {{
    for (let r = 0; r < 4; r++) {{
      o[c*4+r] = a[r]*b[c*4] + a[4+r]*b[c*4+1] + a[8+r]*b[c*4+2] + a[12+r]*b[c*4+3];
    }}
  }}
  return o;
}}
function mat4Persp(fovDeg, aspect, near, far) {{
  const f = 1.0 / Math.tan((fovDeg * Math.PI / 180) * 0.5);
  const nf = 1.0 / (near - far);
  return new Float32Array([
    f/aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, (far+near)*nf, -1,
    0, 0, (2*far*near)*nf, 0
  ]);
}}
function mat4LookAt(eye, tgt) {{
  let fx = tgt[0]-eye[0], fy = tgt[1]-eye[1], fz = tgt[2]-eye[2];
  const fl = Math.hypot(fx, fy, fz) || 1;
  fx /= fl; fy /= fl; fz /= fl;
  let rx = fz*0 - fy*1, ry = fz*0 - fz*0;
  // f x up([0,1,0]) = (-fz, 0, fx)
  rx = -fz; ry = 0; let rz = fx;
  const rl = Math.hypot(rx, ry, rz) || 1;
  rx /= rl; rz /= rl;
  // u = r x f
  const ux = ry*fz - rz*fy;
  const uy = rz*fx - rx*fz;
  const uz = rx*fy - ry*fx;
  return new Float32Array([
    rx, ux, -fx, 0,
    ry, uy, -fy, 0,
    rz, uz, -fz, 0,
    -(rx*eye[0] + ry*eye[1] + rz*eye[2]),
    -(ux*eye[0] + uy*eye[1] + uz*eye[2]),
    (fx*eye[0] + fy*eye[1] + fz*eye[2]),
    1
  ]);
}}

function wpPoint(wpFloat) {{
  const nSub = DATA.track_xyz.length;
  const subF = ((wpFloat % N_WP) + N_WP) % N_WP / STEP;
  const i0 = Math.floor(subF) % nSub;
  const i1 = (i0 + 1) % nSub;
  const t = subF - Math.floor(subF);
  const p0 = DATA.track_xyz[i0], p1 = DATA.track_xyz[i1];
  return [p0[0]+(p1[0]-p0[0])*t, p0[1]+(p1[1]-p0[1])*t, p0[2]+(p1[2]-p0[2])*t];
}}

function pushQuad(out, a, b, c, d, col) {{
  const verts = [a, b, c, a, c, d];
  for (const p of verts) out.push(p[0], p[1], p[2], col[0], col[1], col[2]);
}}

function buildRoadAndCarMesh(c, carWp) {{
  const out = [];
  const halfSub = Math.floor(260 / (5 * STEP)); // +-260m around camera seg
  const midWp = c.act_wp;
  const baseSub = Math.floor(midWp / STEP);
  const nSub = DATA.track_xyz.length;

  for (let k = -halfSub; k < halfSub + 12; k++) {{
    const i0 = ((baseSub + k) % nSub + nSub) % nSub;
    const i1 = (i0 + 1) % nSub;
    const p0 = DATA.track_xyz[i0], p1 = DATA.track_xyz[i1];
    const tx = p1[0] - p0[0], tz = p1[2] - p0[2];
    const tl = Math.hypot(tx, tz) || 1;
    const lx = tz / tl, lz = -tx / tl;
    const rw = 3.6, ew = 3.85;
    const dy = 0.06;
    const aL = [p0[0]+lx*rw, p0[1]+dy, p0[2]+lz*rw];
    const aR = [p0[0]-lx*rw, p0[1]+dy, p0[2]-lz*rw];
    const bL = [p1[0]+lx*rw, p1[1]+dy, p1[2]+lz*rw];
    const bR = [p1[0]-lx*rw, p1[1]+dy, p1[2]-lz*rw];
    pushQuad(out, aL, aR, bR, bL, [0.22, 0.23, 0.25]);
    // White edge stripes
    const wL0 = [p0[0]+lx*ew, p0[1]+dy+0.02, p0[2]+lz*ew];
    const wL1 = [p1[0]+lx*ew, p1[1]+dy+0.02, p1[2]+lz*ew];
    pushQuad(out, aL, wL0, wL1, bL, [0.85, 0.85, 0.85]);
    const wR0 = [p0[0]-lx*ew, p0[1]+dy+0.02, p0[2]-lz*ew];
    const wR1 = [p1[0]-lx*ew, p1[1]+dy+0.02, p1[2]-lz*ew];
    pushQuad(out, wR0, aR, bR, wR1, [0.85, 0.85, 0.85]);
  }}

  // Car oriented along track tangent at carWp
  const cp = wpPoint(carWp);
  const cpAhead = wpPoint(carWp + 1.0);
  let fx = cpAhead[0]-cp[0], fy = cpAhead[1]-cp[1], fz = cpAhead[2]-cp[2];
  const fl = Math.hypot(fx, fy, fz) || 1;
  fx /= fl; fy /= fl; fz /= fl;
  const lx = fz, lz = -fx;
  const hw = 0.92, hl = 2.05, hh = 1.15;
  const pt = (f, l, h) => [cp[0]+fx*f+lx*l, cp[1]+h+0.12, cp[2]+fz*f+lz*l];
  const c000=pt(-hl,-hw,0), c100=pt(hl,-hw,0), c110=pt(hl,hw,0), c010=pt(-hl,hw,0);
  const c001=pt(-hl,-hw,hh), c101=pt(hl,-hw,hh), c111=pt(hl,hw,hh), c011=pt(-hl,hw,hh);
  pushQuad(out, c001, c101, c111, c011, [0.95, 0.22, 0.22]); // roof
  pushQuad(out, c000, c100, c101, c001, [0.82, 0.14, 0.14]);
  pushQuad(out, c110, c010, c011, c111, [0.82, 0.14, 0.14]);
  pushQuad(out, c100, c110, c111, c101, [0.98, 0.85, 0.35]); // nose
  pushQuad(out, c010, c000, c001, c011, [0.55, 0.08, 0.08]); // tail

  // Yellow activation trigger ring on road
  const actWp = parseInt(document.getElementById("ovActWp").value, 10) || c.act_wp;
  const ap = wpPoint(actWp);
  for (let a = 0; a < 16; a++) {{
    const t0 = (a / 16) * Math.PI * 2, t1 = ((a + 1) / 16) * Math.PI * 2;
    const r0 = c.rad - 0.3, r1 = c.rad;
    const p00 = [ap[0]+Math.cos(t0)*r0, ap[1]+0.15, ap[2]+Math.sin(t0)*r0];
    const p01 = [ap[0]+Math.cos(t0)*r1, ap[1]+0.15, ap[2]+Math.sin(t0)*r1];
    const p11 = [ap[0]+Math.cos(t1)*r1, ap[1]+0.15, ap[2]+Math.sin(t1)*r1];
    const p10 = [ap[0]+Math.cos(t1)*r0, ap[1]+0.15, ap[2]+Math.sin(t1)*r0];
    pushQuad(out, p00, p01, p11, p10, [0.95, 0.82, 0.15]);
  }}

  return new Float32Array(out);
}}

function renderPeek() {{
  if (!gl || !glProg) return;
  const c = cams[selectedIdx];
  if (!c) return;

  const dx = parseFloat(document.getElementById("ovDx").value) || 0;
  const dy = parseFloat(document.getElementById("ovDy").value) || 0;
  const dz = parseFloat(document.getElementById("ovDz").value) || 0;
  const fov = Math.max(10, Math.min(110, parseFloat(document.getElementById("ovFov").value) || c.fov));
  const cType = document.getElementById("ovType").value;

  const spanWps = ((c.seg_e - c.seg_s) % N_WP + N_WP) % N_WP;
  const frac = (parseFloat(document.getElementById("carScrub").value) || 0) / 100.0;
  const carWp = (c.seg_s + frac * Math.max(spanWps, 20)) % N_WP;
  const carPos = wpPoint(carWp);

  const eyeW = [c.pos[0] + dx, c.pos[1] + dy, c.pos[2] + dz];
  const tgtW = (cType === "StaticCam") ? c.aim : [carPos[0], carPos[1] + 0.85, carPos[2]];

  const eyeGL = [eyeW[0], eyeW[1], -eyeW[2]];
  const tgtGL = [tgtW[0], tgtW[1], -tgtW[2]];

  const proj = mat4Persp(fov, glCanvas.width / glCanvas.height, 0.5, 1400.0);
  const vm = mat4LookAt(eyeGL, tgtGL);
  const mvp = mat4Mul(proj, vm);

  gl.viewport(0, 0, glCanvas.width, glCanvas.height);
  gl.clearColor(0.56, 0.72, 0.87, 1.0);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  gl.useProgram(glProg);
  gl.uniformMatrix4fv(locMvp, false, mvp);

  const drawBuf = (buf, nVerts) => {{
    if (!nVerts) return;
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.enableVertexAttribArray(locPos);
    gl.vertexAttribPointer(locPos, 3, gl.FLOAT, false, 24, 0);
    gl.enableVertexAttribArray(locCol);
    gl.vertexAttribPointer(locCol, 3, gl.FLOAT, false, 24, 12);
    gl.drawArrays(gl.TRIANGLES, 0, nVerts);
  }};

  if (gmtVerts > 0) drawBuf(gmtBuf, gmtVerts);

  const dyn = buildRoadAndCarMesh(c, carWp);
  gl.bindBuffer(gl.ARRAY_BUFFER, dynBuf);
  gl.bufferData(gl.ARRAY_BUFFER, dyn, gl.DYNAMIC_DRAW);
  drawBuf(dynBuf, dyn.length / 6);
}}

async function loadLocalGmtMesh(c) {{
  const statusEl = document.getElementById("meshStatus");
  if (location.protocol === "file:") {{
    gmtVerts = 0;
    statusEl.textContent = "Road+car preview (use --serve for GMTs)";
    renderPeek();
    return;
  }}
  const key = c.name;
  if (meshCache.has(key)) {{
    const arr = meshCache.get(key);
    uploadGmt(arr);
    statusEl.textContent = `3D GMT: ${{(arr.length/18)|0}} tris`;
    renderPeek();
    return;
  }}
  statusEl.textContent = "Loading 3D GMT...";
  try {{
    const url = `/api/mesh?x=${{c.pos[0]}}&y=${{c.pos[1]}}&z=${{c.pos[2]}}&r=230`;
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(resp.status);
    const ab = await resp.arrayBuffer();
    const triCnt = new DataView(ab).getUint32(0, true);
    const floats = new Float32Array(ab, 4);
    if (meshCache.size >= 12) {{
      const firstKey = meshCache.keys().next().value;
      meshCache.delete(firstKey);
    }}
    meshCache.set(key, floats);
    uploadGmt(floats);
    statusEl.textContent = `3D GMT: ${{triCnt.toLocaleString()}} tris`;
  }} catch (_err) {{
    gmtVerts = 0;
    statusEl.textContent = "Road+car preview (mesh API offline)";
  }}
  renderPeek();
}}

function uploadGmt(floats) {{
  if (!gl) return;
  gmtVerts = floats.length / 6;
  gl.bindBuffer(gl.ARRAY_BUFFER, gmtBuf);
  gl.bufferData(gl.ARRAY_BUFFER, floats, gl.STATIC_DRAW);
}}

// ======================== LIST & INSPECTOR ========================
function renderList() {{
  const el = document.getElementById("camList");
  const q = searchQ.toLowerCase();
  let rows = cams.filter(c => {{
    if (filterMode === "hp" && !c.is_hp) return false;
    if (filterMode === "static" && c.type !== "StaticCam") return false;
    if (filterMode === "flags" && c.flags1 === 0) return false;
    if (filterMode === "crowd" && c.tier !== "crowd") return false;
    if (q && !(c.name.toLowerCase().includes(q) || String(c.km).includes(q))) return false;
    return true;
  }});
  if (filterMode === "tight") rows = [...rows].sort((a,b) => a.hp_clr - b.hp_clr);

  el.innerHTML = rows.map(c => `
    <div class="item ${{c.idx === selectedIdx ? 'sel' : ''}}" onclick="selectCam(${{c.idx}}, true)">
      <div class="top">
        <span>${{c.name}} <span style="color:#8b949e;font-weight:400;">km ${{c.km.toFixed(2)}}</span></span>
        <span>
          ${{c.type === "StaticCam" ? '<span class="badge b-static">STATIC</span>' : ''}}
          ${{c.is_hp ? '<span class="badge b-hp">HP</span>' : ''}}
          ${{c.tier === "crowd" ? '<span class="badge b-crowd">CROWD</span>' : ''}}
          ${{c.flags1 ? `<span class="badge b-flag">F=${{c.flags1}}</span>` : ''}}
        </span>
      </div>
      <div class="sub">dy_g=+${{c.dy_g}}m · lat=${{c.h_dist}}m · FOV=${{c.fov}}° · actR=${{c.rad}}m · clr=${{c.hp_clr}}m</div>
    </div>
  `).join("");
}}

function selectCam(idx, doFocus) {{
  selectedIdx = idx;
  const c = cams[idx];
  document.getElementById("inspectorBody").style.display = "block";
  document.getElementById("selTitle").textContent = c.name;
  document.getElementById("selSub").textContent = `${{c.type}} · km ${{c.km.toFixed(3)}} · ${{c.tier}}`;
  document.getElementById("selMetrics").innerHTML = `
    <div><span>Eye/Ground</span><b>+${{c.dy_g}}m</b></div>
    <div><span>Eye/Road</span><b>${{c.dy_r >= 0 ? '+' : ''}}${{c.dy_r}}m</b></div>
    <div><span>Horiz Dist</span><b>${{c.h_dist}}m</b></div>
    <div><span>LOS Span</span><b>${{c.vis_m}}m</b></div>
    <div><span>Act Radius</span><b>${{c.rad}}m</b></div>
    <div><span>NonLoc Clr</span><b>${{c.hp_clr}}m</b></div>
  `;
  const ov = overrides[c.name] || {{}};
  document.getElementById("ovDx").value = ov.dx ?? 0;
  document.getElementById("ovDy").value = ov.dy ?? 0;
  document.getElementById("ovDz").value = ov.dz ?? 0;
  document.getElementById("ovFov").value = ov.fov ?? c.fov;
  document.getElementById("ovType").value = ov.type ?? c.type;
  document.getElementById("ovFlags").value = ov.flags1 ?? c.flags1;
  document.getElementById("ovActWp").value = ov.act_wp ?? c.act_wp;
  renderList();
  if (doFocus) focusCam(c); else draw();
  loadLocalGmtMesh(c);
}}

document.querySelectorAll(".filters .btn").forEach(b => b.addEventListener("click", () => {{
  document.querySelectorAll(".filters .btn").forEach(x => x.classList.remove("active"));
  b.classList.add("active");
  filterMode = b.dataset.f;
  renderList();
}}));
document.getElementById("search").addEventListener("input", e => {{ searchQ = e.target.value; renderList(); }});
["chkG1","chkCrowd","chkHP","chkAct"].forEach(id => document.getElementById(id).addEventListener("change", draw));
document.getElementById("btnFit").addEventListener("click", fitLap);
document.getElementById("btnFocus").addEventListener("click", () => focusCam(cams[selectedIdx]));
document.getElementById("btnWide3d").addEventListener("click", () => {{
  document.body.classList.toggle("wide3d");
  resize();
  renderPeek();
}});
["carScrub","ovDx","ovDy","ovDz","ovFov","ovType","ovActWp"].forEach(id =>
  document.getElementById(id).addEventListener("input", renderPeek)
);
document.getElementById("btnPlay").addEventListener("click", () => {{
  const btn = document.getElementById("btnPlay");
  if (playTimer) {{
    clearInterval(playTimer);
    playTimer = null;
    btn.textContent = "Play";
  }} else {{
    btn.textContent = "Pause";
    playTimer = setInterval(() => {{
      const s = document.getElementById("carScrub");
      s.value = (parseInt(s.value, 10) + 2) % 101;
      renderPeek();
    }}, 40);
  }}
}});

document.getElementById("btnSaveOv").addEventListener("click", () => {{
  const c = cams[selectedIdx];
  overrides[c.name] = {{
    dx: parseFloat(document.getElementById("ovDx").value) || 0,
    dy: parseFloat(document.getElementById("ovDy").value) || 0,
    dz: parseFloat(document.getElementById("ovDz").value) || 0,
    fov: parseFloat(document.getElementById("ovFov").value),
    type: document.getElementById("ovType").value,
    flags1: parseInt(document.getElementById("ovFlags").value, 10),
    act_wp: parseInt(document.getElementById("ovActWp").value, 10),
  }};
  document.getElementById("ovCount").textContent = `${{Object.keys(overrides).length}} override(s) queued`;
}});
document.getElementById("btnDelCam").addEventListener("click", () => {{
  const c = cams[selectedIdx];
  overrides[c.name] = {{ ...(overrides[c.name] || {{}}), delete: !(overrides[c.name]?.delete) }};
  document.getElementById("ovCount").textContent = `${{Object.keys(overrides).length}} override(s) queued`;
}});
document.getElementById("btnDownloadOv").addEventListener("click", () => {{
  const blob = new Blob([JSON.stringify({{ cameras: overrides }}, null, 2)], {{ type: "application/json" }});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "targa_group2_overrides.json";
  a.click();
}});

resize();
fitLap();
selectCam(0, false);
</script>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")


def create_viewer_server(
    html_path: Path,
    geom: rf2_gmt.SpatialTrackGeometry,
    host: str = "127.0.0.1",
    port: int = 8766,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer serving the review HTML and /api/mesh GMT slices."""
    html_bytes = html_path.read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return

            if parsed.path == "/api/mesh":
                qs = parse_qs(parsed.query)
                try:
                    x = float(qs["x"][0])
                    y = float(qs["y"][0])
                    z = float(qs["z"][0])
                    r = min(400.0, max(50.0, float(qs.get("r", ["230"])[0])))
                except (KeyError, ValueError):
                    self.send_error(HTTPStatus.BAD_REQUEST, "Missing/invalid x, y, z")
                    return
                payload = extract_local_gmt_mesh(geom, x, y, z, radius=r)
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

    return ThreadingHTTPServer((host, port), Handler)


def main() -> int:
    parser = argparse.ArgumentParser(description="Serve Targa camera review HTML with live 3D GMT mesh peek.")
    parser.add_argument("--html", type=Path, default=Path("cache/targa_group2_review.html"))
    parser.add_argument("--cache", type=Path, default=Path("cache/targa_geom_cache.npz"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--open", action="store_true")
    parser.add_argument("--serve", action="store_true")
    args = parser.parse_args()

    if not args.html.exists():
        raise FileNotFoundError(f"Review HTML not found: {args.html}")
    if not args.cache.exists():
        raise FileNotFoundError(f"Geometry cache not found: {args.cache}")

    geom = rf2_gmt.SpatialTrackGeometry.load_cache(args.cache)
    srv = create_viewer_server(args.html, geom, host=args.host, port=args.port)
    url = f"http://{args.host}:{srv.server_address[1]}/"
    print(f"[rf2_cam_viewer] Serving {args.html} + 3D GMT mesh API at {url}", flush=True)
    if args.open:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
