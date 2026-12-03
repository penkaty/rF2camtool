"""Track-agnostic unit and integration tests for rf2camtool (tracks, gmt, cam_gen, cam_viewer)."""

from __future__ import annotations

import http.client
import json
import math
import pathlib
import re
import shutil
import struct
import subprocess
import tempfile
import threading
import unittest

import numpy as np

from rf2camtool import cam_gen as rf2_cam_gen
from rf2camtool import cam_viewer as rf2_cam_viewer
from rf2camtool import gmt as rf2_gmt
from rf2camtool import tracks as rf2_tracks


def _make_gmt3_bytes(
    verts: np.ndarray,
    tris: np.ndarray,
    extra_tail2: np.ndarray | None = None,
    *,
    u1_flags: int = 0,
    use_direct_offsets: bool = False,
    trailing_bytes: int = 0,
    submeshes: list[tuple[int, int, int, int]] | None = None,
) -> bytes:
    """Build a minimal valid unencrypted GMT3 binary buffer for synthetic tests."""
    v = np.asarray(verts, dtype=np.float32)
    t = np.asarray(tris, dtype=np.int32).reshape(-1, 3)
    nv = len(v)
    ni = t.size
    stride = 96
    n_floats = stride // 4
    v_mat = np.zeros((nv, n_floats), dtype="<f4")
    v_mat[:, :3] = v
    if extra_tail2 is not None:
        v_mat[:, -2:] = np.asarray(extra_tail2, dtype="<f4")

    vert_bytes = v_mat.tobytes()
    use_u32 = bool(u1_flags & 0x100) or nv > 65535
    idx_dtype = "<u4" if use_u32 else "<u2"
    idx_bytes = t.astype(idx_dtype).tobytes()
    tail = b"\x00" * max(0, int(trailing_bytes))

    if submeshes:
        min_hdr = 888 + len(submeshes) * 156
        vert_start = max(384, ((min_hdr + 15) // 16) * 16)
    else:
        vert_start = 384

    end_off = vert_start + len(vert_bytes) + len(idx_bytes) + len(tail)
    hdr = bytearray(vert_start)
    struct.pack_into("<2I", hdr, 0, end_off - 4, u1_flags)
    bmin = v.min(axis=0)
    bmax = v.max(axis=0)
    struct.pack_into("<6f", hdr, 200, float(bmin[0]), float(bmin[1]), float(bmin[2]), float(bmax[0]), float(bmax[1]), float(bmax[2]))
    if use_direct_offsets:
        voff = vert_start - 4
        ioff = vert_start + len(vert_bytes) - 4
    else:
        voff = 0
        ioff = len(vert_bytes)
    struct.pack_into("<4I", hdr, 316, nv, voff, ni, ioff)
    if submeshes:
        struct.pack_into("<I", hdr, 332, len(submeshes))
        for s_idx, (s_nv, s_ni, base_v, base_i) in enumerate(submeshes):
            rec_off = 888 + s_idx * 156
            struct.pack_into("<4I", hdr, rec_off, 0, s_nv, 0, s_ni)
            struct.pack_into("<4I", hdr, rec_off + 24, base_v, 0, base_i, s_idx)
    return bytes(hdr) + vert_bytes + idx_bytes + tail


def _write_gmt3(path: pathlib.Path, verts: np.ndarray, tris: np.ndarray, extra_tail2: np.ndarray | None = None) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_make_gmt3_bytes(verts, tris, extra_tail2=extra_tail2))
    return path


def _build_synthetic_circuit(base_dir: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    """Create a complete synthetic closed circuit (~1.4 km with a tight 12 m hairpin, ground, building, crowd, trees)."""
    pts_list: list[list[float]] = []
    # 1. Incoming straight: x=0, z from 0 to -60 (5m step)
    for k in range(13):
        pts_list.append([0.0, 0.0, -5.0 * k])
    # 2. Tight 180-deg hairpin of radius 6 m (12 m leg spacing): center (6, 0, -60)
    for deg in range(15, 180, 15):
        rad = math.radians(deg)
        pts_list.append([6.0 - 6.0 * math.cos(rad), 0.0, -60.0 - 6.0 * math.sin(rad)])
    # 3. Outgoing leg: x=12, z from -60 to +160 (220 m)
    for k in range(45):
        pts_list.append([12.0, 0.0, -60.0 + 5.0 * k])
    # 4. Wide sweeping semicircle back to (-80, 0, +160) -> (-80, 0, 0) -> back to (0, 0, 0)
    for deg in range(10, 180, 10):
        rad = math.radians(deg)
        pts_list.append([-34.0 + 46.0 * math.cos(rad), 0.0, 160.0 + 46.0 * math.sin(rad)])
    # West straight down from (-80, 0, 155) to (-80, 0, 0)
    for k in range(1, 32):
        pts_list.append([-80.0, 0.0, 160.0 - 5.0 * k])
    # South straight / sweeping turn back to (0, 0, 0)
    for deg in range(170, 0, -10):
        rad = math.radians(deg)
        pts_list.append([-40.0 + 40.0 * math.cos(rad), 0.0, -40.0 * math.sin(rad)])

    pts = np.asarray(pts_list, dtype=np.float64)
    n = len(pts)

    # AIW text
    aiw_lines = ["[GRID]\n"]
    for i, p in enumerate(pts):
        nx, ny, nz = pts[(i + 1) % n]
        tx, tz = nx - p[0], nz - p[2]
        tl = max(1e-6, math.hypot(tx, tz))
        lx, lz = tz / tl, -tx / tl
        aiw_lines.append(
            f"wp_pos=({p[0]:.4f},{p[1]:.4f},{p[2]:.4f}) // wp {i}\n"
            f"wp_perp=({lx:.4f},0.0000,{lz:.4f})\n"
            "wp_normal=(0.0000,1.0000,0.0000)\n"
            "wp_width=(3.500,3.500,4.500,4.500)\n"
            "wp_dwidth=(4.200,4.200,0.000,0.000)\n"
            "wp_branchID=(0)\n"
        )

    track_dir = base_dir / "CircuitAlpha"
    layout_dir = track_dir / "LayoutA"
    gmt_dir = track_dir / "Assets" / "GMT"
    layout_dir.mkdir(parents=True, exist_ok=True)
    gmt_dir.mkdir(parents=True, exist_ok=True)

    (layout_dir / "CIRCUIT_A.AIW").write_text("".join(aiw_lines), encoding="latin-1")

    # Large flat ground plane covering entire track [-200..200] x [-220..260]
    g_verts = np.array(
        [
            [-200.0, 0.0, -220.0],
            [200.0, 0.0, -220.0],
            [200.0, 0.0, 260.0],
            [-200.0, 0.0, 260.0],
        ],
        dtype=np.float32,
    )
    g_tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    _write_gmt3(gmt_dir / "ground_main.gmt", g_verts, g_tris)

    # Small building box at (-92, 0, 80) away from road center
    bx0, bx1, by0, by1, bz0, bz1 = -96.0, -90.0, 0.0, 6.0, 76.0, 84.0
    b_verts = np.array(
        [
            [bx0, by0, bz0], [bx1, by0, bz0], [bx1, by1, bz0], [bx0, by1, bz0],
            [bx0, by0, bz1], [bx1, by0, bz1], [bx1, by1, bz1], [bx0, by1, bz1],
        ],
        dtype=np.float32,
    )
    b_tris = np.array(
        [
            [0, 1, 2], [0, 2, 3], [5, 4, 7], [5, 7, 6],
            [4, 0, 3], [4, 3, 7], [1, 5, 6], [1, 6, 2],
            [3, 2, 6], [3, 6, 7],
        ],
        dtype=np.int32,
    )
    _write_gmt3(gmt_dir / "bldg_tower_01.gmt", b_verts, b_tris)

    # Streetlamp (must NOT match tree classifier!)
    _write_gmt3(gmt_dir / "rdsign_streetlamp_01.gmt", b_verts * 0.1, b_tris)

    # Crowd billboard anchors at (-72, 0, 40)
    c_verts = np.tile(np.array([-72.0, 0.0, 40.0], dtype=np.float32), (4, 1))
    c_tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    _write_gmt3(gmt_dir / "crowd_stand_01.gmt", c_verts, c_tris)

    # Billboard tree cluster (collapsed 4-vert quad with real half_w=4.5, height=11.0 in last 2 floats)
    t_verts = np.tile(np.array([-66.0, 0.0, 120.0], dtype=np.float32), (4, 1))
    t_tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    t_extra = np.array([[-4.5, 0.0], [-4.5, 11.0], [4.5, 11.0], [4.5, 0.0]], dtype=np.float32)
    _write_gmt3(gmt_dir / "trees_low_01.gmt", t_verts, t_tris, extra_tail2=t_extra)

    # Higher-detail 3D tree variant (should be skipped in favor of trees_low_01.gmt due to LODOut!)
    _write_gmt3(gmt_dir / "trees_hi_01.gmt", g_verts, np.tile(g_tris, (50, 1)))

    scn_text = """
SearchPath=CircuitAlpha\\Assets\\GMT
Instance=racesurface_road_01
{
  MeshFile=ground_main.gmt CollTarget=True HATTarget=True
}
Instance=bldg_tower_01
{
  MeshFile=bldg_tower_01.gmt CollTarget=True HATTarget=False
}
Instance=rdsign_streetlamp_01
{
  MeshFile=rdsign_streetlamp_01.gmt CollTarget=False HATTarget=False
}
Instance=crowd_stand_01
{
  MeshFile=crowd_stand_01.gmt CollTarget=False HATTarget=False
}
Instance=Trees_01
{
  MeshFile=trees_hi_01.gmt CollTarget=False HATTarget=False LODIn=(0.0) LODOut=(80.0)
  MeshFile=trees_low_01.gmt CollTarget=False HATTarget=False LODIn=(80.0) LODOut=(500.0)
}
"""
    (layout_dir / "CIRCUIT_A.SCN").write_text(scn_text, encoding="latin-1")

    # Initial Group 1 + MovementPath cam file
    cam_text = """//[[gMa1.002f (c)2016    ]] [[            ]]
TrackingCam=TRACKING001
{
  Fov=(38.000000, 28.000000)
  Flags1=(0)
  Position=(-10.000000, -10.000000, 20.000000)
  Orientation=(-0.100000, 0.000000, 0.000000)
  ActivationLocation=(0.000000, 0.000000, 20.000000)
  ActivationRadius=(25.000000)
  Groups=1
  TrackingRate=(18.000000)
  MovementRate=(0.040000)
  MovementPath
  {
    ControlPoint=(-10.000000, -10.000000, 20.000000)
    ControlPoint=(-10.000000, -10.000000, 30.000000)
  }
}
"""
    (layout_dir / "CIRCUIT_A.cam").write_text(cam_text, encoding="latin-1")
    return track_dir, layout_dir


class TestRF2CamTool(unittest.TestCase):
    def test_rf2_orientation_and_negated_roundtrip(self) -> None:
        cam_w = np.array([15.0, 4.2, -30.0], dtype=np.float64)
        aim_w = np.array([-5.0, 1.0, 20.0], dtype=np.float64)
        pitch, yaw, roll = rf2_cam_gen.compute_rf2_orientation(cam_w, aim_w)
        self.assertEqual(roll, 0.0)
        reconstructed = rf2_cam_gen.aim_from_rf2_orientation(cam_w, pitch, yaw, dist=float(np.linalg.norm(aim_w - cam_w)))
        self.assertTrue(np.allclose(reconstructed, aim_w, atol=1e-4))

    def test_parse_cam_blocks_with_nested_movement_path_and_multi_group(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cam_path = pathlib.Path(td) / "test.cam"
            cam_path.write_text(
                """//header
TrackingCam=CAM_SHARED
{
  Fov=(36.0, 28.0)
  Flags1=(0)
  Position=(-10.0, -3.5, 25.0)
  Orientation=(0.0, 1.2, 0.0)
  ActivationLocation=(-2.0, 0.0, 25.0)
  ActivationRadius=(14.0)
  Groups=3
  TrackingRate=(18.0)
  MovementRate=(0.05)
  MovementPath
  {
    ControlPoint=(-10.0, -3.5, 20.0)
    ControlPoint=(-10.0, -3.5, 25.0)
    ControlPoint=(-10.0, -3.5, 30.0)
  }
}
StaticCam=CAM_G2
{
  Fov=(34.0, 34.0)
  Flags1=(4)
  Position=(-8.0, -2.0, -10.0)
  Orientation=(0.0, 0.5, 0.0)
  ActivationLocation=(0.0, 0.0, -10.0)
  ActivationRadius=(12.0)
  Groups=2
}
""",
                encoding="latin-1",
            )
            _, blocks = rf2_cam_gen.parse_existing_cam_blocks(cam_path)
            self.assertEqual(len(blocks), 2)
            self.assertEqual(blocks[0][1], "CAM_SHARED")
            self.assertIn("ControlPoint=(-10.0, -3.5, 30.0)", blocks[0][2])
            self.assertEqual(blocks[1][1], "CAM_G2")

    def test_repeated_activation_points_round_trip_with_midpoint_segments(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            track_dir, layout_dir = _build_synthetic_circuit(root)
            layout = rf2_tracks.select_single_layout(track_dir, cache_root=root / "cache")
            track = rf2_cam_gen.parse_aiw_main_branch(layout.aiw_path)
            point_wps = [3, len(track.pts) // 3, 2 * len(track.pts) // 3]
            radii = [18.0, 80.0, 16.0]

            def rf2_vector(values: np.ndarray) -> str:
                return ", ".join(f"{-float(value):.6f}" for value in values)

            cam_blocks = []
            for name, wps, point_radii in (
                ("CAM_REPEAT", point_wps[:2], radii[:2]),
                ("CAM_NEXT", point_wps[2:], radii[2:]),
            ):
                activation_lines = "".join(
                    f"  ActivationLocation=({rf2_vector(track.pts[wp])})\n"
                    f"  ActivationRadius=({radius:.2f})\n"
                    for wp, radius in zip(wps, point_radii)
                )
                cam_blocks.append(
                    f"""TrackingCam={name}
{{
  Fov=(36.0, 30.0)
  ClipPlanes=(1.050000, 8765.000000)
  Flags1=(0)
  Position=({rf2_vector(track.pts[wps[0]] + np.array([10.0, 5.0, 10.0]))})
  Orientation=(0.0, 0.0, 0.0)
{activation_lines}  Groups=2
  TrackingRate=(18.0)
  MovementRate=(0.0)
}}
"""
                )
            source = layout_dir / "activation_pairs.cam"
            source.write_text("".join(cam_blocks), encoding="latin-1")

            parsed = rf2_cam_gen.parse_cam_group_to_placed(source, track, 2)
            self.assertEqual(len(parsed), 2)
            self.assertEqual([len(cam.activation_points) for cam in parsed], [2, 1])
            self.assertEqual([point.radius for point in parsed[0].activation_points], radii[:2])
            self.assertEqual(parsed[0].clip_near, 1.05)
            self.assertEqual(parsed[0].clip_far, 8765.0)
            records = rf2_cam_viewer.serialize_placed_cams([vars(cam) for cam in parsed], track)
            repeated_record = next(record for record in records if record["name"] == "CAM_REPEAT")
            self.assertEqual([point["rad"] for point in repeated_record["activation_points"]], radii[:2])
            session = rf2_cam_viewer.ViewerSession(track=track, initial_cams=records, active_group=2)
            rebuilt = session._record_to_placed(repeated_record, 2)
            self.assertEqual([point.radius for point in rebuilt.activation_points], radii[:2])
            legacy_edit = session._record_to_placed(
                repeated_record, 2, {"act_wp": (point_wps[0] + 1) % len(track.pts)}
            )
            self.assertEqual(legacy_edit.activation_points[0].wp_idx, (point_wps[0] + 1) % len(track.pts))
            self.assertEqual(legacy_edit.activation_points[1].wp_idx, point_wps[1])

            output = root / "roundtrip.cam"
            rf2_cam_gen.write_cam_file(source, output, parsed, target_group=2)
            reloaded = rf2_cam_gen.parse_cam_group_to_placed(output, track, 2)
            repeated = next(cam for cam in reloaded if cam.name == "CAM_REPEAT")
            self.assertEqual(len(repeated.activation_points), 2)
            self.assertEqual([point.radius for point in repeated.activation_points], radii[:2])
            self.assertEqual(repeated.clip_far, 8765.0)

            anchors = sorted(point_wps)
            current_s = float(track.s[anchors[0]])
            previous_s = float(track.s[anchors[-1]])
            next_s = float(track.s[anchors[1]])
            previous_gap = (current_s - previous_s) % track.total_len
            next_gap = (next_s - current_s) % track.total_len

            def nearest_s(target_s: float) -> int:
                delta = np.abs(track.s - (target_s % track.total_len))
                return int(np.argmin(np.minimum(delta, track.total_len - delta)))

            expected_start = nearest_s(current_s - previous_gap * 0.5)
            expected_end = nearest_s(current_s + next_gap * 0.5)
            self.assertEqual(repeated.seg_start_wp, expected_start)
            self.assertEqual(repeated.seg_end_wp, expected_end)
            self.assertNotEqual(repeated.seg_start_wp, repeated.act_wp)

            audit = rf2_cam_gen.audit_cam_group(output, track, 2)
            self.assertGreater(audit["activation_radius_warning_count"], 0)

    def test_gmt3_decoder_billboard_trees_and_generic_scn_classifier(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            track_dir, layout_dir = _build_synthetic_circuit(root)
            layout = rf2_tracks.select_single_layout(track_dir, cache_root=root / "cache")

            classes = rf2_gmt.classify_scn_meshes(layout.scn_path, layout.gmt_dirs)
            self.assertEqual([p.name for p, _ in classes["ground"]], ["ground_main.gmt"])
            self.assertEqual([p.name for p, _ in classes["buildings"]], ["bldg_tower_01.gmt"])
            self.assertEqual([p.name for p, _ in classes["crowds"]], ["crowd_stand_01.gmt"])
            # Must pick lowest-LOD tree (LODOut=500) AND must NOT match rdsign_streetlamp_01.gmt!
            self.assertEqual([p.name for p, _ in classes["trees"]], ["trees_low_01.gmt"])

            geom = rf2_gmt.build_or_load_track_geometry(
                layout.scn_path, layout.gmt_dirs, layout.cache_dir / "geom_cache.npz", rebuild=True
            )
            self.assertEqual(len(geom.tree_billboards), 1)
            self.assertAlmostEqual(float(geom.tree_billboards[0, 3]), 4.5, places=3)
            self.assertAlmostEqual(float(geom.tree_billboards[0, 4]), 11.0, places=3)
            self.assertTrue(geom.check_point_in_foliage(np.array([-66.0, 2.0, 120.0], dtype=np.float32)))
            self.assertFalse(geom.check_point_in_foliage(np.array([-50.0, 2.0, 120.0], dtype=np.float32)))
            hits = geom.count_foliage_hits(
                np.array([-66.0, 2.5, 100.0], dtype=np.float32),
                np.array([-66.0, 2.5, 140.0], dtype=np.float32),
            )
            self.assertGreaterEqual(hits, 1)

    def test_catmull_rom_flightpath_interpolation(self) -> None:
        anchors2 = [[0.0, 2.0, 0.0], [10.0, 4.0, 0.0]]
        pts2 = rf2_cam_gen.interpolate_flightpath(anchors2)
        self.assertEqual(len(pts2), 6)
        self.assertAlmostEqual(pts2[0][0], 0.0, places=3)
        self.assertAlmostEqual(pts2[-1][0], 10.0, places=3)

        anchors4 = [[0.0, 2.0, 0.0], [10.0, 3.0, 8.0], [20.0, 4.0, 8.0], [30.0, 2.0, 0.0]]
        pts4 = rf2_cam_gen.interpolate_flightpath(anchors4, samples_per_seg=4)
        self.assertGreater(len(pts4), 8)
        self.assertTrue(np.allclose(pts4[0], anchors4[0], atol=1e-3))
        self.assertTrue(np.allclose(pts4[-1], anchors4[-1], atol=1e-3))

    def test_synthetic_tight_hairpin_auto_density_and_flightpath_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            track_dir, _ = _build_synthetic_circuit(root)
            layout = rf2_tracks.select_single_layout(track_dir, cache_root=root / "cache")
            track = rf2_cam_gen.parse_aiw_main_branch(layout.aiw_path)
            geom = rf2_gmt.build_or_load_track_geometry(layout.scn_path, layout.gmt_dirs, layout.cache_dir / "geom_cache.npz")
            village = rf2_cam_gen.detect_village_mask(track, geom)

            cands = rf2_cam_gen.generate_candidates(track, geom, np.empty((0, 3)), village, eye_height=1.80)
            self.assertGreater(len(cands), 20)

            tgt_count = rf2_cam_gen.compute_target_count(track.total_len, target_count=None, spacing=90.0)
            self.assertGreaterEqual(tgt_count, 7)
            chain = rf2_cam_gen.solve_lap_coverage(track, cands, target_count=tgt_count)
            placed = rf2_cam_gen.build_placed_cameras(
                track,
                geom,
                chain,
                village,
                target_group=2,
                static_ratio=0.15,
                flightpath_ratio=0.20,
                flightpath_style="dolly",
            )
            self.assertGreaterEqual(sum(1 for c in placed if len(c.control_points) >= 2), 1)

            backup_dir = layout.root_dir / "_backups"
            bak = rf2_cam_gen.write_cam_file(
                layout.cam_path, layout.default_out_cam, placed, target_group=2, backup_dir=backup_dir
            )
            self.assertIsNotNone(bak)
            self.assertTrue(bak.exists())

            audit = rf2_cam_gen.audit_cam_group(layout.default_out_cam, track, 2, geom=geom)
            self.assertIn("activation_radius_warning_count", audit)
            self.assertEqual(audit["overlapping_wps_center"], 0)
            self.assertGreaterEqual(audit["flightpath_count"], 1)
            for lname in ("left", "center", "right"):
                self.assertEqual(audit["lines"][lname]["missed"], 0, lname)
                self.assertEqual(audit["lines"][lname]["monotonic_violations"], 0, lname)

    def test_mas_archive_discovery_and_safe_export(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            track_dir, layout_dir = _build_synthetic_circuit(root / "src_build")
            files: dict[str, bytes] = {}
            for p in list(layout_dir.glob("*")) + list((track_dir / "Assets" / "GMT").glob("*.gmt")):
                if p.is_file():
                    files[p.name] = p.read_bytes()

            mas_dir = root / "Installed" / "Locations" / "PackedTrack" / "1.0"
            mas_file = mas_dir / "PACKED.mas"
            rf2_tracks.create_simple_mas(mas_file, files)
            orig_bytes = mas_file.read_bytes()

            layout = rf2_tracks.select_single_layout(mas_dir.parent, cache_root=root / "cache")
            self.assertEqual(layout.source_kind, "mas")
            gmt_dirs = rf2_tracks.ensure_mas_gmts_extracted(layout)
            self.assertTrue(any(d.exists() for d in gmt_dirs))
            self.assertIn("cache", str(layout.default_out_cam).lower())

            # Source MAS must never be mutated
            self.assertEqual(mas_file.read_bytes(), orig_bytes)

    def test_viewer_server_endpoints_trees_apply_and_regenerate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            track_dir, _ = _build_synthetic_circuit(root)
            layout = rf2_tracks.select_single_layout(track_dir, cache_root=root / "cache")
            track = rf2_cam_gen.parse_aiw_main_branch(layout.aiw_path)
            geom = rf2_gmt.build_or_load_track_geometry(layout.scn_path, layout.gmt_dirs, layout.cache_dir / "geom_cache.npz")
            village = rf2_cam_gen.detect_village_mask(track, geom)
            cands = rf2_cam_gen.generate_candidates(track, geom, np.empty((0, 3)), village)
            chain = rf2_cam_gen.solve_lap_coverage(track, cands, target_count=8)
            placed = rf2_cam_gen.build_placed_cameras(track, geom, chain, village, target_group=2)
            html_path = layout.cache_dir / "studio.html"
            rf2_cam_viewer.write_html_review(
                html_path,
                track=track,
                placed=[vars(c) for c in placed],
                g1_positions=np.empty((0, 3)),
                crowd_pts=geom.crowd_pts,
                track_name=layout.display_name,
                track_slug=layout.slug,
                source_kind=layout.source_kind,
                active_group=2,
            )

            html_txt = html_path.read_text(encoding="utf-8")
            self.assertIn("-(z - view.cz) * view.scale", html_txt)
            self.assertIn("drawCompass", html_txt)
            self.assertIn("requestFullscreen", html_txt)
            self.assertIn("KeyW", html_txt)
            self.assertIn("KeyQ", html_txt)
            self.assertIn("KeyE", html_txt)
            self.assertIn("ShiftLeft", html_txt)
            self.assertIn("ControlLeft", html_txt)
            self.assertIn("Draw Flightpath", html_txt)
            self.assertIn("ACTIVE: GROUP 2", html_txt)
            self.assertIn("u_alpha", html_txt)
            self.assertIn('id="treeOpacity"', html_txt)
            self.assertIn('value="50"', html_txt)
            self.assertIn("gl.depthMask(false)", html_txt)
            self.assertIn("chkFreeLookBar", html_txt)
            self.assertIn("setFreeLook(false)", html_txt)
            self.assertIn('id="ovActPoint"', html_txt)
            self.assertIn('id="ovActRadius"', html_txt)
            self.assertIn('id="ovClipFar"', html_txt)
            self.assertIn('id="wzClipFar"', html_txt)
            self.assertIn('id="btnAddCamera"', html_txt)
            self.assertIn('id="btnSelectAll"', html_txt)
            self.assertIn('document.getElementById("btnSelectAll").addEventListener', html_txt)
            self.assertIn("selectedIdxs = new Set(cams.map(c => c.idx))", html_txt)
            self.assertIn("function handleSidebarCamKeydown", html_txt)
            self.assertIn('ev.key !== "ArrowUp" && ev.key !== "ArrowDown"', html_txt)
            self.assertIn("selectedIdxs = new Set(rows.slice(lo, hi + 1))", html_txt)
            self.assertIn('tabindex="${isPrim ? 0 : -1}"', html_txt)
            self.assertIn('id="chkG4"', html_txt)
            self.assertIn("/api/group-cameras", html_txt)
            self.assertIn("function createCameraAt", html_txt)
            self.assertIn("function updateActivationSegments()", html_txt)
            self.assertIn("function moveActivationPoint", html_txt)
            self.assertIn("track_wp_xyz", html_txt)

            # Verify binary RFM2 <4I header (magic, opaque_cnt, fence_cnt, tree_cnt) with & without billboard trees
            buf_with_trees = rf2_cam_viewer.extract_local_gmt_mesh(geom, -66.0, 2.0, 120.0, radius=100.0, include_trees=True)
            buf_no_trees = rf2_cam_viewer.extract_local_gmt_mesh(geom, -66.0, 2.0, 120.0, radius=100.0, include_trees=False)
            m_w, op_w, f_w, tr_w = struct.unpack("<4I", buf_with_trees[:16])
            m_n, op_n, f_n, tr_n = struct.unpack("<4I", buf_no_trees[:16])
            self.assertEqual(m_w, rf2_cam_viewer.RFM2_MAGIC)
            self.assertEqual(m_n, rf2_cam_viewer.RFM2_MAGIC)
            self.assertGreater(tr_w, 0)
            self.assertEqual(tr_n, 0)
            self.assertEqual(op_w, op_n)
            self.assertEqual(f_w, f_n)
            self.assertEqual(len(buf_with_trees), 16 + (op_w + f_w + tr_w) * 48)

            session = rf2_cam_viewer.ViewerSession(
                html_path=html_path,
                geom=geom,
                layout=layout,
                track=track,
                active_group=2,
                initial_cams=rf2_cam_viewer.serialize_placed_cams([vars(c) for c in placed], track),
                out_cam_path=layout.default_out_cam,
                cand_cache_path=layout.cache_dir / "cands_cache.json",
            )
            srv = rf2_cam_viewer.create_viewer_server(html_path, geom, host="127.0.0.1", port=0, session=session)
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn.request("GET", "/api/state")
                st = json.loads(conn.getresponse().read())
                self.assertEqual(st["active_group"], 2)

                conn.request("GET", "/api/group-cameras?group=2")
                g_res = conn.getresponse()
                self.assertEqual(g_res.status, 200)
                self.assertEqual(json.loads(g_res.read())["group"], 2)

                conn.request("GET", "/api/mesh?x=-66&y=2&z=120&r=120&trees=1")
                m_res = conn.getresponse()
                self.assertEqual(m_res.status, 200)
                m_bytes = m_res.read()
                m_magic, m_op, m_fn, m_tr = struct.unpack("<4I", m_bytes[:16])
                self.assertEqual(m_magic, rf2_cam_viewer.RFM2_MAGIC)
                self.assertGreater(m_tr, 0)
                self.assertEqual(len(m_bytes), 16 + (m_op + m_fn + m_tr) * 48)

                conn.request("GET", "/api/ground?x=-60&z=100&ref_y=1.0")
                g_res = json.loads(conn.getresponse().read())
                self.assertAlmostEqual(g_res["y"], 0.0, places=3)

                # Test /api/apply with multi-group sharing (Groups=3) + custom flightpath anchors
                cams_edit = st["cams"]
                cams_edit[0]["groups_mask"] = 3
                cams_edit[0]["clip_far"] = 9876.5
                cams_edit[0]["anchors"] = [[-72.0, 2.0, 20.0], [-72.0, 3.0, 40.0], [-72.0, 2.0, 60.0]]
                body = json.dumps({"group": 2, "cameras": cams_edit, "overrides": {}}).encode("utf-8")
                conn.request("POST", "/api/apply", body=body, headers={"Content-Type": "application/json"})
                ap = json.loads(conn.getresponse().read())
                self.assertTrue(ap["ok"])
                cam_out_txt = layout.default_out_cam.read_text(encoding="latin-1")
                self.assertIn("Groups=3", cam_out_txt)
                self.assertIn("MovementPath", cam_out_txt)
                self.assertIn("9876.500000", cam_out_txt)

                conn.request("GET", "/api/group-cameras?group=1")
                g1_data = json.loads(conn.getresponse().read())
                self.assertTrue(any(c["groups_mask"] == 3 for c in g1_data["cams"]))
                conn.request("GET", "/api/state")
                self.assertEqual(json.loads(conn.getresponse().read())["active_group"], 2)

                # The activation belongs to the nearest-point segment bounded by route midpoints.
                reloaded_g2 = rf2_cam_gen.parse_cam_group_to_placed(layout.default_out_cam, track, 2, geom=geom)
                self.assertGreaterEqual(len(reloaded_g2), 2)
                first = reloaded_g2[0]
                previous = reloaded_g2[-1]
                following = reloaded_g2[1]
                s_here = float(track.s[first.act_wp])
                previous_gap = (s_here - float(track.s[previous.act_wp])) % track.total_len
                next_gap = (float(track.s[following.act_wp]) - s_here) % track.total_len

                def nearest_s(target_s: float) -> int:
                    delta = np.abs(track.s - (target_s % track.total_len))
                    return int(np.argmin(np.minimum(delta, track.total_len - delta)))

                self.assertEqual(first.seg_start_wp, nearest_s(s_here - previous_gap * 0.5))
                self.assertEqual(first.seg_end_wp, nearest_s(s_here + next_gap * 0.5))

                # Test /api/regenerate with target_count=10
                r_body = json.dumps({"group": 3, "target_count": 10, "flightpath_style": "crane"}).encode("utf-8")
                conn.request("POST", "/api/regenerate", body=r_body, headers={"Content-Type": "application/json"})
                reg = json.loads(conn.getresponse().read())
                self.assertEqual(reg["active_group"], 3)
                self.assertGreaterEqual(len(reg["cams"]), 6)
                conn.close()
            finally:
                srv.shutdown()
                srv.server_close()

    def test_zero_arg_studio_picker_and_dynamic_track_load(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            track_dir, _ = _build_synthetic_circuit(root)
            session = rf2_cam_viewer.ViewerSession(
                html_path=None,
                geom=None,
                active_group=2,
                cache_root=root / "cache",
            )
            srv = rf2_cam_viewer.create_viewer_server(None, None, host="127.0.0.1", port=0, session=session)
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
                conn.request("GET", "/")
                r_home = conn.getresponse()
                self.assertEqual(r_home.status, 200)
                html = r_home.read().decode("utf-8")
                self.assertIn("trackModal", html)
                self.assertIn("Browse Folder", html)
                self.assertIn("/api/load-track", html)

                conn.request("GET", "/api/tracks")
                tr_res = json.loads(conn.getresponse().read())
                self.assertIn("discovered", tr_res)
                self.assertIn("recent", tr_res)

                conn.request("GET", "/api/mesh?x=0&y=0&z=0")
                empty_mesh = conn.getresponse().read()
                self.assertEqual(struct.unpack("<4I", empty_mesh[:16]), (rf2_cam_viewer.RFM2_MAGIC, 0, 0, 0))

                scan_body = json.dumps({"track_path": str(track_dir)}).encode("utf-8")
                conn.request("POST", "/api/scan-layouts", body=scan_body, headers={"Content-Type": "application/json"})
                scan_res = json.loads(conn.getresponse().read())
                self.assertEqual(len(scan_res["layouts"]), 1)
                self.assertEqual(scan_res["layouts"][0]["layout_name"], "CIRCUIT_A")

                load_body = json.dumps({"track_path": str(track_dir), "layout": "CIRCUIT_A", "group": 2}).encode("utf-8")
                conn.request("POST", "/api/load-track", body=load_body, headers={"Content-Type": "application/json"})
                loaded = json.loads(conn.getresponse().read())
                self.assertTrue(loaded["loaded"])
                self.assertEqual(len(loaded["track_wp_xyz"]), loaded["n_wp"])
                self.assertEqual(len(loaded["track_s"]), loaded["n_wp"])
                self.assertEqual(loaded["active_group"], 2)
                self.assertGreater(len(loaded["track_xyz"]), 10)

                conn.request("GET", "/api/mesh?x=-66&y=2&z=120&r=120&trees=1")
                tree_mesh = conn.getresponse().read()
                op_c, tr_c = struct.unpack("<2I", tree_mesh[:8])
                self.assertGreater(op_c + tr_c, 0)
                self.assertGreater(tr_c, 0)

                reg_body = json.dumps({"group": 2, "target_count": 8}).encode("utf-8")
                conn.request("POST", "/api/regenerate", body=reg_body, headers={"Content-Type": "application/json"})
                reg_res = json.loads(conn.getresponse().read())
                self.assertGreaterEqual(len(reg_res["cams"]), 6)
                conn.close()
            finally:
                srv.shutdown()
                srv.server_close()

    def test_gmt3_32bit_index_flag_under_65k(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            gmt_path = pathlib.Path(td) / "FLAG32.GMT"
            verts = np.array(
                [
                    [0.0, 0.0, 0.0],
                    [4.0, 0.0, 0.0],
                    [4.0, 3.0, 0.0],
                    [0.0, 3.0, 0.0],
                    [10.0, 0.0, 5.0],
                    [14.0, 0.0, 5.0],
                    [14.0, 3.0, 5.0],
                    [10.0, 3.0, 5.0],
                ],
                dtype=np.float32,
            )
            tris = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]], dtype=np.int32)
            gmt_path.write_bytes(_make_gmt3_bytes(verts, tris, u1_flags=0x100, use_direct_offsets=True))

            dec_v, dec_t = rf2_gmt.read_gmt_mesh(gmt_path)
            self.assertEqual(dec_v.shape, verts.shape)
            np.testing.assert_allclose(dec_v, verts, atol=1e-5)
            np.testing.assert_array_equal(dec_t, tris)

    def test_gmt3_multisubmesh_base_vertex_and_trailing_footer(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            gmt_path = pathlib.Path(td) / "MULTI_TRAIL.GMT"
            verts = np.array(
                [
                    [0.0, 0.0, 0.0],
                    [5.0, 0.0, 0.0],
                    [5.0, 4.0, 0.0],
                    [0.0, 4.0, 0.0],
                    [100.0, 0.0, 0.0],
                    [105.0, 0.0, 0.0],
                    [105.0, 4.0, 0.0],
                    [100.0, 4.0, 0.0],
                ],
                dtype=np.float32,
            )
            # Both submeshes store 0-based local indices [0..3]
            local_tris = np.array([[0, 1, 2], [0, 2, 3], [0, 1, 2], [0, 2, 3]], dtype=np.int32)
            submeshes = [(4, 6, 0, 0), (4, 6, 4, 6)]
            gmt_path.write_bytes(
                _make_gmt3_bytes(
                    verts,
                    local_tris,
                    use_direct_offsets=True,
                    trailing_bytes=19,
                    submeshes=submeshes,
                )
            )

            dec_v, dec_t = rf2_gmt.read_gmt_mesh(gmt_path)
            np.testing.assert_allclose(dec_v, verts, atol=1e-5)
            expected_tris = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]], dtype=np.int32)
            np.testing.assert_array_equal(dec_t, expected_tris)
            e0 = np.linalg.norm(dec_v[dec_t[:, 1]] - dec_v[dec_t[:, 0]], axis=1)
            e1 = np.linalg.norm(dec_v[dec_t[:, 2]] - dec_v[dec_t[:, 1]], axis=1)
            e2 = np.linalg.norm(dec_v[dec_t[:, 0]] - dec_v[dec_t[:, 2]], axis=1)
            self.assertLess(float(max(e0.max(), e1.max(), e2.max())), 10.0)

    def test_geom_cache_version_auto_rebuilds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            track_dir, _ = _build_synthetic_circuit(root)
            scn_path = track_dir / "LayoutA" / "CIRCUIT_A.SCN"
            gmt_dir = track_dir / "Assets" / "GMT"
            cache_path = root / "geom_cache.npz"

            # Write a stale v1 cache without cache_version
            np.savez(
                cache_path,
                verts=np.zeros((0, 3), dtype=np.float32),
                tris=np.zeros((0, 3), dtype=np.int32),
                n_ground_tris=np.int64(0),
                crowd_pts=np.zeros((0, 3), dtype=np.float32),
                grid_keys=np.zeros(0, dtype=np.int64),
                grid_starts=np.zeros(0, dtype=np.int64),
                grid_counts=np.zeros(0, dtype=np.int32),
                grid_tri_ids=np.zeros(0, dtype=np.int32),
                cell_size=np.float64(25.0),
            )

            geom = rf2_gmt.build_or_load_track_geometry(scn_path, gmt_dir, cache_path, rebuild=False)
            self.assertGreater(len(geom.verts), 0)
            with np.load(cache_path, allow_pickle=False) as saved:
                self.assertIn("cache_version", saved)
                self.assertEqual(int(saved["cache_version"]), rf2_gmt.GEOM_CACHE_VERSION)

    def test_tv_helicam_and_tv_helicam_presets_and_zoom_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            track_dir, _ = _build_synthetic_circuit(root)
            layout = rf2_tracks.select_single_layout(track_dir, cache_root=root / "cache")
            track = rf2_cam_gen.parse_aiw_main_branch(layout.aiw_path)
            geom = rf2_gmt.build_or_load_track_geometry(layout.scn_path, layout.gmt_dirs, layout.cache_dir / "geom_cache.npz")
            village = rf2_cam_gen.detect_village_mask(track, geom)

            # 1. TV preset: elevated cranes + Auto-Zoom Flags1 bit 0 + MinimumFOV/MaximumZoomFactor round-trip
            tv_cams, tv_params = rf2_cam_gen.generate_preset_group(
                track, geom, np.empty((0, 3)), village, preset="tv", target_group=2, target_count=8, clip_far=12345
            )
            self.assertEqual(tv_params["preset"], "tv")
            self.assertEqual(tv_params["clip_far"], 12345)
            self.assertTrue(all(c.clip_far == 12345 for c in tv_cams))
            self.assertGreaterEqual(len(tv_cams), 6)
            self.assertTrue(any((c.flags1 & 1) != 0 for c in tv_cams))
            self.assertGreaterEqual(float(np.median([c.dy_road for c in tv_cams])), 4.0)
            tv_cam_path = root / "tv_test.cam"
            rf2_cam_gen.write_cam_file(layout.cam_path, tv_cam_path, tv_cams, target_group=2)
            tv_txt = tv_cam_path.read_text(encoding="latin-1")
            self.assertIn("MinimumFOV=", tv_txt)
            self.assertIn("MaximumZoomFactor=", tv_txt)
            self.assertIn("12345.000000", tv_txt)
            reloaded = rf2_cam_gen.parse_cam_group_to_placed(tv_cam_path, track, 2, geom=geom)
            self.assertEqual(len(reloaded), len(tv_cams))
            self.assertTrue(all(c.clip_far == 12345 for c in reloaded))
            self.assertTrue(any((c.flags1 & 1) != 0 and c.min_fov != 5.0 for c in reloaded))
            audit_tv = rf2_cam_gen.audit_cam_group(tv_cam_path, track, 2, geom=geom)
            self.assertIn("activation_radius_warning_count", audit_tv)
            self.assertGreater(audit_tv["autozoom_enabled_count"], 0)
            for lname in ("left", "center", "right"):
                self.assertEqual(audit_tv["lines"][lname]["missed"], 0, lname)

            # 2. Helicam preset: aerial MovementPath sweeps at ~35m altitude
            heli_cams, heli_params = rf2_cam_gen.generate_preset_group(
                track, geom, np.empty((0, 3)), village, preset="helicam", target_group=3, target_count=3
            )
            self.assertEqual(heli_params["preset"], "helicam")
            self.assertEqual(len(heli_cams), 3)
            self.assertTrue(all(c.tier == "helicam" for c in heli_cams))
            self.assertTrue(all(25.0 <= c.dy_road <= 60.0 for c in heli_cams))
            self.assertTrue(all(len(c.control_points) >= 4 and c.movement_rate > 0 for c in heli_cams))
            heli_cam_path = root / "heli_test.cam"
            rf2_cam_gen.write_cam_file(layout.cam_path, heli_cam_path, heli_cams, target_group=3)
            audit_heli = rf2_cam_gen.audit_cam_group(heli_cam_path, track, 3, geom=geom)
            self.assertIn("activation_radius_warning_count", audit_heli)
            for lname in ("left", "center", "right"):
                self.assertEqual(audit_heli["lines"][lname]["missed"], 0, lname)

            # 3. TV + Helicam preset: combines TV cranes & aerial Helicam passes
            mix_cams, _ = rf2_cam_gen.generate_preset_group(
                track, geom, np.empty((0, 3)), village, preset="tv_helicam", target_group=4, target_count=8, helicam_ratio=0.35
            )
            self.assertTrue(any(c.tier == "helicam" for c in mix_cams))
            self.assertTrue(any(c.tier != "helicam" for c in mix_cams))
            mix_cam_path = root / "mix_test.cam"
            rf2_cam_gen.write_cam_file(layout.cam_path, mix_cam_path, mix_cams, target_group=4)
            audit_mix = rf2_cam_gen.audit_cam_group(mix_cam_path, track, 4, geom=geom)
            self.assertIn("activation_radius_warning_count", audit_mix)
            for lname in ("left", "center", "right"):
                self.assertEqual(audit_mix["lines"][lname]["missed"], 0, lname)

    def test_regenerate_selected_sectors_preserves_unselected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            track_dir, _ = _build_synthetic_circuit(root)
            layout = rf2_tracks.select_single_layout(track_dir, cache_root=root / "cache")
            track = rf2_cam_gen.parse_aiw_main_branch(layout.aiw_path)
            geom = rf2_gmt.build_or_load_track_geometry(layout.scn_path, layout.gmt_dirs, layout.cache_dir / "geom_cache.npz")
            village = rf2_cam_gen.detect_village_mask(track, geom)

            tv_cams, _ = rf2_cam_gen.generate_preset_group(
                track, geom, np.empty((0, 3)), village, preset="tv", target_group=2, target_count=8
            )
            sel_names = {tv_cams[1].name, tv_cams[2].name}
            kept_expected = {c.name for c in tv_cams} - sel_names

            merged, new_names, _ = rf2_cam_gen.regenerate_selected_sectors(
                track,
                geom,
                tv_cams,
                sel_names,
                np.empty((0, 3)),
                village,
                preset="helicam",
                target_group=2,
                target_count=1,
            )
            merged_names = {c.name for c in merged}
            self.assertTrue(kept_expected.issubset(merged_names))
            self.assertGreaterEqual(len(new_names), 1)
            self.assertTrue(any(c.tier == "helicam" and c.name in new_names for c in merged))

            part_path = root / "partial.cam"
            rf2_cam_gen.write_cam_file(layout.cam_path, part_path, merged, target_group=2)
            audit = rf2_cam_gen.audit_cam_group(part_path, track, 2, geom=geom)
            self.assertIn("activation_radius_warning_count", audit)
            for lname in ("left", "center", "right"):
                self.assertEqual(audit["lines"][lname]["missed"], 0, lname)

    def test_studio_separated_scan_wizard_and_bulk_apply_api(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            rf2_root = root / "MockRF2"
            moddev_loc = rf2_root / "ModDev" / "Locations"
            track_dir, layout_dir = _build_synthetic_circuit(moddev_loc)

            # Also build a .MAS track under Installed/Locations inside the same MockRF2 root
            files = {
                p.name: p.read_bytes()
                for p in list(layout_dir.glob("*")) + list((track_dir / "Assets" / "GMT").glob("*.gmt"))
                if p.is_file()
            }
            mas_file = rf2_root / "Installed" / "Locations" / "PackedBeta" / "1.0" / "PACKED.mas"
            rf2_tracks.create_simple_mas(mas_file, files)

            session = rf2_cam_viewer.ViewerSession(
                html_path=None,
                geom=None,
                active_group=2,
                cache_root=root / "cache",
            )
            srv = rf2_cam_viewer.create_viewer_server(None, None, host="127.0.0.1", port=0, session=session)
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
                conn.request("GET", "/")
                html = conn.getresponse().read().decode("utf-8")
                for marker in (
                    "btnScanRf2",
                    "btnOpenTrack",
                    "regenModal",
                    "bulkInspectorBody",
                    "ovAutoZoom",
                    "ovChasePath",
                    "ovMinFov",
                    "ovMaxZoom",
                    "wzPathMode",
                    "bkChase",
                    "bkClipFar",
                ):
                    self.assertIn(marker, html)

                scan_req = json.dumps({"rf2_root": str(rf2_root)}).encode("utf-8")
                conn.request("POST", "/api/scan-tracks", body=scan_req, headers={"Content-Type": "application/json"})
                scan_res = json.loads(conn.getresponse().read())
                self.assertEqual(scan_res["counts"]["moddev"], 1)
                self.assertEqual(scan_res["counts"]["mas"], 1)
                self.assertEqual(len(scan_res["discovered"]), 2)

                load_req = json.dumps({"track_path": str(track_dir), "layout": "CIRCUIT_A", "group": 2}).encode("utf-8")
                conn.request("POST", "/api/load-track", body=load_req, headers={"Content-Type": "application/json"})
                loaded = json.loads(conn.getresponse().read())
                self.assertTrue(loaded["loaded"])

                reg_full = json.dumps({"group": 2, "preset": "tv_helicam", "scope": "full", "target_count": 8}).encode("utf-8")
                conn.request("POST", "/api/regenerate", body=reg_full, headers={"Content-Type": "application/json"})
                res_full = json.loads(conn.getresponse().read())
                self.assertEqual(res_full["gen_params"]["preset"], "tv_helicam")
                self.assertTrue(any(c["tier"] == "helicam" for c in res_full["cams"]))

                sel_names = [res_full["cams"][0]["name"], res_full["cams"][1]["name"]]
                reg_sel = json.dumps(
                    {
                        "group": 2,
                        "preset": "tv",
                        "scope": "selected",
                        "selected_names": sel_names,
                        "cameras": res_full["cams"],
                        "target_count": 2,
                    }
                ).encode("utf-8")
                conn.request("POST", "/api/regenerate", body=reg_sel, headers={"Content-Type": "application/json"})
                res_sel = json.loads(conn.getresponse().read())
                self.assertGreaterEqual(len(res_sel["regenerated_names"]), 1)

                edited = res_sel["cams"]
                edited[0]["flags1"] = 1
                edited[0]["min_fov"] = 3.25
                edited[0]["max_zoom"] = 0.08
                bulk_ov = {
                    edited[0]["name"]: {"clip_far": 4321.0},
                    edited[1]["name"]: {"clip_far": 4321.0},
                }
                ap_req = json.dumps({"group": 2, "cameras": edited, "overrides": bulk_ov}).encode("utf-8")
                conn.request("POST", "/api/apply", body=ap_req, headers={"Content-Type": "application/json"})
                ap_res = json.loads(conn.getresponse().read())
                self.assertTrue(ap_res["ok"])
                cam_txt = pathlib.Path(ap_res["saved_path"]).read_text(encoding="latin-1")
                self.assertIn("MinimumFOV=(3.250000)", cam_txt)
                self.assertIn("MaximumZoomFactor=(0.080000)", cam_txt)
                self.assertEqual(cam_txt.count("4321.000000"), 2)
                conn.close()
            finally:
                srv.shutdown()
                srv.server_close()

    def test_moving_camera_chase_and_fixed_mps_modes(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            track_dir, layout_dir = _build_synthetic_circuit(root)
            layout = rf2_tracks.select_single_layout(track_dir, layout_filter="CIRCUIT_A", cache_root=root / "cache")
            track = rf2_cam_gen.parse_aiw_main_branch(layout.aiw_path)
            geom = rf2_gmt.build_or_load_track_geometry(
                layout.scn_path, layout.gmt_dirs, layout.cache_dir / "geom_cache.npz", rebuild=True
            )
            village_mask = rf2_cam_gen.detect_village_mask(track, geom)
            ref_world = np.empty((0, 3), dtype=np.float64)

            # 1. Helicam Chase mode (default): Flags1 bit 2 set + intercept multiplier 0.40..0.65 + no ValidPaths=(0)
            heli_chase, p_chase = rf2_cam_gen.generate_preset_group(
                track,
                geom,
                ref_world,
                village_mask,
                preset="helicam",
                target_group=2,
                target_count=3,
                path_move_mode="chase",
            )
            self.assertEqual(p_chase["path_move_mode"], "chase")
            self.assertEqual(len(heli_chase), 3)
            for c in heli_chase:
                self.assertEqual(c.flags1 & 2, 2)
                self.assertGreaterEqual(c.movement_rate, 0.40)
                self.assertLessEqual(c.movement_rate, 0.65)
                blk = rf2_cam_gen.format_cam_block(c)
                self.assertIn("MovementPath", blk)
                self.assertIn("ControlPoint=", blk)
                self.assertNotIn("ValidPaths=(0)", blk)

            # 2. Helicam fixed_mps mode: Flags1 bit 2 OFF + 18..32 m/s + no ValidPaths=(0)
            heli_fixed, p_fixed = rf2_cam_gen.generate_preset_group(
                track,
                geom,
                ref_world,
                village_mask,
                preset="helicam",
                target_group=2,
                target_count=3,
                path_move_mode="fixed_mps",
            )
            self.assertEqual(p_fixed["path_move_mode"], "fixed_mps")
            for c in heli_fixed:
                self.assertEqual(c.flags1 & 2, 0)
                self.assertGreaterEqual(c.movement_rate, 18.0)
                self.assertLessEqual(c.movement_rate, 32.0)
                blk = rf2_cam_gen.format_cam_block(c)
                self.assertIn("MovementPath", blk)
                self.assertNotIn("ValidPaths=(0)", blk)

            # 3. Spectator roadside dolly/crane flightpaths in chase vs fixed_mps, and ValidPaths=(0) on stationary cams
            spec_chase, _ = rf2_cam_gen.generate_preset_group(
                track,
                geom,
                ref_world,
                village_mask,
                preset="spectator",
                target_group=2,
                target_count=10,
                flightpath_ratio=0.35,
                flightpath_style="dolly",
                path_move_mode="chase",
            )
            fp_chase = [c for c in spec_chase if len(c.control_points) >= 2]
            stat_cams = [c for c in spec_chase if len(c.control_points) < 2]
            self.assertGreaterEqual(len(fp_chase), 1)
            self.assertGreaterEqual(len(stat_cams), 1)
            for c in fp_chase:
                self.assertEqual(c.flags1 & 2, 2)
                self.assertGreaterEqual(c.movement_rate, 0.12)
                self.assertLessEqual(c.movement_rate, 0.30)
                self.assertNotIn("ValidPaths=(0)", rf2_cam_gen.format_cam_block(c))
            for c in stat_cams:
                self.assertIn("ValidPaths=(0)", rf2_cam_gen.format_cam_block(c))

            spec_fixed, _ = rf2_cam_gen.generate_preset_group(
                track,
                geom,
                ref_world,
                village_mask,
                preset="spectator",
                target_group=2,
                target_count=10,
                flightpath_ratio=0.35,
                flightpath_style="dolly",
                path_move_mode="fixed_mps",
            )
            fp_fixed = [c for c in spec_fixed if len(c.control_points) >= 2]
            self.assertGreaterEqual(len(fp_fixed), 1)
            for c in fp_fixed:
                self.assertEqual(c.flags1 & 2, 0)
                self.assertGreaterEqual(c.movement_rate, 1.8)
                self.assertLessEqual(c.movement_rate, 5.0)

    def test_eye_level_foliage_crowd_exclusion_continuous_los_and_low_static(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            track_dir, layout_dir = _build_synthetic_circuit(root)
            gmt_dir = track_dir / "Assets" / "GMT"

            # Add an occluding roadside barrier wall near outgoing straight x=12, z=40..50 on right/east side
            w_verts = np.array(
                [
                    [15.5, 0.0, 42.0], [21.5, 0.0, 42.0], [21.5, 4.0, 42.0], [15.5, 4.0, 42.0],
                    [15.5, 0.0, 46.0], [21.5, 0.0, 46.0], [21.5, 4.0, 46.0], [15.5, 4.0, 46.0],
                ],
                dtype=np.float32,
            )
            w_tris = np.array(
                [
                    [0, 1, 2], [0, 2, 3], [5, 4, 7], [5, 7, 6],
                    [4, 0, 3], [4, 3, 7], [1, 5, 6], [1, 6, 2],
                ],
                dtype=np.int32,
            )
            _write_gmt3(gmt_dir / "bldg_barrier_01.gmt", w_verts, w_tris)
            scn_path = layout_dir / "CIRCUIT_A.SCN"
            scn_path.write_text(
                scn_path.read_text(encoding="latin-1")
                + "\nInstance=bldg_barrier_01\n{\n  MeshFile=bldg_barrier_01.gmt CollTarget=True HATTarget=False\n}\n",
                encoding="latin-1",
            )

            layout = rf2_tracks.select_single_layout(track_dir, layout_filter="CIRCUIT_A", cache_root=root / "cache")
            track = rf2_cam_gen.parse_aiw_main_branch(layout.aiw_path)
            geom = rf2_gmt.build_or_load_track_geometry(
                layout.scn_path, layout.gmt_dirs, layout.cache_dir / "geom_cache.npz", rebuild=True
            )

            # Direct unit checks on crowd & full-canopy foliage exclusions
            self.assertTrue(geom.check_point_in_crowd(np.array([-72.0, 1.8, 40.5], dtype=np.float32), min_dist=2.2))
            self.assertFalse(geom.check_point_in_crowd(np.array([-75.0, 1.8, 40.5], dtype=np.float32), min_dist=2.2))
            # Tree at (-66, 0, 120) has half_w=4.5 -> canopy radius 4.5*1.05+0.8 = 5.525 m
            self.assertTrue(geom.check_point_in_foliage(np.array([-61.2, 1.8, 120.0], dtype=np.float32), full_canopy=True))
            self.assertFalse(geom.check_point_in_foliage(np.array([-59.0, 1.8, 120.0], dtype=np.float32), full_canopy=True))

            village_mask = rf2_cam_gen.detect_village_mask(track, geom)
            placed, _ = rf2_cam_gen.generate_preset_group(
                track,
                geom,
                np.empty((0, 3), dtype=np.float64),
                village_mask,
                preset="spectator",
                target_group=2,
                target_count=10,
                eye_height=1.80,
                static_ratio=0.15,
                flightpath_ratio=0.0,
            )
            self.assertGreaterEqual(len(placed), 4)
            static_cams = [c for c in placed if c.cam_type == "StaticCam"]
            self.assertGreaterEqual(len(static_cams), 1)
            for c in placed:
                p32 = c.pos.astype(np.float32)
                self.assertFalse(geom.check_point_in_crowd(p32, min_dist=2.2), f"{c.name} spawned inside crowd")
                self.assertFalse(geom.check_point_in_foliage(p32, full_canopy=True), f"{c.name} spawned inside tree canopy")
                if c.cam_type == "StaticCam":
                    self.assertGreaterEqual(c.dy_ground, 0.48)
                    self.assertLessEqual(c.dy_ground, 1.85)

            out_cam = root / "spectator_test.cam"
            rf2_cam_gen.write_cam_file(None, out_cam, placed, target_group=2)
            audit = rf2_cam_gen.audit_cam_group(out_cam, track, 2, geom=geom)
            self.assertIn("activation_radius_warning_count", audit)
            for lname in ("center", "left", "right"):
                self.assertEqual(audit["lines"][lname]["missed"], 0)
                self.assertEqual(audit["lines"][lname]["monotonic_violations"], 0)

    def test_front_of_crowd_placement_and_crowd_sightline_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            track_dir, layout_dir = _build_synthetic_circuit(root)
            gmt_dir = track_dir / "Assets" / "GMT"

            # Dense spectator wall 2.2 m off east road edge of west straight x=-80 (road_w=3.5 -> edge=-76.5, crowd at x=-74.3, z=20..90)
            c_pts = np.array([[-74.3, 0.0, float(z)] for z in range(20, 92, 2)], dtype=np.float32)
            c_verts = np.repeat(c_pts, 4, axis=0)
            c_tris = np.array([[4 * i, 4 * i + 1, 4 * i + 2] for i in range(len(c_pts))], dtype=np.int32)
            _write_gmt3(gmt_dir / "crowd_strip_01.gmt", c_verts, c_tris)
            scn_path = layout_dir / "CIRCUIT_A.SCN"
            scn_path.write_text(
                scn_path.read_text(encoding="latin-1")
                + "\nInstance=crowd_strip_01\n{\n  MeshFile=crowd_strip_01.gmt CollTarget=False HATTarget=False\n}\n",
                encoding="latin-1",
            )

            layout = rf2_tracks.select_single_layout(track_dir, layout_filter="CIRCUIT_A", cache_root=root / "cache")
            track = rf2_cam_gen.parse_aiw_main_branch(layout.aiw_path)
            geom = rf2_gmt.build_or_load_track_geometry(
                layout.scn_path, layout.gmt_dirs, layout.cache_dir / "geom_cache.npz", rebuild=True
            )

            # Ray from behind crowd (-70 -> -80) must detect crowd hit; ray from in front (-76.1 -> -80) must be clear
            self.assertGreaterEqual(
                geom.count_crowd_hits(np.array([-70.0, 1.8, 50.0], dtype=np.float32), np.array([-80.0, 0.8, 50.0], dtype=np.float32)),
                1,
            )
            self.assertEqual(
                geom.count_crowd_hits(np.array([-76.1, 1.8, 50.0], dtype=np.float32), np.array([-80.0, 0.8, 50.0], dtype=np.float32)),
                0,
            )

            village_mask = rf2_cam_gen.detect_village_mask(track, geom)
            prog_events: list[tuple[str, float]] = []
            placed, _ = rf2_cam_gen.generate_preset_group(
                track,
                geom,
                np.empty((0, 3), dtype=np.float64),
                village_mask,
                preset="spectator",
                target_group=2,
                target_count=10,
                eye_height=1.80,
                flightpath_ratio=0.0,
                progress_cb=lambda m, f: prog_events.append((m, f)),
            )
            self.assertGreaterEqual(len(prog_events), 1)
            self.assertTrue(any("LOS progress:" in m for m, _ in prog_events))

            # Every placed camera must have zero crowd/near-foliage obstructions looking toward its road focus WP
            for c in placed:
                cam_wp = int(np.argmin(np.sum((track.pts - c.pos[None, :]) ** 2, axis=1)))
                road_tgt = (track.pts[cam_wp] + np.array([0.0, 0.80, 0.0])).astype(np.float32)
                p32 = c.pos.astype(np.float32)
                self.assertEqual(geom.count_crowd_hits(p32, road_tgt), 0, f"{c.name} sees road through crowd")
                self.assertEqual(geom.count_near_foliage_hits(p32, road_tgt, max_dist_m=9.0), 0, f"{c.name} blocked by near bush")

    def test_helicam_terrain_ridge_avoidance_and_intercept_pacing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            track_dir, layout_dir = _build_synthetic_circuit(root)
            gmt_dir = track_dir / "Assets" / "GMT"

            # Tall terrain ridge along east (+side=-1 or left=+1 depending on heading) of outgoing straight x=12, z=-20..120
            # Outgoing straight runs +Z at x=12: left_xz is (-1, 0), right_xz is (+1, 0). Block left side x=-8..-4, y=0..52!
            r_verts = np.array(
                [
                    [-8.0, 0.0, -20.0], [-4.0, 0.0, -20.0], [-4.0, 52.0, -20.0], [-8.0, 52.0, -20.0],
                    [-8.0, 0.0, 120.0], [-4.0, 0.0, 120.0], [-4.0, 52.0, 120.0], [-8.0, 52.0, 120.0],
                ],
                dtype=np.float32,
            )
            r_tris = np.array(
                [
                    [0, 1, 2], [0, 2, 3], [5, 4, 7], [5, 7, 6],
                    [4, 0, 3], [4, 3, 7], [1, 5, 6], [1, 6, 2],
                ],
                dtype=np.int32,
            )
            _write_gmt3(gmt_dir / "terrain_ridge_01.gmt", r_verts, r_tris)
            scn_path = layout_dir / "CIRCUIT_A.SCN"
            scn_path.write_text(
                scn_path.read_text(encoding="latin-1")
                + "\nInstance=terrain_ridge_01\n{\n  MeshFile=terrain_ridge_01.gmt CollTarget=True HATTarget=True\n}\n",
                encoding="latin-1",
            )

            layout = rf2_tracks.select_single_layout(track_dir, layout_filter="CIRCUIT_A", cache_root=root / "cache")
            track = rf2_cam_gen.parse_aiw_main_branch(layout.aiw_path)
            geom = rf2_gmt.build_or_load_track_geometry(
                layout.scn_path, layout.gmt_dirs, layout.cache_dir / "geom_cache.npz", rebuild=True
            )
            # Find WPs along x=12 straight
            s_wp = int(np.argmin(np.sum((track.pts - np.array([12.0, 0.0, -10.0])) ** 2, axis=1)))
            e_wp = int(np.argmin(np.sum((track.pts - np.array([12.0, 0.0, 110.0])) ** 2, axis=1)))
            hc = rf2_cam_gen._build_helicam_pass(
                track,
                geom,
                s_wp,
                e_wp,
                name="HELI_RIDGE_001",
                target_group=2,
                altitude=30.0,
                lateral_offset=26.0,
                side=1,
                path_move_mode="chase",
            )
            self.assertEqual(hc.flags1 & 2, 2)
            self.assertGreaterEqual(hc.movement_rate, 0.40)
            self.assertLessEqual(hc.movement_rate, 0.65)
            span_wps = (hc.seg_end_wp - hc.seg_start_wp) % len(track.pts)
            vis_ok = 0
            for ci, cp in enumerate(hc.control_points):
                frac = 0.16 + 0.62 * (ci / max(1, len(hc.control_points) - 1))
                wc = (hc.seg_start_wp + int(round(frac * span_wps))) % len(track.pts)
                tgt = (track.pts[wc] + np.array([0.0, 0.85, 0.0])).astype(np.float32)
                if geom.is_segment_visible(np.asarray(cp, dtype=np.float32), tgt):
                    vis_ok += 1
            self.assertGreaterEqual(vis_ok / max(1, len(hc.control_points)), 0.90)

    def test_static_cam_downstream_preserves_preceding_cam_and_progress_api(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            track_dir, _ = _build_synthetic_circuit(root)
            layout = rf2_tracks.select_single_layout(track_dir, cache_root=root / "cache")
            track = rf2_cam_gen.parse_aiw_main_branch(layout.aiw_path)
            geom = rf2_gmt.build_or_load_track_geometry(
                layout.scn_path, layout.gmt_dirs, layout.cache_dir / "geom_cache.npz", rebuild=True
            )
            village = rf2_cam_gen.detect_village_mask(track, geom)

            placed, _ = rf2_cam_gen.generate_preset_group(
                track,
                geom,
                np.empty((0, 3), dtype=np.float64),
                village,
                preset="spectator",
                target_group=2,
                target_count=10,
                static_ratio=0.30,
                flightpath_ratio=0.0,
            )
            n = len(track.pts)
            for c in placed:
                if c.cam_type != "StaticCam":
                    continue
                cam_wp = int(np.argmin(np.sum((track.pts - c.pos[None, :]) ** 2, axis=1)))
                aim_xz = np.array([c.aim[0] - c.pos[0], 0.0, c.aim[2] - c.pos[2]], dtype=np.float64)
                tang_xz = np.array([track.tang[cam_wp, 0], 0.0, track.tang[cam_wp, 2]], dtype=np.float64)
                dot = float(np.dot(aim_xz / max(1e-4, np.linalg.norm(aim_xz)), tang_xz / max(1e-4, np.linalg.norm(tang_xz))))
                if dot > 0.25:
                    lead_m = ((cam_wp - c.act_wp) % n) * track.wp_step_m
                    self.assertLessEqual(lead_m, 18.0, f"Downstream StaticCam {c.name} activated too early ({lead_m:.1f}m)")

            session = rf2_cam_viewer.ViewerSession(html_path=None, geom=geom, active_group=2, cache_root=root / "cache")
            srv = rf2_cam_viewer.create_viewer_server(None, geom, host="127.0.0.1", port=0, session=session)
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
                conn.request("GET", "/")
                html = conn.getresponse().read().decode("utf-8")
                for marker in ("studioProgressBar", "studioProgressText", "tpProgFill", "wzProgFill", "startProgressPoll"):
                    self.assertIn(marker, html)
                conn.request("GET", "/api/progress")
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                prog = json.loads(resp.read())
                for k in ("active", "pct", "stage", "detail"):
                    self.assertIn(k, prog)
                conn.close()
            finally:
                srv.shutdown()
                srv.server_close()

    def test_tight_front_extra_still_generates_spectator_lap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            track_dir, layout_dir = _build_synthetic_circuit(root)
            gmt_dir = track_dir / "Assets" / "GMT"
            # Place a dense crowd strip just 1.8 m off BOTH sides of the west straight (road_w=3.5 -> edge=-76.5 / -83.5)
            c_pts = np.array(
                [[-74.7, 0.0, float(z)] for z in range(10, 130, 2)]
                + [[-85.3, 0.0, float(z)] for z in range(10, 130, 2)],
                dtype=np.float32,
            )
            c_verts = np.repeat(c_pts, 4, axis=0)
            c_tris = np.array([[4 * i, 4 * i + 1, 4 * i + 2] for i in range(len(c_pts))], dtype=np.int32)
            _write_gmt3(gmt_dir / "crowd_tight_01.gmt", c_verts, c_tris)
            scn_path = layout_dir / "CIRCUIT_A.SCN"
            scn_path.write_text(
                scn_path.read_text(encoding="latin-1")
                + "\nInstance=crowd_tight_01\n{\n  MeshFile=crowd_tight_01.gmt CollTarget=False HATTarget=False\n}\n",
                encoding="latin-1",
            )
            layout = rf2_tracks.select_single_layout(track_dir, layout_filter="CIRCUIT_A", cache_root=root / "cache")
            track = rf2_cam_gen.parse_aiw_main_branch(layout.aiw_path)
            geom = rf2_gmt.build_or_load_track_geometry(
                layout.scn_path, layout.gmt_dirs, layout.cache_dir / "geom_cache.npz", rebuild=True
            )
            village = rf2_cam_gen.detect_village_mask(track, geom)
            cands = rf2_cam_gen.generate_candidates(
                track, geom, np.empty((0, 3), dtype=np.float64), village, eye_height=1.80, preset="spectator"
            )
            self.assertGreater(len(cands), 0)
            chain = rf2_cam_gen.solve_lap_coverage(track, cands, target_count=10, village_mask=village)
            self.assertGreaterEqual(len(chain), 4)

    def test_adaptive_dp_bridge_recovers_long_occluded_gap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            track_dir, _ = _build_synthetic_circuit(root)
            layout = rf2_tracks.select_single_layout(track_dir, cache_root=root / "cache")
            track = rf2_cam_gen.parse_aiw_main_branch(layout.aiw_path)
            geom = rf2_gmt.build_or_load_track_geometry(
                layout.scn_path, layout.gmt_dirs, layout.cache_dir / "geom_cache.npz", rebuild=True
            )
            village = rf2_cam_gen.detect_village_mask(track, geom)
            cands = rf2_cam_gen.generate_candidates(
                track, geom, np.empty((0, 3), dtype=np.float64), village, eye_height=1.80, preset="spectator"
            )
            n = len(track.pts)
            gap_wps = max(1, int(round(220.0 / track.wp_step_m)))
            gap_lo = n // 3
            gap_hi = gap_lo + gap_wps
            # Drop all candidates whose activation or visibility ends inside [gap_lo .. gap_hi]
            sparse = [
                c
                for c in cands
                if not any(gap_lo <= ((c.wp_idx + r) % n) <= gap_hi for r in c.valid_act_rels)
            ]
            self.assertGreater(len(sparse), 0)
            chain = rf2_cam_gen.solve_lap_coverage(track, sparse, target_count=8, village_mask=village)
            self.assertGreaterEqual(len(chain), 4)

    def test_shutdown_endpoint_stops_studio_server(self) -> None:
        session = rf2_cam_viewer.ViewerSession(html_path=None, geom=None, active_group=2)
        srv = rf2_cam_viewer.create_viewer_server(None, None, host="127.0.0.1", port=0, session=session)
        self.assertTrue(srv.daemon_threads)
        port = srv.server_address[1]
        th = threading.Thread(target=lambda: srv.serve_forever(poll_interval=0.1), daemon=True)
        th.start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("POST", "/api/shutdown", body="{}", headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            self.assertEqual(resp.status, 200)
            self.assertTrue(json.loads(resp.read()).get("ok"))
            conn.close()
            th.join(timeout=2.5)
            self.assertFalse(th.is_alive(), "Studio server thread did not stop after /api/shutdown")
        finally:
            srv.server_close()


    def test_512_tracking_cam_limit_in_audit_and_write(self) -> None:
        import contextlib
        import io

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            track_dir, _ = _build_synthetic_circuit(root)
            layout = rf2_tracks.select_single_layout(track_dir, cache_root=root / "cache")
            track = rf2_cam_gen.parse_aiw_main_branch(layout.aiw_path)

            def _cam_block(ctype: str, name: str, group_mask: int, idx: int) -> str:
                p = track.pts[idx % len(track.pts)]
                return (
                    f"{ctype}={name}\n{{\n"
                    f"  Fov=(35.0, 35.0)\n"
                    f"  Clear=FALSE\n"
                    f"  Color=(0, 0, 0)\n"
                    f"  Groups={group_mask}\n"
                    f"  Position=({-p[0]:.3f}, {-(p[1] + 2.0):.3f}, {-p[2]:.3f})\n"
                    f"  ActivationLocation=({-p[0]:.3f}, {-p[1]:.3f}, {-p[2]:.3f})\n"
                    f"  ActivationRadius=(14.0)\n"
                    f"}}\n"
                )

            blocks = [_cam_block("TrackingCam", f"TRACKING1_{i:03d}", 1, i) for i in range(1, 501)]
            blocks.extend(_cam_block("TrackingCam", f"TRACKING2_{i:03d}", 2, i) for i in range(1, 16))
            blocks.extend(_cam_block("StaticCam", f"STATIC2_{i:03d}", 2, 20 + i) for i in range(1, 3))

            cam_path = root / "limit_test.cam"
            cam_path.write_text("// header\n" + "\n".join(blocks), encoding="latin-1")

            audit = rf2_cam_gen.audit_cam_group(cam_path, track, group_bit=2)
            self.assertEqual(audit["file_tracking_cams_total"], 515)
            self.assertEqual(audit["file_static_cams_total"], 2)
            self.assertEqual(audit["file_tracking_limit"], 512)
            self.assertEqual(audit["tracking_cams_over_limit"], 3)
            self.assertEqual(audit["ignored_tracking_cams"], ["TRACKING2_013", "TRACKING2_014", "TRACKING2_015"])

            new_g2 = [
                rf2_cam_gen.PlacedCam(
                    name=f"TRACKING2_{i:03d}",
                    cam_type="TrackingCam",
                    group=2,
                    groups_mask=2,
                    pos=track.pts[i % len(track.pts)] + np.array([0.0, 2.0, 0.0]),
                    aim=track.pts[i % len(track.pts)],
                    act_pos=track.pts[i % len(track.pts)],
                    act_radius=14.0,
                    act_wp=i % len(track.pts),
                    seg_start_wp=0,
                    seg_end_wp=1,
                    fov_min=35.0,
                    fov_max=35.0,
                    flags1=0,
                    tracking_rate=10.0,
                    tier="bank",
                    dy_ground=2.0,
                    dy_road=2.0,
                    horiz_dist=5.0,
                    vis_span_m=100.0,
                    hairpin_clearance=50.0,
                    is_hairpin=False,
                    is_village=False,
                )
                for i in range(1, 16)
            ]
            out_cam = root / "limit_out.cam"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rf2_cam_gen.write_cam_file(cam_path, out_cam, new_g2, target_group=2)
            out_log = buf.getvalue()
            self.assertIn("tracking_total=515/512 | static_total=0", out_log)
            self.assertIn("WARNING: total TrackingCam count (515) exceeds rFactor 2's 512 limit by 3", out_log)
            self.assertIn("from TRACKING2_013 onward", out_log)

    def test_swap_risk_detector_clean_hairpin_nearswap_shadowed_and_repeated_points(self) -> None:
        # Build a synthetic closed loop with a tight U-turn switchback where opposite legs are 18 m apart
        # Leg 1: x in [0..200], z = 0 (20 wps @ 10 m)
        # Hairpin arc around x = 200 -> 200, z: 0 -> 18
        # Leg 2: x in [190..0], z = 18 (20 wps @ 10 m)
        # Return arc back to (0, 0) via z = 100 so return is far away
        pts_list: list[list[float]] = []
        for i in range(21):
            pts_list.append([float(i * 10), 0.0, 0.0])
        for a in np.linspace(-np.pi * 0.5, np.pi * 0.5, 7)[1:-1]:
            pts_list.append([200.0 + 9.0 * float(np.cos(a)), 0.0, 9.0 + 9.0 * float(np.sin(a))])
        for i in range(20, -1, -1):
            pts_list.append([float(i * 10), 0.0, 18.0])
        for a in np.linspace(np.pi * 0.5, 1.5 * np.pi, 11)[1:-1]:
            pts_list.append([0.0 + 45.0 * float(np.cos(a)), 0.0, 54.0 + 45.0 * float(np.sin(a))])

        pts = np.asarray(pts_list, dtype=np.float64)
        n = len(pts)
        diffs = np.roll(pts, -1, axis=0) - pts
        seg_len = np.linalg.norm(diffs, axis=1)
        s_arr = np.concatenate([[0.0], np.cumsum(seg_len[:-1])])
        tang = diffs / np.maximum(seg_len[:, None], 1e-6)
        lat = np.column_stack([-tang[:, 2], np.zeros(n), tang[:, 0]])
        width = np.tile(np.array([4.5, 4.5, 6.5, 6.5]), (n, 1))
        track = rf2_cam_gen.AIWTrack(
            pts=pts,
            perp=lat.copy(),
            normal=np.tile(np.array([0.0, 1.0, 0.0]), (n, 1)),
            width=width,
            dwidth=np.tile(np.array([5.5, 5.5, 4.0, 4.0]), (n, 1)),
            tang=tang,
            lat_left=lat,
            s=s_arr,
            total_len=float(np.sum(seg_len)),
            wp_step_m=float(np.mean(seg_len)),
            kappa=np.zeros(n),
            is_hairpin=np.zeros(n, dtype=bool),
        )

        # 1. Clean well-spaced cameras along the loop (apex covers U-turn, return covers backstretch)
        clean_wps = [23, 52]
        clean_anchors = [
            {"cam_idx": idx, "camera": f"CAM_{idx}", "point_idx": 0, "pos": pts[wp], "radius": 10.0, "wp_idx": wp}
            for idx, wp in enumerate(clean_wps)
        ]
        res_clean = rf2_cam_gen.analyze_activation_swap_risks(track, clean_anchors)
        self.assertEqual(res_clean["swap_risk_point_count"], 0, res_clean)

        # 2. Hairpin ping-pong (A on leg 1 with huge radius grabs leg 2 past B -> A -> B -> A)
        ping_anchors = [
            {"cam_idx": 0, "camera": "CAM_A", "point_idx": 0, "pos": pts[10], "radius": 60.0, "wp_idx": 10},
            {"cam_idx": 1, "camera": "CAM_B", "point_idx": 0, "pos": pts[23], "radius": 14.0, "wp_idx": 23},
            {"cam_idx": 2, "camera": "CAM_C", "point_idx": 0, "pos": pts[41], "radius": 10.0, "wp_idx": 41},
            {"cam_idx": 3, "camera": "CAM_D", "point_idx": 0, "pos": pts[52], "radius": 10.0, "wp_idx": 52},
        ]
        res_ping = rf2_cam_gen.analyze_activation_swap_risks(track, ping_anchors)
        self.assertGreaterEqual(res_ping["swap_risk_camera_count"], 2)
        by_cam = {d["camera"]: d for d in res_ping["all_details"]}
        self.assertIn("CAM_A", by_cam)
        self.assertIn("CAM_B", by_cam)
        self.assertIn("swap", by_cam["CAM_A"]["reasons"])
        self.assertIn("CAM_B", by_cam["CAM_A"]["peers"])

        # 3. Borderline near-swap (<= 2.0 m margin without exact flip)
        # At leg 2 wp 36 (x=100, z=18), distance to pts[10] (x=100, z=0) is 18.0 m.
        # Put CAM_B at wp 23 (x=209, z=9 -> far from wp 36) and CAM_C at wp 36 (x=100, z=18) with radius 10.0 -> score at wp 36 is -10.0.
        # Give CAM_A at wp 10 (x=100, z=0) radius 27.0 -> score at wp 36 is 18.0 - 27.0 = -9.0 (within 1.0 m of -10.0, no exact flip!)
        near_anchors = [
            {"cam_idx": 0, "camera": "CAM_A", "point_idx": 0, "pos": pts[10], "radius": 27.0, "wp_idx": 10},
            {"cam_idx": 1, "camera": "CAM_B", "point_idx": 0, "pos": pts[23], "radius": 14.0, "wp_idx": 23},
            {"cam_idx": 2, "camera": "CAM_C", "point_idx": 0, "pos": pts[36], "radius": 10.0, "wp_idx": 36},
            {"cam_idx": 3, "camera": "CAM_D", "point_idx": 0, "pos": pts[52], "radius": 10.0, "wp_idx": 52},
        ]
        res_near = rf2_cam_gen.analyze_activation_swap_risks(track, near_anchors)
        by_near = {d["camera"]: d for d in res_near["all_details"]}
        self.assertIn("CAM_A", by_near)
        self.assertIn("near-swap", by_near["CAM_A"]["reasons"])
        self.assertIn("CAM_C", by_near)
        self.assertIn("CAM_A", by_near["CAM_C"]["peers"])

        # 4. Shadowed camera (CAM_A with huge radius completely swallows CAM_B)
        shad_anchors = [
            {"cam_idx": 0, "camera": "CAM_A", "point_idx": 0, "pos": pts[10], "radius": 90.0, "wp_idx": 10},
            {"cam_idx": 1, "camera": "CAM_B", "point_idx": 0, "pos": pts[12], "radius": 5.0, "wp_idx": 12},
            {"cam_idx": 2, "camera": "CAM_C", "point_idx": 0, "pos": pts[45], "radius": 10.0, "wp_idx": 45},
        ]
        res_shad = rf2_cam_gen.analyze_activation_swap_risks(track, shad_anchors)
        by_shad = {d["camera"]: d for d in res_shad["all_details"]}
        self.assertIn("CAM_B", by_shad)
        self.assertIn("shadowed", by_shad["CAM_B"]["reasons"])
        self.assertIn("CAM_A", by_shad["CAM_B"]["peers"])

        # 5. Repeated activation points on same camera: clean when separated, and only offending point flagged on swap
        rep_clean = [
            {"cam_idx": 0, "camera": "CAM_X", "point_idx": 0, "pos": pts[23], "radius": 10.0, "wp_idx": 23},
            {"cam_idx": 1, "camera": "CAM_Y", "point_idx": 0, "pos": pts[52], "radius": 10.0, "wp_idx": 52},
            {"cam_idx": 0, "camera": "CAM_X", "point_idx": 1, "pos": pts[25], "radius": 10.0, "wp_idx": 25},
        ]
        self.assertEqual(rf2_cam_gen.analyze_activation_swap_risks(track, rep_clean)["swap_risk_point_count"], 0)

        rep_swap = [
            {"cam_idx": 0, "camera": "CAM_X", "point_idx": 0, "pos": pts[10], "radius": 60.0, "wp_idx": 10},
            {"cam_idx": 1, "camera": "CAM_Y", "point_idx": 0, "pos": pts[23], "radius": 14.0, "wp_idx": 23},
            {"cam_idx": 2, "camera": "CAM_Z", "point_idx": 0, "pos": pts[41], "radius": 10.0, "wp_idx": 41},
            {"cam_idx": 0, "camera": "CAM_X", "point_idx": 1, "pos": pts[52], "radius": 10.0, "wp_idx": 52},
        ]
        res_rep = rf2_cam_gen.analyze_activation_swap_risks(track, rep_swap)
        flagged_pts = {(d["camera"], d["point"]) for d in res_rep["all_details"]}
        self.assertIn(("CAM_X", 1), flagged_pts)
        self.assertIn(("CAM_Y", 1), flagged_pts)
        self.assertNotIn(("CAM_X", 2), flagged_pts)

    def test_studio_swap_risk_ui_markers_and_audit_fields(self) -> None:
        html = rf2_cam_viewer.render_studio_html(rf2_cam_viewer.empty_studio_payload())
        for marker in (
            "btnFilterSwap",
            "ovSwapWarn",
            "updateSwapRisk",
            "track_wp_lr_off",
            "SWAP_NEAR_MARGIN_M",
            "b-swap",
            "Pulsing Red=Swap Risk",
            "btnSaveDraft",
            "btnDiscardDraft",
            "btnUndo",
            "btnRedo",
            "btnRedo3d",
            "getCameraWorldPos",
            "undoStudio",
            "redoStudio",
            "saveStudioEdits",
        ):
            self.assertIn(marker, html)
        self.assertNotIn("btnSaveOv", html)

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            track_dir, _ = _build_synthetic_circuit(root)
            layout = rf2_tracks.select_single_layout(track_dir, cache_root=root / "cache")
            track = rf2_cam_gen.parse_aiw_main_branch(layout.aiw_path)
            audit = rf2_cam_gen.audit_cam_group(layout.cam_path, track, group_bit=2)
            self.assertIn("swap_risk_point_count", audit)
            self.assertIn("swap_risk_camera_count", audit)
            self.assertIn("swap_risk_cameras", audit)
            self.assertIn("swap_risk_details", audit)

    def test_studio_save_draft_auto_restore_discard_and_apply_clears_draft(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            rf2_root = root / "MockRF2"
            moddev_loc = rf2_root / "ModDev" / "Locations"
            track_dir, layout_dir = _build_synthetic_circuit(moddev_loc)
            cam_file = layout_dir / "CIRCUIT_A.cam"
            orig_cam_bytes = cam_file.read_bytes()

            files = {
                p.name: p.read_bytes()
                for p in list(layout_dir.glob("*")) + list((track_dir / "Assets" / "GMT").glob("*.gmt"))
                if p.is_file()
            }
            mas_file = rf2_root / "Installed" / "Locations" / "PackedBeta" / "1.0" / "PACKED.mas"
            rf2_tracks.create_simple_mas(mas_file, files)
            orig_mas_bytes = mas_file.read_bytes()

            session = rf2_cam_viewer.ViewerSession(
                html_path=None,
                geom=None,
                active_group=2,
                cache_root=root / "cache",
            )
            srv = rf2_cam_viewer.create_viewer_server(None, None, host="127.0.0.1", port=0, session=session)
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
                load_req = json.dumps({"track_path": str(track_dir), "layout": "CIRCUIT_A", "group": 1}).encode("utf-8")
                conn.request("POST", "/api/load-track", body=load_req, headers={"Content-Type": "application/json"})
                loaded = json.loads(conn.getresponse().read())
                self.assertTrue(loaded["loaded"])
                self.assertFalse(loaded["has_draft"])
                orig_count = len(loaded["cams"])
                self.assertGreaterEqual(orig_count, 1)

                # Edit a camera & save studio draft: must write studio_edits.json without modifying .cam
                edited_cams = json.loads(json.dumps(loaded["cams"]))
                first_name = edited_cams[0]["name"]
                edited_cams[0]["activation_points"][0]["rad"] = 19.5
                draft_ov = {first_name: {"dx": 5.0, "dy": 1.2, "dz": -2.0, "activation_points": edited_cams[0]["activation_points"]}}
                save_req = json.dumps({"group": 1, "cameras": edited_cams, "overrides": draft_ov}).encode("utf-8")
                conn.request("POST", "/api/save-draft", body=save_req, headers={"Content-Type": "application/json"})
                saved = json.loads(conn.getresponse().read())
                self.assertTrue(saved["ok"])
                self.assertTrue(saved["has_draft"])
                self.assertTrue(pathlib.Path(saved["draft_path"]).exists())
                self.assertEqual(cam_file.read_bytes(), orig_cam_bytes)

                # Re-load track -> auto-restores saved draft
                conn.request("POST", "/api/load-track", body=load_req, headers={"Content-Type": "application/json"})
                reloaded = json.loads(conn.getresponse().read())
                self.assertTrue(reloaded["has_draft"])
                self.assertEqual(reloaded["overrides"][first_name]["dx"], 5.0)
                self.assertEqual(reloaded["cams"][0]["activation_points"][0]["rad"], 19.5)

                # Discard draft -> deletes draft and reverts to on-disk .cam
                conn.request("POST", "/api/discard-draft", body=json.dumps({"group": 1}).encode("utf-8"), headers={"Content-Type": "application/json"})
                discarded = json.loads(conn.getresponse().read())
                self.assertTrue(discarded["ok"])
                self.assertFalse(discarded["has_draft"])
                self.assertEqual(discarded["overrides"], {})
                self.assertEqual(len(discarded["cams"]), orig_count)

                # Save draft again, then Apply & Save .CAM -> clears draft and bakes positions
                conn.request("POST", "/api/save-draft", body=save_req, headers={"Content-Type": "application/json"})
                self.assertTrue(json.loads(conn.getresponse().read())["has_draft"])
                ap_req = json.dumps({"group": 1, "cameras": edited_cams, "overrides": draft_ov}).encode("utf-8")
                conn.request("POST", "/api/apply", body=ap_req, headers={"Content-Type": "application/json"})
                applied = json.loads(conn.getresponse().read())
                self.assertTrue(applied["ok"])
                self.assertFalse(applied["has_draft"])
                self.assertIn("cams", applied)

                # Also verify .MAS track draft + apply never mutates .mas
                mas_load = json.dumps({"track_path": str(mas_file.parent), "layout": "CIRCUIT_A", "group": 1}).encode("utf-8")
                conn.request("POST", "/api/load-track", body=mas_load, headers={"Content-Type": "application/json"})
                mas_loaded = json.loads(conn.getresponse().read())
                self.assertEqual(mas_loaded["source_kind"], "mas")
                mas_save = json.dumps({"group": 1, "cameras": mas_loaded["cams"], "overrides": {mas_loaded["cams"][0]["name"]: {"dx": 3.0}}}).encode("utf-8")
                conn.request("POST", "/api/save-draft", body=mas_save, headers={"Content-Type": "application/json"})
                mas_saved = json.loads(conn.getresponse().read())
                self.assertTrue(mas_saved["ok"])
                self.assertTrue(mas_saved["has_draft"])
                self.assertEqual(mas_file.read_bytes(), orig_mas_bytes)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_resolve_activation_swap_risks_radius_hairpin_peer_expansion_and_los(self) -> None:
        # 1. Hairpin switchback loop (36 m apart)
        pts_list: list[list[float]] = []
        for i in range(21):
            pts_list.append([float(i * 10), 0.0, 0.0])
        for a in np.linspace(-np.pi * 0.5, np.pi * 0.5, 7)[1:-1]:
            pts_list.append([200.0 + 18.0 * float(np.cos(a)), 0.0, 18.0 + 18.0 * float(np.sin(a))])
        for i in range(20, -1, -1):
            pts_list.append([float(i * 10), 0.0, 36.0])
        for a in np.linspace(np.pi * 0.5, 1.5 * np.pi, 11)[1:-1]:
            pts_list.append([0.0 + 45.0 * float(np.cos(a)), 0.0, 72.0 + 45.0 * float(np.sin(a))])

        pts = np.asarray(pts_list, dtype=np.float64)
        n = len(pts)
        diffs = np.roll(pts, -1, axis=0) - pts
        seg_len = np.linalg.norm(diffs, axis=1)
        s_arr = np.concatenate([[0.0], np.cumsum(seg_len[:-1])])
        tang = diffs / np.maximum(seg_len[:, None], 1e-6)
        lat = np.column_stack([-tang[:, 2], np.zeros(n), tang[:, 0]])
        track = rf2_cam_gen.AIWTrack(
            pts=pts,
            perp=lat.copy(),
            normal=np.tile(np.array([0.0, 1.0, 0.0]), (n, 1)),
            width=np.tile(np.array([4.5, 4.5, 6.5, 6.5]), (n, 1)),
            dwidth=np.tile(np.array([5.5, 5.5, 4.0, 4.0]), (n, 1)),
            tang=tang,
            lat_left=lat,
            s=s_arr,
            total_len=float(np.sum(seg_len)),
            wp_step_m=float(np.mean(seg_len)),
            kappa=np.zeros(n),
            is_hairpin=np.zeros(n, dtype=bool),
        )

        # Case A: Radius-only fix on a hairpin (CAM_A has oversized radius=60 causing ping-pong with CAM_B)
        anchors_rad = [
            {"cam_idx": 0, "camera": "CAM_A", "point_idx": 0, "pos": pts[10], "radius": 60.0, "wp_idx": 10, "cam_pos": pts[10] + np.array([0.0, 2.0, -5.0])},
            {"cam_idx": 1, "camera": "CAM_B", "point_idx": 0, "pos": pts[23], "radius": 14.0, "wp_idx": 23, "cam_pos": pts[23] + np.array([5.0, 2.0, 0.0])},
            {"cam_idx": 2, "camera": "CAM_C", "point_idx": 0, "pos": pts[36], "radius": 14.0, "wp_idx": 36, "cam_pos": pts[36] + np.array([0.0, 2.0, 5.0])},
            {"cam_idx": 3, "camera": "CAM_D", "point_idx": 0, "pos": pts[52], "radius": 10.0, "wp_idx": 52, "cam_pos": pts[52] + np.array([-5.0, 2.0, 0.0])},
        ]
        # Verify CAM_A is initially in swap risk, and resolve_activation_swap_risks clears it without moving cam_pos
        res_a = rf2_cam_gen.resolve_activation_swap_risks(track, anchors_rad, {"CAM_A"})
        self.assertTrue(res_a["resolved"], res_a)
        self.assertEqual(res_a["remaining_conflicts"], 0)
        self.assertIn("CAM_A", res_a["adjusted_cameras"])

        # Case B: Peer expansion when moving only 1 camera cannot clear a tight conflict
        # Put CAM_A at wp 10 (x=100, z=0, r=45) so it grabs leg 2, and CAM_C at wp 31 (x=150, z=36, r=14).
        # Selecting only CAM_A triggers peer expansion if needed and resolves to 0 conflicts.
        anchors_peer = [
            {"cam_idx": 0, "camera": "CAM_A", "point_idx": 0, "pos": pts[10], "radius": 45.0, "wp_idx": 10, "cam_pos": pts[10] + np.array([0.0, 2.0, -5.0])},
            {"cam_idx": 1, "camera": "CAM_B", "point_idx": 0, "pos": pts[23], "radius": 14.0, "wp_idx": 23, "cam_pos": pts[23] + np.array([5.0, 2.0, 0.0])},
            {"cam_idx": 2, "camera": "CAM_C", "point_idx": 0, "pos": pts[31], "radius": 14.0, "wp_idx": 31, "cam_pos": pts[31] + np.array([0.0, 2.0, 5.0])},
            {"cam_idx": 3, "camera": "CAM_D", "point_idx": 0, "pos": pts[52], "radius": 10.0, "wp_idx": 52, "cam_pos": pts[52] + np.array([-5.0, 2.0, 0.0])},
        ]
        res_b = rf2_cam_gen.resolve_activation_swap_risks(track, anchors_peer, {"CAM_A"})
        self.assertTrue(res_b["resolved"], res_b)
        self.assertEqual(res_b["remaining_conflicts"], 0)
        # Apply updates and confirm chronological route order is preserved
        by_cam = {(u["camera"], u["point_idx"]): u for u in res_b["updates"]}
        updated_anchors = []
        for a in anchors_peer:
            u = by_cam.get((a["camera"], a["point_idx"]))
            updated_anchors.append({**a, "wp_idx": u["act_wp"] if u else a["wp_idx"], "pos": np.asarray(u["act"]) if u else a["pos"], "radius": u["rad"] if u else a["radius"]})
        self.assertEqual(rf2_cam_gen.analyze_activation_swap_risks(track, updated_anchors)["swap_risk_point_count"], 0)

    def test_studio_resolve_swaps_endpoint_and_ui_markers(self) -> None:
        html = rf2_cam_viewer.render_studio_html(rf2_cam_viewer.empty_studio_payload())
        for marker in (
            "btnResolveSwap",
            "btnBulkResolveSwap",
            "autoResolveSelectedSwaps",
            "applyLiveCameraGround",
            "_live_ground_y",
        ):
            self.assertIn(marker, html)

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            track_dir, _ = _build_synthetic_circuit(root)
            session = rf2_cam_viewer.ViewerSession(html_path=None, geom=None, active_group=2, cache_root=root / "cache")
            srv = rf2_cam_viewer.create_viewer_server(None, None, host="127.0.0.1", port=0, session=session)
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
                conn.request("POST", "/api/load-track", body=json.dumps({"track_path": str(track_dir), "layout": "CIRCUIT_A", "group": 2}).encode("utf-8"), headers={"Content-Type": "application/json"})
                _ = json.loads(conn.getresponse().read())
                conn.request("POST", "/api/regenerate", body=json.dumps({"group": 2, "preset": "spectator", "scope": "full", "target_count": 6}).encode("utf-8"), headers={"Content-Type": "application/json"})
                reg = json.loads(conn.getresponse().read())
                cams = reg["cams"]
                # Force a huge radius on cams[0] to create a swap risk, then call /api/resolve-swaps
                cams[0]["activation_points"][0]["rad"] = 85.0
                req = json.dumps({"group": 2, "cameras": cams, "overrides": {}, "target_cameras": [cams[0]["name"]]}).encode("utf-8")
                conn.request("POST", "/api/resolve-swaps", body=req, headers={"Content-Type": "application/json"})
                res = json.loads(conn.getresponse().read())
                self.assertTrue(res["ok"])
                self.assertTrue(res["resolved"])
                self.assertEqual(res["remaining_conflicts"], 0)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_studio_bulk_culling_distance_js_behavior(self) -> None:
        def _cam(idx: int, name: str, clip_far: float) -> dict:
            return {
                "idx": idx,
                "name": name,
                "type": "TrackingCam",
                "group": 2,
                "groups_mask": 2,
                "pos": [float(idx * 20), 3.0, 10.0],
                "aim": [float(idx * 20), 0.85, 0.0],
                "act": [float(idx * 20), 0.0, 0.0],
                "rad": 14.0,
                "act_wp": idx * 2,
                "seg_s": idx * 2,
                "seg_e": idx * 2 + 1,
                "activation_points": [{"act": [float(idx * 20), 0.0, 0.0], "rad": 14.0, "act_wp": idx * 2, "seg_s": idx * 2, "seg_e": idx * 2 + 1, "span_m": 40.0}],
                "km": round(idx * 0.05, 3),
                "fov": 32.0,
                "fov_min": 32.0,
                "min_fov": 5.0,
                "max_zoom": 0.10,
                "clip_near": 0.5,
                "clip_far": clip_far,
                "flags1": 0,
                "tier": "bank",
                "dy_g": 3.0,
                "dy_r": 3.0,
                "h_dist": 10.0,
                "vis_m": 40.0,
                "hp_clr": 50.0,
                "is_hp": False,
                "is_vil": False,
                "fol_hits": 0,
                "mov_rate": 0.0,
                "anchors": [],
                "ctrl_pts": [],
            }

        payload = {
            **rf2_cam_viewer.empty_studio_payload(2),
            "loaded": True,
            "n_wp": 10,
            "step": 1,
            "wp_step_m": 10.0,
            "track_len_m": 100.0,
            "track_len_exact_m": 100.0,
            "track_xyz": [[float(i * 10), 0.0, 0.0] for i in range(10)],
            "track_wp_xyz": [[float(i * 10), 0.0, 0.0] for i in range(10)],
            "track_s": [float(i * 10) for i in range(10)],
            "track_hp": [False] * 10,
            "crowd_xyz": [],
            "cams": [_cam(0, "CAM_A", 1450.0), _cam(1, "CAM_B", 1450.0), _cam(2, "CAM_C", 3500.0)],
            "group_counts": {"1": 0, "2": 3, "3": 0, "4": 0},
        }
        html = rf2_cam_viewer.render_studio_html(payload)
        self.assertIn('id="bkClipFar"', html)
        js_code = re.findall(r"<script>([\s\S]*?)</script>", html)[-1]
        node_exe = shutil.which("node")
        if not node_exe:
            self.skipTest("Node.js not available for studio JS DOM harness test")

        ids = sorted(set(re.findall(r'id="([^"]+)"', html)))
        harness = r"""
const assert = require("assert");
const vm = require("vm");
const fs = require("fs");

const [jsPath, idsJson] = process.argv.slice(2);
const ids = JSON.parse(idsJson);
const jsCode = fs.readFileSync(jsPath, "utf8");

function makeClassList() {
  const s = new Set();
  return {
    add: (...a) => a.forEach(x => s.add(x)),
    remove: (...a) => a.forEach(x => s.delete(x)),
    toggle: (x, f) => (f === undefined ? (s.has(x) ? (s.delete(x), false) : (s.add(x), true)) : (f ? s.add(x) : s.delete(x), !!f)),
    contains: x => s.has(x),
  };
}
const ctx2d = new Proxy({}, { get: (_t, prop) => (prop === "measureText" ? () => ({ width: 10 }) : () => {}) });
function makeEl(id = "", extra = {}) {
  const listeners = {};
  const el = {
    id,
    value: "",
    placeholder: "",
    checked: false,
    indeterminate: false,
    disabled: false,
    textContent: "",
    innerHTML: "",
    width: 800,
    height: 600,
    clientWidth: 800,
    clientHeight: 600,
    style: {},
    dataset: {},
    validity: { badInput: false },
    customError: "",
    reportedInvalidCount: 0,
    classList: makeClassList(),
    setCustomValidity(msg) { this.customError = String(msg || ""); },
    reportValidity() { if (this.customError) this.reportedInvalidCount += 1; return !this.customError; },
    addEventListener(ev, fn) { (listeners[ev] = listeners[ev] || []).push(fn); },
    dispatch(ev, payload = {}) {
      for (const fn of (listeners[ev] || [])) fn({ target: el, preventDefault() {}, stopPropagation() {}, ...payload });
    },
    querySelectorAll() { return []; },
    querySelector() { return null; },
    focus() {},
    parentElement: { getBoundingClientRect() { return { left: 0, top: 0, width: 800, height: 600 }; } },
    getBoundingClientRect() { return { left: 0, top: 0, width: 800, height: 600 }; },
    getContext(kind) { return kind === "2d" ? ctx2d : null; },
    ...extra,
  };
  return el;
}

const byId = {};
for (const id of ids) byId[id] = makeEl(id);
byId.bkDy.value = "0";
byId.fpHeightOff.value = "2.0";
byId.ovMinFov.value = "5";
byId.ovMaxZoom.value = "0.10";
byId.wzClipFar.value = "10000";

const grpChks = [1, 2, 3, 4].map(g => makeEl("", { dataset: { g: String(g) } }));
const bulkGrpChks = [1, 2, 3, 4].map(g => makeEl("", { dataset: { g: String(g) } }));
const tabBtns = [1, 2, 3, 4].map(g => makeEl("", { dataset: { group: String(g) } }));
const overlayGroupChks = [1, 2, 3, 4].map(g => byId[`chkG${g}`]);
const docListeners = {};
const winListeners = {};
const bodyEl = makeEl("body");

const sandbox = {
  console,
  Math, Number, String, Boolean, Array, Object, Set, Map, JSON, Date, Promise, Error,
  Float32Array, Uint8Array, parseInt, parseFloat, isNaN, isFinite,
  setTimeout: () => 1,
  clearTimeout: () => {},
  setInterval: () => 1,
  clearInterval: () => {},
  requestAnimationFrame: () => 1,
  performance: { now: () => 0 },
  fetch: async () => ({ ok: false, json: async () => ({}), arrayBuffer: async () => new ArrayBuffer(0) }),
  URL: { createObjectURL: () => "blob:mock" },
  Blob: function Blob() {},
  alert: () => {},
  confirm: () => true,
  location: { protocol: "file:" },
  localStorage: { getItem: () => null, setItem: () => {}, removeItem: () => {} },
  document: {
    body: bodyEl,
    fullscreenElement: null,
    getElementById: id => byId[id] || (byId[id] = makeEl(id)),
    querySelectorAll(sel) {
      if (sel === ".grp-chk") return grpChks;
      if (sel === ".bulk-grp-chk") return bulkGrpChks;
      if (sel === ".gbtn") return tabBtns;
      if (sel === ".overlay-bar input[id^='chkG']") return overlayGroupChks;
      return [];
    },
    querySelector: () => null,
    addEventListener: (ev, fn) => (docListeners[ev] = docListeners[ev] || []).push(fn),
  },
  window: null,
};
sandbox.window = sandbox;
sandbox.devicePixelRatio = 1;
sandbox.addEventListener = (ev, fn) => (winListeners[ev] = winListeners[ev] || []).push(fn);
sandbox.globalThis = sandbox;
vm.runInNewContext(jsCode + "\nglobalThis.__testState = () => ({ cams, overrides });", sandbox);
const state = () => sandbox.__testState();

// 1. Single selection hides bulkInspectorBody
assert.strictEqual(byId.inspectorBody.style.display, "block");
assert.strictEqual(byId.bulkInspectorBody.style.display, "none");

// 2. Mass-select CAM_A (1450) + CAM_B (1450) -> uniform placeholder "1450 (Keep)"
sandbox.handleCamClick(1, { ctrlKey: true }, false);
assert.strictEqual(byId.inspectorBody.style.display, "none");
assert.strictEqual(byId.bulkInspectorBody.style.display, "block");
assert.strictEqual(byId.bkClipFar.value, "");
assert.strictEqual(byId.bkClipFar.placeholder, "1450 (Keep)");

// 3. Add CAM_C (3500) -> mixed placeholder "Mixed (Keep)"
sandbox.handleCamClick(2, { ctrlKey: true }, false);
assert.strictEqual(byId.bkClipFar.placeholder, "Mixed (Keep)");
assert.strictEqual(byId.bkClipFar.value, "");

// 4. Leaving #bkClipFar blank while editing dY preserves existing clip_far values
byId.bkDy.value = "1.5";
byId.btnApplyBulk.dispatch("click");
assert.strictEqual(state().cams[0].clip_far, 1450);
assert.strictEqual(state().cams[1].clip_far, 1450);
assert.strictEqual(state().cams[2].clip_far, 3500);
assert.strictEqual(byId.bkClipFar.placeholder, "Mixed (Keep)");

// 5. Invalid values (<100, >1000000, badInput) trigger validity error & abort mutation
for (const bad of [{ value: "50", badInput: false }, { value: "2000000", badInput: false }, { value: "", badInput: true }]) {
  byId.bkClipFar.value = bad.value;
  byId.bkClipFar.validity.badInput = bad.badInput;
  byId.bkClipFar.customError = "";
  const prevReportCount = byId.bkClipFar.reportedInvalidCount;
  byId.btnApplyBulk.dispatch("click");
  assert.ok(byId.bkClipFar.customError.length > 0);
  assert.strictEqual(byId.bkClipFar.reportedInvalidCount, prevReportCount + 1);
  assert.strictEqual(state().cams[2].clip_far, 3500);
}
byId.bkClipFar.validity.badInput = false;
byId.bkClipFar.dispatch("input");
assert.strictEqual(byId.bkClipFar.customError, "");

// 6. Toggling group checkbox mid-edit keeps typed bkClipFar value; Apply updates all & resets
byId.bkClipFar.value = "4500";
bulkGrpChks[0].checked = true;
bulkGrpChks[0].dispatch("change");
assert.strictEqual(byId.bkClipFar.value, "4500");

byId.btnApplyBulk.dispatch("click");
for (const c of state().cams) {
  assert.strictEqual(c.clip_far, 4500);
  assert.strictEqual(state().overrides[c.name].clip_far, 4500);
}
assert.strictEqual(byId.bkClipFar.value, "");
assert.strictEqual(byId.bkClipFar.placeholder, "4500 (Keep)");

// 7. Undo restores mixed clip_far values and placeholder
byId.btnUndo.dispatch("click");
assert.strictEqual(state().cams[0].clip_far, 1450);
assert.strictEqual(state().cams[2].clip_far, 3500);
assert.strictEqual(byId.bkClipFar.placeholder, "Mixed (Keep)");

// 8. Selection change clears any typed bkClipFar value and updates single inspector on clear
byId.bkClipFar.value = "7777";
sandbox.handleCamClick(2, { ctrlKey: true }, false); // toggle CAM_C off -> CAM_A + CAM_B remain
assert.strictEqual(byId.bkClipFar.value, "");
assert.strictEqual(byId.bkClipFar.placeholder, "1450 (Keep)");
byId.btnClearSel.dispatch("click");
assert.strictEqual(byId.bulkInspectorBody.style.display, "none");
assert.strictEqual(byId.inspectorBody.style.display, "block");
assert.strictEqual(byId.ovClipFar.value, 1450);

// 9. Select All + boundary clip_far (100 and 1000000) + co-editing existing bulk properties
byId.btnSelectAll.dispatch("click");
assert.strictEqual(byId.bulkInspectorBody.style.display, "block");
assert.strictEqual(byId.bkClipFar.placeholder, "Mixed (Keep)");
byId.bkType.value = "StaticCam";
byId.bkClipFar.value = "100";
byId.btnApplyBulk.dispatch("click");
for (const c of state().cams) {
  assert.strictEqual(c.type, "StaticCam");
  assert.strictEqual(c.clip_far, 100);
}
assert.strictEqual(byId.bkClipFar.placeholder, "100 (Keep)");

byId.bkClipFar.value = "1000000";
byId.btnApplyBulk.dispatch("click");
for (const c of state().cams) {
  assert.strictEqual(c.clip_far, 1000000);
}
assert.strictEqual(byId.bkClipFar.placeholder, "1000000 (Keep)");
"""
        with tempfile.TemporaryDirectory() as td:
            td_path = pathlib.Path(td)
            js_file = td_path / "studio.js"
            harness_file = td_path / "harness.js"
            js_file.write_text(js_code, encoding="utf-8")
            harness_file.write_text(harness, encoding="utf-8")
            chk = subprocess.run([node_exe, "--check", str(js_file)], capture_output=True, text=True)
            self.assertEqual(chk.returncode, 0, chk.stderr)
            run = subprocess.run(
                [node_exe, str(harness_file), str(js_file), json.dumps(ids)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(run.returncode, 0, run.stdout + "\n" + run.stderr)

    def test_studio_defaults_to_group1_and_multi_group_save_apply_discard(self) -> None:
        # 1. Verify default active_group=1 across empty_studio_payload, rendered HTML, and ViewerSession
        empty_payload = rf2_cam_viewer.empty_studio_payload()
        self.assertEqual(empty_payload["active_group"], 1)
        empty_html = rf2_cam_viewer.render_studio_html(empty_payload)
        self.assertIn("ACTIVE: GROUP 1", empty_html)
        default_session = rf2_cam_viewer.ViewerSession()
        self.assertEqual(default_session.active_group, 1)

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            moddev_loc = root / "MockRF2" / "ModDev" / "Locations"
            track_dir, layout_dir = _build_synthetic_circuit(moddev_loc)
            cam_file = layout_dir / "CIRCUIT_A.cam"
            cam_txt = cam_file.read_text(encoding="latin-1")

            def _cam_block(name: str, group_bit: int, x: float) -> str:
                return (
                    f"TrackingCam={name}\n{{\n"
                    f"  Position=({x:.6f}, 3.500000, 0.000000)\n"
                    f"  Orientation=(0.000000, 0.000000, 0.000000)\n"
                    f"  Fov=(36.000000, 36.000000)\n"
                    f"  Clear=TRUE\n"
                    f"  Color=(255, 255, 255)\n"
                    f"  ClipPlanes=(0.500000, 1200.000000)\n"
                    f"  LODMultiplier=(1.000000)\n"
                    f"  Size=(1.000000, 1.000000)\n"
                    f"  Center=(0.000000, 0.000000)\n"
                    f"  MipmapLODBias=(0.000000)\n"
                    f"  Flags1=(0)\n"
                    f"  Flags2=(0)\n"
                    f"  ActivationLocation=(-60.000000, 0.000000, 100.000000)\n"
                    f"  ActivationRadius=(14.000000)\n"
                    f"  TrackingRate=(18.000000)\n"
                    f"  Groups={group_bit}\n"
                    f"}}\n"
                )

            cam_file.write_text(
                cam_txt.rstrip()
                + "\n"
                + _cam_block("CAM_G2_TEST", 2, -62.0)
                + _cam_block("CAM_G3_TEST", 4, -64.0)
                + _cam_block("CAM_G4_KEEP", 8, -68.0),
                encoding="latin-1",
            )
            orig_cam_bytes = cam_file.read_bytes()

            session = rf2_cam_viewer.ViewerSession(cache_root=root / "cache")
            loaded = session.load_track(track_dir, layout_filter="CIRCUIT_A")
            self.assertEqual(loaded["active_group"], 1)

            srv = rf2_cam_viewer.create_viewer_server(None, None, host="127.0.0.1", port=0, session=session)
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)

                def _req(method: str, path: str, body: dict | None = None) -> dict:
                    raw = json.dumps(body).encode("utf-8") if body is not None else None
                    hdr = {"Content-Type": "application/json"} if body is not None else {}
                    conn.request(method, path, body=raw, headers=hdr)
                    resp = conn.getresponse()
                    return json.loads(resp.read())

                g1_cams = _req("GET", "/api/group-cameras?group=1")["cams"]
                g2_cams = _req("GET", "/api/group-cameras?group=2")["cams"]
                g3_cams = _req("GET", "/api/group-cameras?group=3")["cams"]
                orig_g1_clip = g1_cams[0]["clip_far"]
                self.assertEqual(g2_cams[0]["name"], "CAM_G2_TEST")
                self.assertEqual(g3_cams[0]["name"], "CAM_G3_TEST")

                # 2. Save multi-group draft (G1 + G2) without touching .cam
                g1_edit = json.loads(json.dumps(g1_cams))
                g2_edit = json.loads(json.dumps(g2_cams))
                g1_edit[0]["clip_far"] = 2222.0
                g2_edit[0]["clip_far"] = 3333.0
                saved = _req(
                    "POST",
                    "/api/save-draft",
                    {
                        "active_group": 2,
                        "groups": {
                            "1": {"cameras": g1_edit, "overrides": {g1_edit[0]["name"]: {"clip_far": 2222.0}}},
                            "2": {"cameras": g2_edit, "overrides": {g2_edit[0]["name"]: {"clip_far": 3333.0}}},
                        },
                    },
                )
                self.assertTrue(saved["ok"])
                self.assertEqual(saved["saved_groups"], [1, 2])
                self.assertEqual(saved["draft_groups"], [1, 2])
                self.assertTrue(saved["draft_meta_by_group"]["1"]["has_draft"])
                self.assertTrue(saved["draft_meta_by_group"]["2"]["has_draft"])
                self.assertEqual(cam_file.read_bytes(), orig_cam_bytes)

                # 3. Discard ONLY active group (G1) leaves G2 draft intact
                disc1 = _req("POST", "/api/discard-draft", {"group": 1})
                self.assertTrue(disc1["ok"])
                self.assertFalse(disc1["has_draft"])
                self.assertEqual(disc1["draft_groups"], [2])
                self.assertEqual(disc1["cams"][0]["clip_far"], orig_g1_clip)

                # 4. Re-save G1 + G2 drafts, then Discard All clears every group
                _req(
                    "POST",
                    "/api/save-draft",
                    {
                        "active_group": 1,
                        "groups": {
                            "1": {"cameras": g1_edit, "overrides": {g1_edit[0]["name"]: {"clip_far": 2222.0}}},
                            "2": {"cameras": g2_edit, "overrides": {g2_edit[0]["name"]: {"clip_far": 3333.0}}},
                        },
                    },
                )
                disc_all = _req("POST", "/api/discard-draft", {"all": True, "group": 1})
                self.assertTrue(disc_all["ok"])
                self.assertTrue(disc_all["all"])
                self.assertEqual(disc_all["draft_groups"], [])
                self.assertEqual(disc_all["draft_meta_by_group"], {})
                self.assertEqual(disc_all["cams"][0]["clip_far"], orig_g1_clip)

                # 5. Save G3 in studio_edits.json, edit G1+G2 in payload, keep G4 untouched, then Apply & Save .CAM
                g3_edit = json.loads(json.dumps(g3_cams))
                g3_edit[0]["clip_far"] = 4444.0
                _req(
                    "POST",
                    "/api/save-draft",
                    {"group": 3, "cameras": g3_edit, "overrides": {g3_edit[0]["name"]: {"clip_far": 4444.0}}},
                )
                g1_edit[0]["clip_far"] = 2500.0
                g2_edit[0]["clip_far"] = 3500.0
                applied = _req(
                    "POST",
                    "/api/apply",
                    {
                        "active_group": 2,
                        "groups": {
                            "1": {"cameras": g1_edit, "overrides": {g1_edit[0]["name"]: {"clip_far": 2500.0}}},
                            "2": {"cameras": g2_edit, "overrides": {g2_edit[0]["name"]: {"clip_far": 3500.0}}},
                        },
                    },
                )
                self.assertTrue(applied["ok"])
                self.assertEqual(applied["applied_groups"], [1, 2, 3])
                self.assertEqual(applied["draft_groups"], [])
                self.assertIsNotNone(applied["backup_path"])
                self.assertEqual(len(list((track_dir / "_backups").glob("*.bak"))), 1)

                layout = rf2_tracks.select_single_layout(track_dir, layout_filter="CIRCUIT_A", cache_root=root / "cache")
                track = rf2_cam_gen.parse_aiw_main_branch(layout.aiw_path)
                p1 = rf2_cam_gen.parse_cam_group_to_placed(cam_file, track, 1)
                p2 = rf2_cam_gen.parse_cam_group_to_placed(cam_file, track, 2)
                p3 = rf2_cam_gen.parse_cam_group_to_placed(cam_file, track, 3)
                p4 = rf2_cam_gen.parse_cam_group_to_placed(cam_file, track, 4)
                self.assertEqual(p1[0].clip_far, 2500.0)
                self.assertEqual(p2[0].clip_far, 3500.0)
                self.assertEqual(p3[0].clip_far, 4444.0)
                self.assertEqual(p4[0].name, "CAM_G4_KEEP")
                self.assertEqual(p4[0].clip_far, 1200.0)
                conn.close()
            finally:
                srv.shutdown()
                srv.server_close()

        # 6. Browser JS harness: default ACTIVE_GROUP=1, multi-group Save/Apply, and Discard Group vs Discard All
        node_exe = shutil.which("node")
        if not node_exe:
            self.skipTest("Node.js not available for studio JS multi-group test")

        def _make_cam(idx: int, name: str, grp: int, clip_far: float) -> dict:
            return {
                "idx": idx,
                "name": name,
                "type": "TrackingCam",
                "group": grp,
                "groups_mask": 1 << (grp - 1),
                "pos": [0.0, 2.0, 10.0],
                "aim": [0.0, 1.0, 0.0],
                "act": [float(idx * 20), 0.0, 0.0],
                "act_wp": idx * 2,
                "seg_s": 0,
                "seg_e": 1,
                "fov": 35.0,
                "fov_min": 35.0,
                "min_fov": 5.0,
                "max_zoom": 0.10,
                "flags1": 0,
                "mov_rate": 0.0,
                "rad": 14.0,
                "dy_g": 2.0,
                "dy_r": 2.0,
                "h_dist": 10.0,
                "km": 0.0,
                "vis_m": 20.0,
                "tier": "bank",
                "is_hp": False,
                "is_vil": False,
                "fol_hits": 0,
                "hp_clr": 50.0,
                "clip_near": 0.5,
                "clip_far": clip_far,
                "activation_points": [{"act": [float(idx * 20), 0.0, 0.0], "rad": 14.0, "act_wp": idx * 2, "seg_s": 0, "seg_e": 1, "span_m": 20.0}],
                "anchors": [],
                "ctrl_pts": [],
            }

        g1_list = [_make_cam(0, "G1_CAM", 1, 1500.0)]
        g2_list = [_make_cam(0, "G2_CAM", 2, 2500.0)]
        payload = {
            **rf2_cam_viewer.empty_studio_payload(),
            "loaded": True,
            "n_wp": 10,
            "step": 1,
            "wp_step_m": 10.0,
            "track_len_m": 100.0,
            "track_len_exact_m": 100.0,
            "track_xyz": [[float(i * 10), 0.0, 0.0] for i in range(10)],
            "track_wp_xyz": [[float(i * 10), 0.0, 0.0] for i in range(10)],
            "track_s": [float(i * 10) for i in range(10)],
            "track_hp": [False] * 10,
            "crowd_xyz": [],
            "cams": g1_list,
            "group_counts": {"1": 1, "2": 1, "3": 0, "4": 0},
        }
        html = rf2_cam_viewer.render_studio_html(payload)
        js_code = re.findall(r"<script>([\s\S]*?)</script>", html)[-1]
        ids = sorted(set(re.findall(r'id="([^"]+)"', html)))

        harness = r"""
const assert = require("assert");
const vm = require("vm");
const fs = require("fs");

const [jsPath, idsJson, g1Json, g2Json] = process.argv.slice(2);
const ids = JSON.parse(idsJson);
const g1Init = JSON.parse(g1Json);
const g2Init = JSON.parse(g2Json);
const jsCode = fs.readFileSync(jsPath, "utf8");

function makeClassList() {
  const s = new Set();
  return {
    add: (...a) => a.forEach(x => s.add(x)),
    remove: (...a) => a.forEach(x => s.delete(x)),
    toggle: (x, f) => (f === undefined ? (s.has(x) ? (s.delete(x), false) : (s.add(x), true)) : (f ? s.add(x) : s.delete(x), !!f)),
    contains: x => s.has(x),
  };
}
const ctx2d = new Proxy({}, { get: (_t, prop) => (prop === "measureText" ? () => ({ width: 10 }) : () => {}) });
function makeEl(id = "", extra = {}) {
  const listeners = {};
  const el = {
    id, value: "", placeholder: "", checked: false, indeterminate: false, disabled: false,
    textContent: "", innerHTML: "", width: 800, height: 600, clientWidth: 800, clientHeight: 600,
    style: {}, dataset: {}, validity: { badInput: false }, customError: "",
    classList: makeClassList(),
    setCustomValidity(msg) { this.customError = String(msg || ""); },
    reportValidity() { return !this.customError; },
    addEventListener(ev, fn) { (listeners[ev] = listeners[ev] || []).push(fn); },
    async dispatch(ev, payload = {}) {
      for (const fn of (listeners[ev] || [])) await fn({ target: el, preventDefault() {}, stopPropagation() {}, ...payload });
    },
    querySelectorAll() { return []; },
    querySelector() { return null; },
    focus() {},
    parentElement: { getBoundingClientRect() { return { left: 0, top: 0, width: 800, height: 600 }; } },
    getBoundingClientRect() { return { left: 0, top: 0, width: 800, height: 600 }; },
    getContext(kind) { return kind === "2d" ? ctx2d : null; },
    ...extra,
  };
  return el;
}

const byId = {};
for (const id of ids) byId[id] = makeEl(id);
byId.bkDy.value = "0";
byId.fpHeightOff.value = "2.0";
byId.ovMinFov.value = "5";
byId.ovMaxZoom.value = "0.10";
byId.wzClipFar.value = "10000";

const grpChks = [1, 2, 3, 4].map(g => makeEl("", { dataset: { g: String(g) } }));
const bulkGrpChks = [1, 2, 3, 4].map(g => makeEl("", { dataset: { g: String(g) } }));
const tabBtns = [1, 2, 3, 4].map(g => makeEl("", { dataset: { group: String(g) } }));
const gbtns = [1, 2, 3, 4].map(g => makeEl("", { dataset: { g: String(g) } }));
const overlayGroupChks = [1, 2, 3, 4].map(g => byId[`chkG${g}`]);
const fetchLog = [];
let confirmResult = true;

const sandbox = {
  console, Math, Number, String, Boolean, Array, Object, Set, Map, JSON, Date, Promise, Error,
  Float32Array, Uint8Array, parseInt, parseFloat, isNaN, isFinite,
  setTimeout: () => 1, clearTimeout: () => {}, setInterval: () => 1, clearInterval: () => {},
  requestAnimationFrame: () => 1, performance: { now: () => 0 },
  URL: { createObjectURL: () => "blob:mock" }, Blob: function Blob() {},
  alert: () => {}, confirm: () => confirmResult,
  location: { protocol: "http:" },
  localStorage: { getItem: () => null, setItem: () => {}, removeItem: () => {} },
  fetch: async (url, opts = {}) => {
    const body = opts.body ? JSON.parse(opts.body) : null;
    fetchLog.push({ url, body });
    if (url === "/api/switch-group") {
      const grp = body.group;
      return {
        ok: true,
        json: async () => ({
          active_group: grp,
          group_counts: { "1": 1, "2": 1, "3": 0, "4": 0 },
          cams: grp === 2 ? JSON.parse(JSON.stringify(g2Init)) : JSON.parse(JSON.stringify(g1Init)),
          overrides: {},
          has_draft: false,
          draft_saved_at: "",
          draft_groups: [],
          draft_meta_by_group: {},
        }),
      };
    }
    if (url === "/api/save-draft") {
      const savedGroups = Object.keys(body.groups || {}).map(Number).sort();
      const meta = {};
      for (const g of savedGroups) meta[String(g)] = { has_draft: true, saved_at: "2026-01-01" };
      return {
        ok: true,
        json: async () => ({
          ok: true,
          group: body.active_group,
          saved_groups: savedGroups,
          draft_path: "studio_edits.json",
          saved_at: "2026-01-01",
          has_draft: Boolean(meta[String(body.active_group)]),
          draft_saved_at: "2026-01-01",
          draft_groups: savedGroups,
          draft_meta_by_group: meta,
          group_counts: { "1": 1, "2": 1, "3": 0, "4": 0 },
        }),
      };
    }
    if (url === "/api/apply") {
      const appliedGroups = Object.keys(body.groups || {}).map(Number).sort();
      return {
        ok: true,
        json: async () => ({
          ok: true,
          mode: "loose",
          saved_path: "CIRCUIT_A.cam",
          applied_groups: appliedGroups,
          cams: body.groups[String(body.active_group)].cameras,
          has_draft: false,
          draft_saved_at: "",
          draft_groups: [],
          draft_meta_by_group: {},
          audit: { total_cams: 1, flightpath_count: 0, autozoom_enabled_count: 0, swap_risk_camera_count: 0, lines: { center: { missed: 0 } } },
          group_counts: { "1": 1, "2": 1, "3": 0, "4": 0 },
        }),
      };
    }
    if (url === "/api/discard-draft") {
      const grp = body.group || 1;
      const meta = body.all ? {} : { "1": { has_draft: true, saved_at: "2026-01-01" } };
      return {
        ok: true,
        json: async () => ({
          ok: true,
          all: Boolean(body.all),
          group: grp,
          cams: grp === 2 ? JSON.parse(JSON.stringify(g2Init)) : JSON.parse(JSON.stringify(g1Init)),
          overrides: {},
          has_draft: Boolean(meta[String(grp)]),
          draft_saved_at: "",
          draft_groups: body.all ? [] : [1],
          draft_meta_by_group: meta,
          group_counts: { "1": 1, "2": 1, "3": 0, "4": 0 },
        }),
      };
    }
    return { ok: false, json: async () => ({}), arrayBuffer: async () => new ArrayBuffer(0) };
  },
  document: {
    body: makeEl("body"),
    fullscreenElement: null,
    getElementById: id => byId[id] || (byId[id] = makeEl(id)),
    querySelectorAll(sel) {
      if (sel === ".grp-chk") return grpChks;
      if (sel === ".bulk-grp-chk") return bulkGrpChks;
      if (sel === ".tab[data-group]") return tabBtns;
      if (sel === ".gbtn") return gbtns;
      if (sel === ".overlay-bar input[id^='chkG']") return overlayGroupChks;
      return [];
    },
    querySelector: () => null,
    addEventListener: () => {},
  },
  window: null,
};
sandbox.window = sandbox;
sandbox.devicePixelRatio = 1;
sandbox.addEventListener = () => {};
sandbox.globalThis = sandbox;

(async () => {
  vm.runInNewContext(
    jsCode + "\nglobalThis.__state = () => ({ ACTIVE_GROUP, cams, overrides, studioHistory, draftMeta, hasAnyUnsavedEdits: hasAnyUnsavedEdits() });",
    sandbox
  );

  assert.strictEqual(sandbox.__state().ACTIVE_GROUP, 1);
  assert.strictEqual(byId.btnDiscardDraft.style.display, "none");
  assert.strictEqual(byId.btnDiscardAll.style.display, "none");

  // Edit Group 1
  byId.ovClipFar.value = "5555";
  await byId.ovClipFar.dispatch("input");
  assert.strictEqual(byId.btnDiscardDraft.style.display, "inline-block");
  assert.strictEqual(byId.btnDiscardAll.style.display, "inline-block");

  // Switch to Group 2 and edit Group 2
  await gbtns[1].dispatch("click");
  assert.strictEqual(sandbox.__state().ACTIVE_GROUP, 2);
  assert.strictEqual(byId.btnDiscardDraft.style.display, "none");
  assert.strictEqual(byId.btnDiscardAll.style.display, "inline-block");
  byId.ovClipFar.value = "6666";
  await byId.ovClipFar.dispatch("input");
  assert.strictEqual(byId.btnDiscardDraft.style.display, "inline-block");

  // Save Studio Edits saves BOTH G1 and G2 and clears dirty indicators across both
  await byId.btnSaveDraft.dispatch("click");
  const saveCall = fetchLog.filter(x => x.url === "/api/save-draft").pop();
  assert.deepStrictEqual(Object.keys(saveCall.body.groups).sort(), ["1", "2"]);
  assert.strictEqual(saveCall.body.groups["1"].overrides.G1_CAM.clip_far, 5555);
  assert.strictEqual(saveCall.body.groups["2"].overrides.G2_CAM.clip_far, 6666);
  assert.strictEqual(sandbox.__state().hasAnyUnsavedEdits, false);

  // Discard Group (active = G2) only discards G2
  await byId.btnDiscardDraft.dispatch("click");
  const discGrpCall = fetchLog.filter(x => x.url === "/api/discard-draft").pop();
  assert.strictEqual(discGrpCall.body.group, 2);
  assert.ok(!discGrpCall.body.all);
  assert.strictEqual(sandbox.__state().draftMeta["1"].has_draft, true);
  assert.strictEqual(byId.btnDiscardDraft.style.display, "none");
  assert.strictEqual(byId.btnDiscardAll.style.display, "inline-block");

  // Edit G2 again then click Apply & Save .CAM -> applies BOTH G1 (saved draft) and G2 (active edit)
  byId.ovClipFar.value = "7777";
  await byId.ovClipFar.dispatch("input");
  await byId.btnApplyCam.dispatch("click");
  const applyCall = fetchLog.filter(x => x.url === "/api/apply").pop();
  assert.deepStrictEqual(Object.keys(applyCall.body.groups).sort(), ["1", "2"]);
  assert.strictEqual(applyCall.body.groups["2"].overrides.G2_CAM.clip_far, 7777);
  assert.strictEqual(sandbox.__state().hasAnyUnsavedEdits, false);
  assert.strictEqual(byId.btnDiscardAll.style.display, "none");

  // Edit G1 again, switch to G2, edit G2, then Discard All -> sends { all: true }
  await gbtns[0].dispatch("click");
  byId.ovClipFar.value = "8888";
  await byId.ovClipFar.dispatch("input");
  await gbtns[1].dispatch("click");
  byId.ovClipFar.value = "9999";
  await byId.ovClipFar.dispatch("input");
  await byId.btnDiscardAll.dispatch("click");
  const discAllCall = fetchLog.filter(x => x.url === "/api/discard-draft").pop();
  assert.strictEqual(discAllCall.body.all, true);
  assert.strictEqual(sandbox.__state().hasAnyUnsavedEdits, false);
  assert.strictEqual(byId.btnDiscardAll.style.display, "none");
})().catch(err => {
  console.error(err);
  process.exit(1);
});
"""
        with tempfile.TemporaryDirectory() as td:
            td_path = pathlib.Path(td)
            js_file = td_path / "studio.js"
            harness_file = td_path / "harness_multi.js"
            js_file.write_text(js_code, encoding="utf-8")
            harness_file.write_text(harness, encoding="utf-8")
            chk = subprocess.run([node_exe, "--check", str(js_file)], capture_output=True, text=True)
            self.assertEqual(chk.returncode, 0, chk.stderr)
            run = subprocess.run(
                [node_exe, str(harness_file), str(js_file), json.dumps(ids), json.dumps(g1_list), json.dumps(g2_list)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(run.returncode, 0, run.stdout + "\n" + run.stderr)

    def test_parse_aiw_timing_sectors_and_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = pathlib.Path(td)
            n = 36
            r = 50.0
            # Test 1: wp[0] just before S/F (sector 2), wp[1] = S/F (sector 0), S2 at wp 8, S3 at wp 22
            lines = [
                "[Waypoint]",
                "sector_1_length=120.0",
                "sector_2_length=250.0",
            ]
            s_acc = 0.0
            pts = [
                [r * math.cos(2.0 * math.pi * i / n), 0.0, r * math.sin(2.0 * math.pi * i / n)]
                for i in range(n)
            ]
            for i in range(n):
                if i == 0:
                    sid, lap_d = 2, 310.0
                elif i < 8:
                    sid = 0
                    lap_d = s_acc
                elif i < 22:
                    sid = 1
                    lap_d = s_acc
                else:
                    sid = 2
                    lap_d = s_acc
                lines.append(f"wp_pos=({pts[i][0]:.3f},{pts[i][1]:.3f},{pts[i][2]:.3f})")
                lines.append(f"wp_score=({sid},{lap_d:.3f})")
                lines.append("wp_branchID=(0)")
                if i > 0:
                    next_p = pts[(i + 1) % n]
                    s_acc += math.dist(pts[i], next_p)
            aiw_wp_score = td_path / "wp_score.aiw"
            aiw_wp_score.write_text("\n".join(lines), encoding="utf-8")
            track1 = rf2_cam_gen.parse_aiw_main_branch(aiw_wp_score)
            sec1 = rf2_cam_gen.get_track_timing_sectors(track1)
            self.assertEqual(sec1["source"], "aiw_wp_score")
            self.assertEqual(sec1["boundaries_wp"], [1, 8, 22])
            self.assertEqual([s["label"] for s in sec1["sectors"]], ["S1", "S2", "S3"])
            self.assertAlmostEqual(sum(s["len_m"] for s in sec1["sectors"]), track1.total_len, places=1)

            # Test 2: header sector_1_length / sector_2_length without wp_score
            lines_hdr = ["[Waypoint]", "sector_1_length=95.0", "sector_2_length=210.0"]
            for p in pts:
                lines_hdr.append(f"wp_pos=({p[0]:.3f},{p[1]:.3f},{p[2]:.3f})")
                lines_hdr.append("wp_branchID=(0)")
            aiw_hdr = td_path / "header_only.aiw"
            aiw_hdr.write_text("\n".join(lines_hdr), encoding="utf-8")
            track2 = rf2_cam_gen.parse_aiw_main_branch(aiw_hdr)
            sec2 = rf2_cam_gen.get_track_timing_sectors(track2)
            self.assertEqual(sec2["source"], "aiw_header")
            self.assertAlmostEqual(sec2["sectors"][0]["end_lap_m"], 95.0, delta=6.0)
            self.assertAlmostEqual(sec2["sectors"][1]["end_lap_m"], 210.0, delta=6.0)

            # Test 3: no sector info -> clean equal-thirds fallback + serialized in HTML review
            lines_fb = ["[Waypoint]"]
            for p in pts:
                lines_fb.append(f"wp_pos=({p[0]:.3f},{p[1]:.3f},{p[2]:.3f})")
                lines_fb.append("wp_branchID=(0)")
            aiw_fb = td_path / "fallback.aiw"
            aiw_fb.write_text("\n".join(lines_fb), encoding="utf-8")
            track3 = rf2_cam_gen.parse_aiw_main_branch(aiw_fb)
            sec3 = rf2_cam_gen.get_track_timing_sectors(track3)
            self.assertEqual(sec3["source"], "fallback")
            self.assertEqual(len(sec3["sectors"]), 3)

            out_html = td_path / "review.html"
            rf2_cam_viewer.write_html_review(
                out_html,
                track=track1,
                placed=[],
                g1_positions=np.empty((0, 3), dtype=np.float64),
                crowd_pts=np.empty((0, 3), dtype=np.float64),
            )
            html_txt = out_html.read_text(encoding="utf-8")
            self.assertIn('"boundaries_wp":[1,8,22]', html_txt)

    def test_studio_circuit_playback_sectors_switching_and_sync_js(self) -> None:
        node_exe = shutil.which("node")
        if not node_exe:
            self.skipTest("Node.js not installed")

        # 20 WPs around a 1000m loop (50m each), with wp[1] = Start/Finish
        n_wp = 20
        step_m = 50.0
        track_wp_xyz = [[float(i * step_m), 0.0, 0.0] for i in range(n_wp)]
        track_s = [float(i * step_m) for i in range(n_wp)]
        sectors = {
            "source": "aiw_wp_score",
            "sf_wp": 1,
            "boundaries_wp": [1, 5, 15],  # S1: 200m, S2: 500m, S3: 300m
            "sectors": [
                {"id": 1, "label": "S1", "start_wp": 1, "end_wp": 5, "start_lap_m": 0.0, "end_lap_m": 200.0, "len_m": 200.0, "frac": 0.2},
                {"id": 2, "label": "S2", "start_wp": 5, "end_wp": 15, "start_lap_m": 200.0, "end_lap_m": 700.0, "len_m": 500.0, "frac": 0.5},
                {"id": 3, "label": "S3", "start_wp": 15, "end_wp": 1, "start_lap_m": 700.0, "end_lap_m": 1000.0, "len_m": 300.0, "frac": 0.3},
            ],
        }
        cams = [
            {
                "idx": 0, "name": "CAM_S1", "type": "TrackingCam", "group": 1, "groups_mask": 1,
                "pos": [150.0, 5.0, 12.0], "aim": [150.0, 1.0, 0.0],
                "act": [150.0, 0.0, 0.0], "rad": 20.0, "act_wp": 3, "seg_s": 0, "seg_e": 5,
                "activation_points": [{"act": [150.0, 0.0, 0.0], "rad": 20.0, "act_wp": 3, "seg_s": 0, "seg_e": 5, "span_m": 250.0}],
                "km": 0.15, "fov": 38.0, "fov_min": 38.0, "min_fov": 5.0, "max_zoom": 0.1,
                "clip_near": 0.5, "clip_far": 10000.0, "flags1": 0, "tier": "bank",
                "dy_g": 2.0, "dy_r": 2.0, "h_dist": 12.0, "vis_m": 250.0, "hp_clr": 50.0,
                "is_hp": False, "is_vil": False, "fol_hits": 0, "mov_rate": 0.0, "anchors": [], "ctrl_pts": [],
            },
            {
                "idx": 1, "name": "CAM_DEL", "type": "TrackingCam", "group": 1, "groups_mask": 1,
                "pos": [400.0, 5.0, 12.0], "aim": [400.0, 1.0, 0.0],
                "act": [400.0, 0.0, 0.0], "rad": 60.0, "act_wp": 8, "seg_s": 5, "seg_e": 10,
                "activation_points": [{"act": [400.0, 0.0, 0.0], "rad": 60.0, "act_wp": 8, "seg_s": 5, "seg_e": 10, "span_m": 250.0}],
                "km": 0.40, "fov": 38.0, "fov_min": 38.0, "min_fov": 5.0, "max_zoom": 0.1,
                "clip_near": 0.5, "clip_far": 10000.0, "flags1": 0, "tier": "bank",
                "dy_g": 2.0, "dy_r": 2.0, "h_dist": 12.0, "vis_m": 250.0, "hp_clr": 50.0,
                "is_hp": False, "is_vil": False, "fol_hits": 0, "mov_rate": 0.0, "anchors": [], "ctrl_pts": [],
            },
            {
                "idx": 2, "name": "CAM_S2_FP", "type": "TrackingCam", "group": 1, "groups_mask": 1,
                "pos": [450.0, 8.0, 14.0], "aim": [500.0, 1.0, 0.0],
                "act": [500.0, 0.0, 0.0], "rad": 35.0, "act_wp": 10, "seg_s": 6, "seg_e": 15,
                "activation_points": [
                    {"act": [500.0, 0.0, 0.0], "rad": 35.0, "act_wp": 10, "seg_s": 6, "seg_e": 13, "span_m": 350.0},
                    {"act": [750.0, 0.0, 0.0], "rad": 30.0, "act_wp": 15, "seg_s": 13, "seg_e": 19, "span_m": 300.0},
                ],
                "km": 0.50, "fov": 38.0, "fov_min": 38.0, "min_fov": 5.0, "max_zoom": 0.1,
                "clip_near": 0.5, "clip_far": 10000.0, "flags1": 2, "tier": "flightpath",
                "dy_g": 2.0, "dy_r": 2.0, "h_dist": 14.0, "vis_m": 350.0, "hp_clr": 50.0,
                "is_hp": False, "is_vil": False, "fol_hits": 0, "mov_rate": 0.25,
                "anchors": [[450.0, 8.0, 14.0], [550.0, 8.0, 14.0]],
                "ctrl_pts": [[450.0, 8.0, 14.0], [550.0, 8.0, 14.0]],
            },
        ]
        payload = {
            **rf2_cam_viewer.empty_studio_payload(1),
            "loaded": True,
            "display_name": "Circuit Test",
            "slug": "circuit_test",
            "track_len_m": 1000.0,
            "track_len_exact_m": 1000.0,
            "wp_step_m": step_m,
            "n_wp": n_wp,
            "step": 1,
            "track_xyz": track_wp_xyz,
            "track_wp_xyz": track_wp_xyz,
            "track_wp_lr_off": [[0.0, 4.0, 0.0, -4.0] for _ in range(n_wp)],
            "track_s": track_s,
            "track_hp": [0] * n_wp,
            "sectors": sectors,
            "cams": cams,
            "overrides": {"CAM_DEL": {"delete": True}},
        }
        html_out = rf2_cam_viewer.render_studio_html(payload)
        self.assertIn('id="circuitPlaybackBar"', html_out)
        self.assertIn('id="lapScrubSectors"', html_out)
        self.assertIn('id="btnLapPlay"', html_out)

        ids = sorted(set(re.findall(r'id="([^"]+)"', html_out)))
        script_m = re.search(r"<script>\n(.*)\n</script>", html_out, re.S)
        self.assertIsNotNone(script_m)
        js_code = script_m.group(1)

        harness = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

const [jsPath, idsJson] = process.argv.slice(2);
const jsCode = fs.readFileSync(jsPath, "utf8");
const ids = JSON.parse(idsJson);

function makeClassList() {
  const s = new Set();
  return {
    add: (...c) => c.forEach(x => s.add(x)),
    remove: (...c) => c.forEach(x => s.delete(x)),
    toggle: (c, force) => { if (force === undefined) { if (s.has(c)) s.delete(c); else s.add(c); } else if (force) s.add(c); else s.delete(c); },
    contains: c => s.has(c),
  };
}
const ctx2d = new Proxy({}, { get: (_t, prop) => (prop === "measureText" ? () => ({ width: 10 }) : () => {}) });
function makeEl(id = "", extra = {}) {
  const listeners = {};
  return {
    id, value: "", placeholder: "", checked: false, indeterminate: false, disabled: false,
    textContent: "", innerHTML: "", width: 800, height: 600, clientWidth: 800, clientHeight: 600,
    style: {}, dataset: {}, validity: { badInput: false }, classList: makeClassList(),
    setCustomValidity() {}, reportValidity() { return true; },
    addEventListener(ev, fn) { (listeners[ev] = listeners[ev] || []).push(fn); },
    dispatch(ev, payload = {}) {
      for (const fn of (listeners[ev] || [])) fn({ target: this, preventDefault() {}, stopPropagation() {}, ...payload });
    },
    querySelectorAll() { return []; }, querySelector() { return null; }, focus() {},
    parentElement: { getBoundingClientRect() { return { left: 0, top: 0, width: 800, height: 600 }; } },
    getBoundingClientRect() { return { left: 0, top: 0, width: 800, height: 600 }; },
    getContext(kind) { return kind === "2d" ? ctx2d : null; },
    ...extra,
  };
}

const byId = {};
for (const id of ids) byId[id] = makeEl(id);
byId.bkDy.value = "0";
byId.fpHeightOff.value = "2.0";
byId.ovMinFov.value = "5";
byId.ovMaxZoom.value = "0.10";
byId.wzClipFar.value = "10000";
byId.lapSpeed.value = "2";
byId.carScrub.value = "35";
byId.lapScrub.value = "0";

const grpChks = [1, 2, 3, 4].map(g => makeEl("", { dataset: { g: String(g) } }));
const bulkGrpChks = [1, 2, 3, 4].map(g => makeEl("", { dataset: { g: String(g) } }));
const tabBtns = [1, 2, 3, 4].map(g => makeEl("", { dataset: { group: String(g) } }));
const gbtns = [1, 2, 3, 4].map(g => makeEl("", { dataset: { g: String(g) } }));
const overlayGroupChks = [1, 2, 3, 4].map(g => byId[`chkG${g}`]);
const fetchCalls = [];

const sandbox = {
  console, Math, Number, String, Boolean, Array, Object, Set, Map, JSON, Date, Promise, Error,
  Float32Array, Float64Array, Int32Array, Uint8Array, DataView, ArrayBuffer, parseInt, parseFloat, isNaN, isFinite,
  setTimeout: () => 1, clearTimeout: () => {}, setInterval: () => 99, clearInterval: () => {},
  requestAnimationFrame: () => 1, performance: { now: () => 0 },
  fetch: async url => {
    fetchCalls.push(url);
    const ab = new ArrayBuffer(8);
    return { ok: true, json: async () => ({}), arrayBuffer: async () => ab };
  },
  URL: { createObjectURL: () => "blob:mock" }, Blob: function Blob() {},
  alert: () => {}, confirm: () => true,
  location: { protocol: "http:" },
  localStorage: { getItem: () => null, setItem: () => {}, removeItem: () => {} },
  document: {
    body: makeEl("body"), hidden: false, fullscreenElement: null,
    getElementById: id => byId[id] || (byId[id] = makeEl(id)),
    querySelectorAll(sel) {
      if (sel === ".grp-chk") return grpChks;
      if (sel === ".bulk-grp-chk") return bulkGrpChks;
      if (sel === ".gbtn") return gbtns;
      if (sel === ".overlay-bar input[id^='chkG']") return overlayGroupChks;
      return [];
    },
    querySelector: () => null, addEventListener: () => {},
  },
  window: null,
};
sandbox.window = sandbox;
sandbox.devicePixelRatio = 1;
sandbox.addEventListener = () => {};
sandbox.globalThis = sandbox;

(async () => {
  vm.runInNewContext(
    jsCode + "\nglobalThis.__cpState = () => ({ circuitPlaying, circuitLapFrac, circuitCarActive, circuitCarWpOverride, circuitCamFracOverride, selectedIdx, selectedActivationPointIdx, playTimer, meshCacheSize: meshCache.size });",
    sandbox
  );

  // 1. AIW sector bar rendered proportional flex segments for S1/S2/S3
  const secHtml = byId.lapScrubSectors.innerHTML;
  assert.ok(secHtml.includes("S1 · 0.20km"), secHtml);
  assert.ok(secHtml.includes("S2 · 0.50km"), secHtml);
  assert.ok(secHtml.includes("S3 · 0.30km"), secHtml);
  assert.ok(secHtml.includes("flex:200 0 0%"), secHtml);
  assert.ok(secHtml.includes("flex:500 0 0%"), secHtml);
  assert.ok(secHtml.includes("flex:300 0 0%"), secHtml);

  // 2. Starting per-camera Play then clicking Play Lap mutually stops per-camera Play and clears Free-Look
  byId.chkFreeLook.checked = true;
  byId.chkFreeLookBar.checked = true;
  byId.btnPlay.dispatch("click");
  assert.ok(sandbox.__cpState().playTimer !== null);
  byId.btnLapPlay.dispatch("click");
  let st = sandbox.__cpState();
  assert.strictEqual(st.circuitPlaying, true);
  assert.strictEqual(st.playTimer, null);
  assert.strictEqual(byId.btnPlay.textContent, "Play");
  assert.strictEqual(byId.btnLapPlay.textContent, "Pause Lap");
  assert.strictEqual(byId.chkFreeLook.checked, false);
  assert.strictEqual(st.selectedIdx, 0); // CAM_S1 at S/F
  assert.ok(byId.lapHud.textContent.startsWith("S1 · "), byId.lapHud.textContent);

  // 3. Advancing playback: at speed 2x (90 m/s), 4.0s advances +360m -> lapDist=360m (S2), trackS=410m
  // CAM_DEL covers x=400 with R=60 but is deleted! Next winner is CAM_S2_FP (act=500, R=35 vs CAM_S1=150, R=20 -> CAM_S2_FP wins!)
  sandbox.stepCircuitPlayback(4.0, 4000);
  st = sandbox.__cpState();
  assert.strictEqual(st.selectedIdx, 2);
  assert.strictEqual(st.selectedActivationPointIdx, 0);
  assert.strictEqual(byId.selTitle.textContent, "CAM_S2_FP");
  assert.ok(byId.lapHud.textContent.startsWith("S2 · "), byId.lapHud.textContent);
  assert.ok(parseFloat(byId.lapScrubFill.style.width) > 30);

  // 4. Advance further into S3 (dt=4.0s -> +360m -> lapDist=720m -> trackS=770m -> CAM_S2_FP Point 2 at x=750!)
  sandbox.stepCircuitPlayback(4.0, 8000);
  st = sandbox.__cpState();
  assert.strictEqual(st.selectedIdx, 2);
  assert.strictEqual(st.selectedActivationPointIdx, 1);
  assert.ok(byId.lapHud.textContent.startsWith("S3 · "), byId.lapHud.textContent);

  // Check prefetch / mesh fetches ran
  assert.ok(fetchCalls.some(u => u.startsWith("/api/mesh?")), fetchCalls);

  // 5. Manual scrub to 999 stays near end of S3 without wrapping to 0
  byId.lapScrub.value = "999";
  byId.lapScrub.dispatch("input");
  st = sandbox.__cpState();
  assert.ok(st.circuitLapFrac >= 0.99, String(st.circuitLapFrac));
  assert.ok(byId.lapHud.textContent.startsWith("S3 · "), byId.lapHud.textContent);

  // 6. Reset to S/F returns to 0
  byId.btnLapReset.dispatch("click");
  st = sandbox.__cpState();
  assert.strictEqual(st.circuitLapFrac, 0);
  assert.ok(byId.lapHud.textContent.startsWith("S1 · 0.00 / "), byId.lapHud.textContent);

  // 7. Dragging per-camera #carScrub stops circuit playback and clears circuit car override
  byId.carScrub.value = "60";
  byId.carScrub.dispatch("input");
  st = sandbox.__cpState();
  assert.strictEqual(st.circuitPlaying, false);
  assert.strictEqual(st.circuitCarWpOverride, null);
  assert.strictEqual(byId.btnLapPlay.textContent, "Play Lap");
})().catch(err => {
  console.error(err);
  process.exit(1);
});
"""
        with tempfile.TemporaryDirectory() as td:
            td_path = pathlib.Path(td)
            js_file = td_path / "studio_circuit.js"
            harness_file = td_path / "harness_circuit.js"
            js_file.write_text(js_code, encoding="utf-8")
            harness_file.write_text(harness, encoding="utf-8")
            chk = subprocess.run([node_exe, "--check", str(js_file)], capture_output=True, text=True)
            self.assertEqual(chk.returncode, 0, chk.stderr)
            run = subprocess.run(
                [node_exe, str(harness_file), str(js_file), json.dumps(ids)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(run.returncode, 0, run.stdout + "\n" + run.stderr)

    def test_studio_js_wasd_smooth_and_idle_undo(self) -> None:
        node_exe = shutil.which("node")
        if not node_exe:
            self.skipTest("Node.js not available for studio WASD test")
        track_pts = [[float(i * 10), 0.0, 0.0] for i in range(40)]
        cam = {
            "idx": 0, "name": "CAM_1", "type": "TrackingCam", "groups_mask": 3,
            "pos": [0.0, 5.0, -15.0], "aim": [0.0, 0.85, 0.0],
            "act": [0.0, 0.0, 0.0], "rad": 14.0, "act_wp": 0,
            "seg_s": 0, "seg_e": 10, "km": 0.0, "fov": 40.0, "fov_min": 40.0,
            "min_fov": 5.0, "max_zoom": 0.1, "clip_far": 10000.0, "flags1": 0,
            "tr_rate": 18.0, "mov_rate": 0.0, "tier": "spectator", "dy_g": 5.0,
            "dy_r": 5.0, "h_dist": 15.0, "vis_m": 100.0, "hp_clr": 99.0,
            "is_hp": False, "is_vil": False, "fol_hits": 0, "anchors": [], "ctrl_pts": [],
            "activation_points": [{"act": [0.0, 0.0, 0.0], "rad": 14.0, "act_wp": 0, "seg_s": 0, "seg_e": 10, "span_m": 100.0}],
        }
        cam2 = {
            "idx": 1, "name": "CAM_2", "type": "TrackingCam", "groups_mask": 1,
            "pos": [50.0, 5.0, -15.0], "aim": [50.0, 0.85, 0.0],
            "act": [50.0, 0.0, 0.0], "rad": 14.0, "act_wp": 5,
            "seg_s": 5, "seg_e": 15, "km": 0.05, "fov": 40.0, "fov_min": 40.0,
            "min_fov": 5.0, "max_zoom": 0.1, "clip_far": 10000.0, "flags1": 0,
            "tr_rate": 18.0, "mov_rate": 0.0, "tier": "spectator", "dy_g": 5.0,
            "dy_r": 5.0, "h_dist": 15.0, "vis_m": 100.0, "hp_clr": 99.0,
            "is_hp": False, "is_vil": False, "fol_hits": 0, "anchors": [], "ctrl_pts": [],
            "activation_points": [{"act": [50.0, 0.0, 0.0], "rad": 14.0, "act_wp": 5, "seg_s": 5, "seg_e": 15, "span_m": 100.0}],
        }
        payload = {
            "loaded": True, "display_name": "Test", "slug": "test", "source_kind": "loose",
            "track_len_m": 400.0, "track_len_exact_m": 400.0, "wp_step_m": 10.0,
            "n_wp": 40, "step": 1, "active_group": 1,
            "group_counts": {"1": 2, "2": 1, "3": 0, "4": 0},
            "track_xyz": track_pts, "track_wp_xyz": track_pts,
            "track_wp_lr_off": [[0, 0, 0, 0, 0, 0]] * 40,
            "track_s": [float(i * 10) for i in range(40)], "track_hp": [0] * 40,
            "sectors": [], "g1_xz": [], "crowd_xz": [],
            "cams": [cam, cam2], "overrides": {},
            "groups": {
                "1": {"cams": [cam, cam2], "overrides": {}},
                "2": {"cams": [dict(cam, idx=0)], "overrides": {}},
                "3": {"cams": [], "overrides": {}},
                "4": {"cams": [], "overrides": {}},
            },
        }
        html = rf2_cam_viewer.render_studio_html(payload)
        m = re.search(r"<script>\s*(.*?)\s*</script>", html, re.DOTALL)
        self.assertIsNotNone(m)
        js_code = m.group(1)
        ids = sorted(set(re.findall(r'id="([^"]+)"', html)))
        harness = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");
const jsCode = fs.readFileSync(process.argv[2], "utf8");
const ids = JSON.parse(process.argv[3]);

function makeEl(id) {
  const listeners = {};
  return {
    id, value: "", textContent: "", innerHTML: "", checked: false, disabled: false, dataset: {},
    style: { display: "" },
    parentElement: { getBoundingClientRect: () => ({ width: 800, height: 600 }) },
    getBoundingClientRect: () => ({ width: 800, height: 600 }),
    classList: { add() {}, remove() {}, toggle() {}, contains: () => false },
    setCustomValidity() {}, reportValidity() {}, focus() {},
    addEventListener(ev, fn) { (listeners[ev] = listeners[ev] || []).push(fn); },
    dispatch(ev, extra = {}) {
      for (const fn of (listeners[ev] || [])) fn({ target: this, preventDefault() {}, ...extra });
    },
    getContext(kind) {
      if (kind !== "2d") return null;
      return {
        setTransform() {}, clearRect() {}, save() {}, restore() {}, beginPath() {}, moveTo() {},
        lineTo() {}, arc() {}, stroke() {}, fill() {}, fillRect() {}, closePath() {}, fillText() {},
      };
    },
  };
}
const byId = Object.fromEntries(ids.map(id => [id, makeEl(id)]));
const gbtns = [1, 2, 3, 4].map(g => { const b = makeEl("g" + g); b.dataset = { g: String(g) }; return b; });
const grpChks = [1, 2, 3, 4].map(g => { const b = makeEl("gc" + g); b.dataset = { g: String(g) }; return b; });
const bulkGrpChks = [1, 2, 3, 4].map(g => { const b = makeEl("bgc" + g); b.dataset = { g: String(g) }; return b; });
const winListeners = {};
const timers = new Map();
let nextTimerId = 1;

const sandbox = {
  console, Math, Number, String, Boolean, Array, Object, Set, Map, JSON, Date, Promise, Error,
  Float32Array, Uint8Array, parseInt, parseFloat, isNaN, isFinite,
  setTimeout: (fn, ms) => { const id = nextTimerId++; timers.set(id, { fn, ms }); return id; },
  clearTimeout: (id) => { timers.delete(id); },
  setInterval: () => 1, clearInterval: () => {},
  requestAnimationFrame: () => 1, performance: { now: () => 0 },
  URL: { createObjectURL: () => "blob:mock" }, Blob: function Blob() {},
  alert: () => {}, confirm: () => true,
  location: { protocol: "http:" },
  localStorage: { getItem: () => null, setItem: () => {}, removeItem: () => {} },
  fetch: async () => ({ ok: true, json: async () => ({ ok: true }) }),
  document: {
    hidden: false, fullscreenElement: null, activeElement: null,
    body: { classList: { add() {}, remove() {}, toggle() {}, contains: () => false } },
    getElementById: (id) => (byId[id] || (byId[id] = makeEl(id))),
    querySelectorAll: (sel) => {
      if (sel === ".gbtn") return gbtns;
      if (sel === ".grp-chk") return grpChks;
      if (sel === ".bulk-grp-chk") return bulkGrpChks;
      return [];
    },
    querySelector: () => null, addEventListener: () => {},
  },
  window: null,
};
sandbox.window = sandbox;
sandbox.devicePixelRatio = 1;
sandbox.addEventListener = (ev, fn) => { (winListeners[ev] = winListeners[ev] || []).push(fn); };
sandbox.globalThis = sandbox;

(async () => {
  let drawCount = 0;
  vm.runInNewContext(
    jsCode + `
    const __origDraw = draw;
    draw = function(now) { globalThis.__drawCount++; return __origDraw(now); };
    globalThis.__drawCount = 0;
    globalThis.__keysDown = keysDown;
    globalThis.__setLastFrameT = t => { lastFrameT = t; };
    globalThis.__wasdState = () => ({ overrides, groupOverrides, studioHistory, pending3dEdit, cams });
    `,
    sandbox
  );

  // Focus glPeek & enable swap-risk + activation overlays to confirm no per-frame 2D draw() leak during flight
  byId.chkAct.checked = true;
  byId.chkG1.checked = true;
  sandbox.document.activeElement = byId.glPeek;
  const initHistLen = sandbox.__wasdState().studioHistory.stack.length;
  sandbox.__keysDown.add("ControlLeft");
  sandbox.__keysDown.add("KeyW");
  drawCount = sandbox.__drawCount;
  sandbox.__setLastFrameT(1000);
  for (let i = 1; i <= 10; i++) {
    sandbox.freeCamTick(1000 + i * 4);
  }
  const mid = sandbox.__wasdState();
  // Exact float accumulation in pending3dEdit: 10 * 0.004 * 1.6 = 0.064m
  assert.ok(mid.pending3dEdit, "Expected pending3dEdit to be active");
  assert.ok(Math.abs(mid.pending3dEdit.dz - 0.064) < 1e-6, "Expected 0.064, got " + mid.pending3dEdit.dz);
  // Zero overrides mutations, zero Undo snapshots, zero timers, zero 2D draws during flight
  assert.strictEqual(mid.overrides.CAM_1, undefined);
  assert.strictEqual(mid.studioHistory.stack.length, initHistLen);
  assert.ok(!Array.from(timers.values()).some(t => t.ms >= 1000), "Unexpected WASD idle Undo timer");
  assert.strictEqual(sandbox.__drawCount - drawCount, 0);
  assert.strictEqual(byId.peekPendingBar.style.display, "flex");

  // Simultaneous 3D mouse-look drag + wheel FOV during flight must NOT rubberband pending3dEdit.dz or push Undo
  byId.glPeek.dispatch("mousedown", { button: 0, clientX: 100, clientY: 100 });
  for (const fn of (winListeners.mousemove || [])) fn({ clientX: 130, clientY: 95 });
  for (const fn of (winListeners.mouseup || [])) fn({});
  byId.glPeek.dispatch("wheel", { deltaY: -120 });
  const afterLookWheel = sandbox.__wasdState();
  assert.ok(Math.abs(afterLookWheel.pending3dEdit.dz - 0.064) < 1e-6, "Mouse-look/wheel rubberbanded dz!");
  assert.strictEqual(afterLookWheel.pending3dEdit.dirtyAim, true);
  assert.strictEqual(afterLookWheel.pending3dEdit.dirtyFov, true);
  assert.ok(afterLookWheel.pending3dEdit.fov < 40.0);
  assert.strictEqual(afterLookWheel.studioHistory.stack.length, initHistLen);

  // Car scrub/playback uses pending3dEdit live without discarding it
  byId.carScrub.value = "50";
  byId.carScrub.dispatch("input");
  const eyeLive = sandbox.computeEyeAndTarget(afterLookWheel.cams[0]);
  assert.ok(Math.abs((eyeLive.eyeW[2] - (-15.0)) - 0.064) < 1e-6);
  assert.ok(sandbox.hasPending3dEdit());

  // Green Apply button commits position, aim, FOV to overrides + shared groups, draws 2D map, and pushes 1 Undo step
  const drawsBeforeApply = sandbox.__drawCount;
  byId.btnApply3d.dispatch("click");
  const afterApply = sandbox.__wasdState();
  assert.strictEqual(afterApply.pending3dEdit, null);
  assert.strictEqual(byId.peekPendingBar.style.display, "none");
  assert.strictEqual(afterApply.studioHistory.stack.length, initHistLen + 1);
  assert.ok(Math.abs(afterApply.overrides.CAM_1.dz - 0.06) < 1e-6);
  assert.ok(Math.abs(afterApply.groupOverrides["2"].CAM_1.dz - 0.06) < 1e-6);
  assert.ok(afterApply.overrides.CAM_1.fov < 40.0);
  assert.ok((sandbox.__drawCount - drawsBeforeApply) >= 1);

  // Undo while pending3dEdit is active discards only the unapplied preview without popping committed Undo history
  sandbox.__setLastFrameT(2000);
  sandbox.freeCamTick(2020);
  assert.ok(sandbox.hasPending3dEdit());
  sandbox.undoStudio();
  const afterUndoPreview = sandbox.__wasdState();
  assert.strictEqual(afterUndoPreview.pending3dEdit, null);
  assert.strictEqual(afterUndoPreview.studioHistory.index, initHistLen);

  // Switching to another camera discards unapplied preview without modifying CAM_1 overrides
  sandbox.__keysDown.add("KeyW");
  sandbox.__setLastFrameT(3000);
  sandbox.freeCamTick(3020);
  assert.ok(sandbox.hasPending3dEdit());
  sandbox.selectCam(1, false);
  const afterSwitch = sandbox.__wasdState();
  assert.strictEqual(afterSwitch.pending3dEdit, null);
  assert.ok(Math.abs(afterSwitch.overrides.CAM_1.dz - 0.06) < 1e-6);
  sandbox.__keysDown.clear();
})().catch(err => { console.error(err); process.exit(1); });
"""
        with tempfile.TemporaryDirectory() as td:
            td_path = pathlib.Path(td)
            js_file = td_path / "studio_wasd.js"
            harness_file = td_path / "harness_wasd.js"
            js_file.write_text(js_code, encoding="utf-8")
            harness_file.write_text(harness, encoding="utf-8")
            chk = subprocess.run([node_exe, "--check", str(js_file)], capture_output=True, text=True)
            self.assertEqual(chk.returncode, 0, chk.stderr)
            run = subprocess.run([node_exe, str(harness_file), str(js_file), json.dumps(ids)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stdout + "\n" + run.stderr)

    def test_studio_js_share_groups_sync_and_unified_undo(self) -> None:
        node_exe = shutil.which("node")
        if not node_exe:
            self.skipTest("Node.js not available for studio share-groups test")
        track_pts = [[float(i * 10), 0.0, 0.0] for i in range(40)]
        g1_cam = {
            "idx": 0, "name": "CAM_SHARED", "type": "TrackingCam", "groups_mask": 1,
            "pos": [10.0, 5.0, -15.0], "aim": [10.0, 0.85, 0.0],
            "act": [10.0, 0.0, 0.0], "rad": 14.0, "act_wp": 1,
            "seg_s": 0, "seg_e": 10, "km": 0.01, "fov": 40.0, "fov_min": 40.0,
            "min_fov": 5.0, "max_zoom": 0.1, "clip_far": 10000.0, "flags1": 0,
            "tr_rate": 18.0, "mov_rate": 0.0, "tier": "spectator", "dy_g": 5.0,
            "dy_r": 5.0, "h_dist": 15.0, "vis_m": 100.0, "hp_clr": 99.0,
            "is_hp": False, "is_vil": False, "fol_hits": 0, "anchors": [], "ctrl_pts": [],
            "activation_points": [{"act": [10.0, 0.0, 0.0], "rad": 14.0, "act_wp": 1, "seg_s": 0, "seg_e": 10, "span_m": 100.0}],
        }
        g2_cam = {
            **g1_cam, "name": "CAM_G2_ONLY", "groups_mask": 2, "act_wp": 5, "act": [50.0, 0.0, 0.0],
            "activation_points": [{"act": [50.0, 0.0, 0.0], "rad": 14.0, "act_wp": 5, "seg_s": 3, "seg_e": 15, "span_m": 100.0}],
        }
        payload = {
            "loaded": True, "display_name": "Test", "slug": "test", "source_kind": "loose",
            "track_len_m": 400.0, "track_len_exact_m": 400.0, "wp_step_m": 10.0,
            "n_wp": 40, "step": 1, "active_group": 1,
            "group_counts": {"1": 1, "2": 1, "3": 0, "4": 0},
            "track_xyz": track_pts, "track_wp_xyz": track_pts,
            "track_wp_lr_off": [[0, 0, 0, 0, 0, 0]] * 40,
            "track_s": [float(i * 10) for i in range(40)], "track_hp": [0] * 40,
            "sectors": [], "g1_xz": [], "crowd_xz": [],
            "cams": [g1_cam], "overrides": {},
            "groups": {
                "1": {"cams": [g1_cam], "overrides": {}},
                "2": {"cams": [g2_cam], "overrides": {}},
                "3": {"cams": [], "overrides": {}},
                "4": {"cams": [], "overrides": {}},
            },
        }
        html = rf2_cam_viewer.render_studio_html(payload)
        m = re.search(r"<script>\s*(.*?)\s*</script>", html, re.DOTALL)
        self.assertIsNotNone(m)
        js_code = m.group(1)
        ids = sorted(set(re.findall(r'id="([^"]+)"', html)))
        harness = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");
const jsCode = fs.readFileSync(process.argv[2], "utf8");
const ids = JSON.parse(process.argv[3]);

function makeEl(id) {
  const listeners = {};
  return {
    id, value: "", textContent: "", innerHTML: "", checked: false, disabled: false, dataset: {},
    style: { display: "" },
    parentElement: { getBoundingClientRect: () => ({ width: 800, height: 600 }) },
    getBoundingClientRect: () => ({ width: 800, height: 600 }),
    classList: { add() {}, remove() {}, toggle() {}, contains: () => false },
    setCustomValidity() {}, reportValidity() {}, focus() {},
    addEventListener(ev, fn) { (listeners[ev] = listeners[ev] || []).push(fn); },
    dispatch(ev, extra = {}) {
      for (const fn of (listeners[ev] || [])) fn({ target: this, preventDefault() {}, ...extra });
    },
    getContext(kind) {
      if (kind !== "2d") return null;
      return {
        setTransform() {}, clearRect() {}, save() {}, restore() {}, beginPath() {}, moveTo() {},
        lineTo() {}, arc() {}, stroke() {}, fill() {}, fillRect() {}, closePath() {}, fillText() {},
      };
    },
  };
}
const byId = Object.fromEntries(ids.map(id => [id, makeEl(id)]));
const gbtns = [1, 2, 3, 4].map(g => { const b = makeEl("g" + g); b.dataset = { g: String(g) }; return b; });
const grpChks = [1, 2, 3, 4].map(g => { const b = makeEl("gc" + g); b.dataset = { g: String(g) }; return b; });
const bulkGrpChks = [1, 2, 3, 4].map(g => { const b = makeEl("bgc" + g); b.dataset = { g: String(g) }; return b; });

const sandbox = {
  console, Math, Number, String, Boolean, Array, Object, Set, Map, JSON, Date, Promise, Error,
  Float32Array, Uint8Array, parseInt, parseFloat, isNaN, isFinite,
  setTimeout: () => 1, clearTimeout: () => {}, setInterval: () => 1, clearInterval: () => {},
  requestAnimationFrame: () => 1, performance: { now: () => 0 },
  URL: { createObjectURL: () => "blob:mock" }, Blob: function Blob() {},
  alert: () => {}, confirm: () => true,
  location: { protocol: "http:" },
  localStorage: { getItem: () => null, setItem: () => {}, removeItem: () => {} },
  fetch: async () => ({ ok: true, json: async () => ({ ok: true }) }),
  document: {
    hidden: false, fullscreenElement: null, activeElement: null,
    body: { classList: { add() {}, remove() {}, toggle() {}, contains: () => false } },
    getElementById: (id) => (byId[id] || (byId[id] = makeEl(id))),
    querySelectorAll: (sel) => {
      if (sel === ".gbtn") return gbtns;
      if (sel === ".grp-chk") return grpChks;
      if (sel === ".bulk-grp-chk") return bulkGrpChks;
      return [];
    },
    querySelector: () => null, addEventListener: () => {},
  },
  window: null,
};
sandbox.window = sandbox;
sandbox.devicePixelRatio = 1;
sandbox.addEventListener = () => {};
sandbox.globalThis = sandbox;

(async () => {
  vm.runInNewContext(
    jsCode + "\nglobalThis.__sg = () => ({ ACTIVE_GROUP, cams, overrides, groupCams, groupOverrides, GROUP_COUNTS, selectedIdx });",
    sandbox
  );

  // 1. Share CAM_SHARED from G1 into G2
  grpChks[1].checked = true;
  grpChks[1].dispatch("change");
  let st = sandbox.__sg();
  assert.strictEqual(st.GROUP_COUNTS["2"], 2);
  assert.ok(st.groupCams["2"].some(c => c.name === "CAM_SHARED"));

  // 2. Switch to G2, select CAM_SHARED, edit position (dx=12.5) & activation point (act_wp=20, rad=22)
  await gbtns[1].dispatch("click");
  st = sandbox.__sg();
  assert.strictEqual(st.ACTIVE_GROUP, 2);
  const sharedIdxInG2 = st.cams.findIndex(c => c.name === "CAM_SHARED");
  assert.ok(sharedIdxInG2 >= 0);
  sandbox.selectCam(sharedIdxInG2, false);
  byId.ovDx.value = "12.5";
  byId.ovDx.dispatch("input");
  byId.ovActWp.value = "20";
  byId.ovActWp.dispatch("input");
  byId.ovActRadius.value = "22";
  byId.ovActRadius.dispatch("input");

  // 3. Switch back to G1 and verify position & activation point synced
  await gbtns[0].dispatch("click");
  st = sandbox.__sg();
  assert.strictEqual(st.ACTIVE_GROUP, 1);
  assert.strictEqual(st.overrides.CAM_SHARED.dx, 12.5);
  assert.strictEqual(st.cams[0].act_wp, 20);
  assert.strictEqual(st.cams[0].rad, 22);

  // 4. Uncheck G1 on CAM_SHARED while viewing G1 -> removed from G1, remains in G2
  grpChks[0].checked = false;
  grpChks[0].dispatch("change");
  st = sandbox.__sg();
  assert.strictEqual(st.cams.length, 0);
  assert.strictEqual(st.GROUP_COUNTS["1"], 0);
  assert.strictEqual(st.groupCams["2"].find(c => c.name === "CAM_SHARED").groups_mask, 2);

  // 5. Unified Undo reverts uncheck across both G1 and G2
  sandbox.undoStudio();
  st = sandbox.__sg();
  assert.strictEqual(st.cams.length, 1);
  assert.strictEqual(st.cams[0].groups_mask, 3);
  assert.strictEqual(st.groupCams["2"].find(c => c.name === "CAM_SHARED").groups_mask, 3);

  // 6. Delete shared camera -> marked deleted in both G1 and G2
  byId.btnDelCam.dispatch("click");
  st = sandbox.__sg();
  assert.strictEqual(st.groupOverrides["1"].CAM_SHARED.delete, true);
  assert.strictEqual(st.groupOverrides["2"].CAM_SHARED.delete, true);
})().catch(err => { console.error(err); process.exit(1); });
"""
        with tempfile.TemporaryDirectory() as td:
            td_path = pathlib.Path(td)
            js_file = td_path / "studio_sg.js"
            harness_file = td_path / "harness_sg.js"
            js_file.write_text(js_code, encoding="utf-8")
            harness_file.write_text(harness, encoding="utf-8")
            chk = subprocess.run([node_exe, "--check", str(js_file)], capture_output=True, text=True)
            self.assertEqual(chk.returncode, 0, chk.stderr)
            run = subprocess.run([node_exe, str(harness_file), str(js_file), json.dumps(ids)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stdout + "\n" + run.stderr)

    def test_viewer_session_share_groups_persistence_and_regen(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = pathlib.Path(td)
            moddev_loc = td_path / "MockRF2" / "ModDev" / "Locations"
            track_dir, layout_dir = _build_synthetic_circuit(moddev_loc)
            cam_path = layout_dir / "CIRCUIT_A.cam"
            cam_path.write_text(
                "//[[gMa1.002f (c)2016    ]] [[            ]]\n"
                "TrackingCam=CAM_SHARED\n{\n"
                "  Position=(-60.0, -5.0, 100.0)\n"
                "  Orientation=(0.0, 0.0, 0.0)\n"
                "  Fov=(40.0, 40.0)\n"
                "  Clear=FALSE\n  Color=(255, 255, 255)\n"
                "  ClipPlanes=(0.50, 10000.00)\n"
                "  Groups=3\n"
                "  TrackingRate=(18.0)\n  Flags1=(0)\n  Flags2=(1)\n"
                "  ActivationLocation=(-60.0, 0.0, 100.0)\n  ActivationRadius=(14.0)\n"
                "}\n",
                encoding="latin-1",
            )
            sess = rf2_cam_viewer.ViewerSession(cache_root=td_path / "cache")
            sess.load_track(track_dir, layout_filter="CIRCUIT_A", group=1)
            payload = sess.build_studio_payload()
            self.assertIn("groups", payload)
            self.assertEqual(len(payload["groups"]["1"]["cams"]), 1)
            self.assertEqual(len(payload["groups"]["2"]["cams"]), 1)

            # 1. Share across all 4 groups (Groups=15) and Apply -> must preserve Groups=15 on disk
            g1_recs = json.loads(json.dumps(payload["groups"]["1"]["cams"]))
            g1_recs[0]["groups_mask"] = 15
            sess.apply({
                "active_group": 1,
                "groups": {"1": {"cameras": g1_recs, "overrides": {"CAM_SHARED": {"groups_mask": 15}}}},
            })
            _, blocks = rf2_cam_gen.parse_existing_cam_blocks(cam_path)
            shared_blocks = [b for b in blocks if b[1] == "CAM_SHARED"]
            self.assertEqual(len(shared_blocks), 1)
            self.assertIn("Groups=15", shared_blocks[0][2])

            # 2. Unshare from G2 (Groups=15 -> Groups=13) and Apply G2 -> bit 2 stripped, block kept
            g2_cams = [c for c in sess.build_studio_payload()["groups"]["2"]["cams"] if c["name"] != "CAM_SHARED"]
            sess.apply({"active_group": 2, "groups": {"2": {"cameras": g2_cams, "overrides": {}}}})
            _, blocks = rf2_cam_gen.parse_existing_cam_blocks(cam_path)
            shared_blocks = [b for b in blocks if b[1] == "CAM_SHARED"]
            self.assertEqual(len(shared_blocks), 1)
            self.assertIn("Groups=13", shared_blocks[0][2])

            # 3. Full Regenerate of G3 unshares CAM_SHARED from G3 while keeping it in G1/G4
            regen_res = sess.regenerate({"group": 3, "preset": "spectator", "scope": "full", "target_count": 4})
            g1_after = regen_res["groups"]["1"]["cams"]
            self.assertEqual(len(g1_after), 1)
            self.assertEqual(g1_after[0]["groups_mask"] & (1 << 2), 0)
            self.assertTrue(g1_after[0]["groups_mask"] & 1)

            # 4. Deleting CAM_SHARED across its groups (G1 + G4) and applying removes the .cam block completely
            payload_now = sess.build_studio_payload()
            g1_cams_now = payload_now["groups"]["1"]["cams"]
            g4_cams_now = payload_now["groups"]["4"]["cams"]
            sess.apply({
                "active_group": 1,
                "groups": {
                    "1": {"cameras": g1_cams_now, "overrides": {"CAM_SHARED": {"delete": True}}},
                    "4": {"cameras": g4_cams_now, "overrides": {"CAM_SHARED": {"delete": True}}},
                },
            })
            _, blocks = rf2_cam_gen.parse_existing_cam_blocks(cam_path)
            self.assertEqual([b for b in blocks if b[1] == "CAM_SHARED"], [])


    def test_viewport_render_distance_extended(self) -> None:
        verts = np.array(
            [
                # Near ground tri (~10m from origin)
                [10.0, 0.0, 0.0], [15.0, 0.0, 0.0], [10.0, 0.0, 5.0],
                # Far ground tri (~1050m from origin)
                [1050.0, 0.0, 0.0], [1055.0, 0.0, 0.0], [1050.0, 0.0, 5.0],
                # Beyond +1000m range (~1500m from origin)
                [1500.0, 0.0, 0.0], [1505.0, 0.0, 0.0], [1500.0, 0.0, 5.0],
                # Far building tri (~950m, high elevation +220m)
                [950.0, 220.0, 0.0], [955.0, 220.0, 0.0], [950.0, 220.0, 5.0],
            ],
            dtype=np.float32,
        )
        tris = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]], dtype=np.int32)
        g_keys, g_starts, g_counts, g_ids = rf2_gmt._build_spatial_grid(verts, tris, 200.0)
        geom = rf2_gmt.SpatialTrackGeometry(
            verts=verts,
            tris=tris,
            n_ground_tris=3,
            crowd_pts=np.empty((0, 3), dtype=np.float32),
            grid_keys=g_keys,
            grid_starts=g_starts,
            grid_counts=g_counts,
            grid_tri_ids=g_ids,
            cell_size=200.0,
        )
        buf = rf2_cam_viewer.extract_local_gmt_mesh(geom, 0.0, 0.0, 0.0, include_trees=True)
        magic, op_cnt, fence_cnt, tr_cnt = struct.unpack("<4I", buf[:16])
        self.assertEqual(magic, rf2_cam_viewer.RFM2_MAGIC)
        # Near ground + far ground (1050m) + far building (950m, +220m Y) included; 1500m excluded
        self.assertEqual(op_cnt, 3)
        self.assertEqual(fence_cnt, 0)
        self.assertEqual(tr_cnt, 0)
        html_out = rf2_cam_viewer.render_studio_html(rf2_cam_viewer.empty_studio_payload(1))
        self.assertIn("3600.0", html_out)
        self.assertIn("MESH_QUALITY_RADII", html_out)
        self.assertIn("1450.0 / Math.max(0.5, wstep)", html_out)
        self.assertIn("1350.0", html_out)

    def test_write_aiw_timing_sectors_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            aiw_path = pathlib.Path(td) / "test_track.AIW"
            n_main = 30
            lines = [
                "[HEADER]",
                "sector_1_length=100.0000",
                "sector_2_length=(200.0000)",
                "[WAYPOINTS]",
            ]
            for i in range(n_main):
                x = float(i * 10)
                sid = 0 if i < 10 else (1 if i < 20 else 2)
                lines.extend([
                    f"wp_pos=({x:.4f},0.0000,0.0000)",
                    f"wp_perp=(0.0000,0.0000,1.0000)",
                    f"wp_normal=(0.0000,1.0000,0.0000)",
                    f"wp_score=({sid},{x:.4f})",
                    "wp_branchID=(0)",
                ])
            # Pit branch waypoint: wp_score must remain untouched
            lines.extend([
                "wp_pos=(50.0000,0.0000,15.0000)",
                "wp_score=(0,99.9999)",
                "wp_branchID=(1)",
            ])
            aiw_path.write_text("\r\n".join(lines) + "\r\n", encoding="latin-1")

            track = rf2_cam_gen.parse_aiw_main_branch(aiw_path)
            # Invalid order / too short must raise
            with self.assertRaises(ValueError):
                rf2_cam_gen.validate_timing_sector_boundaries(track, (5, 5, 20))
            with self.assertRaises(ValueError):
                rf2_cam_gen.validate_timing_sector_boundaries(track, (0, 20, 10))

            res = rf2_cam_gen.write_aiw_timing_sectors(aiw_path, track, (2, 12, 24))
            self.assertTrue(res["ok"])
            self.assertTrue((pathlib.Path(td) / "test_track.AIW.bak").exists())

            reloaded = rf2_cam_gen.parse_aiw_main_branch(aiw_path)
            sec = rf2_cam_gen.get_track_timing_sectors(reloaded)
            self.assertEqual(sec["boundaries_wp"], [2, 12, 24])
            self.assertAlmostEqual(sec["sectors"][0]["end_lap_m"], 100.0, delta=1.0)
            self.assertAlmostEqual(sec["sectors"][1]["end_lap_m"], 220.0, delta=1.0)
            patched_txt = aiw_path.read_text(encoding="latin-1")
            self.assertIn("wp_score=(0,99.9999)", patched_txt)

    def test_studio_js_timing_sector_snap_and_undo(self) -> None:
        node_exe = shutil.which("node")
        if not node_exe:
            self.skipTest("Node.js not available for timing sector JS test")
        n_wp = 30
        track_pts = [[float(i * 10), 0.0, 0.0] for i in range(n_wp)]
        track_s = [float(i * 10) for i in range(n_wp)]
        init_sectors = {
            "source": "aiw_wp_score",
            "sf_wp": 0,
            "boundaries_wp": [0, 10, 20],
            "sectors": [
                {"id": 1, "label": "S1", "start_wp": 0, "end_wp": 10, "start_lap_m": 0.0, "end_lap_m": 100.0, "len_m": 100.0, "frac": 1 / 3},
                {"id": 2, "label": "S2", "start_wp": 10, "end_wp": 20, "start_lap_m": 100.0, "end_lap_m": 200.0, "len_m": 100.0, "frac": 1 / 3},
                {"id": 3, "label": "S3", "start_wp": 20, "end_wp": 0, "start_lap_m": 200.0, "end_lap_m": 300.0, "len_m": 100.0, "frac": 1 / 3},
            ],
        }
        payload = {
            "loaded": True, "display_name": "SectorTest", "slug": "sectortest", "source_kind": "loose",
            "track_len_m": 300.0, "track_len_exact_m": 300.0, "wp_step_m": 10.0,
            "n_wp": n_wp, "step": 1, "active_group": 1,
            "group_counts": {"1": 0, "2": 0, "3": 0, "4": 0},
            "track_xyz": track_pts, "track_wp_xyz": track_pts,
            "track_wp_lr_off": [[0, 0, 0, 0, 0, 0]] * n_wp,
            "track_s": track_s, "track_hp": [0] * n_wp,
            "sectors": init_sectors, "aiw_sectors": init_sectors, "aiw_path": "/tmp/test.AIW",
            "g1_xz": [], "crowd_xz": [], "cams": [], "overrides": {},
            "groups": {"1": {"cams": [], "overrides": {}}, "2": {"cams": [], "overrides": {}}, "3": {"cams": [], "overrides": {}}, "4": {"cams": [], "overrides": {}}},
        }
        html = rf2_cam_viewer.render_studio_html(payload)
        m = re.search(r"<script>\s*(.*?)\s*</script>", html, re.DOTALL)
        self.assertIsNotNone(m)
        js_code = m.group(1)
        ids = sorted(set(re.findall(r'id="([^"]+)"', html)))
        harness = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");
const jsCode = fs.readFileSync(process.argv[2], "utf8");
const ids = JSON.parse(process.argv[3]);

function makeEl(id) {
  const listeners = {};
  return {
    id, value: "", textContent: "", innerHTML: "", checked: false, disabled: false, dataset: {},
    style: { display: "" },
    parentElement: { getBoundingClientRect: () => ({ width: 800, height: 600 }) },
    getBoundingClientRect: () => ({ width: 800, height: 600 }),
    classList: { add() {}, remove() {}, toggle() {}, contains: () => false },
    setCustomValidity() {}, reportValidity() {}, focus() {},
    addEventListener(ev, fn) { (listeners[ev] = listeners[ev] || []).push(fn); },
    getContext(kind) {
      if (kind !== "2d") return null;
      return {
        setTransform() {}, clearRect() {}, save() {}, restore() {}, beginPath() {}, moveTo() {},
        lineTo() {}, arc() {}, stroke() {}, fill() {}, fillRect() {}, closePath() {}, fillText() {},
        setLineDash() {},
      };
    },
  };
}
const byId = Object.fromEntries(ids.map(id => [id, makeEl(id)]));
const gbtns = [1, 2, 3, 4].map(g => { const b = makeEl("g" + g); b.dataset = { g: String(g) }; return b; });
const secBtns = [0, 1, 2].map(i => { const b = makeEl("sec" + i); b.dataset = { secIdx: String(i) }; return b; });
const sandbox = {
  console, Math, Number, String, Boolean, Array, Object, Set, Map, JSON, Date, DataView, Float32Array,
  parseFloat, parseInt, isNaN, isFinite,
  performance: { now: () => 0 },
  location: { protocol: "http:" },
  confirm: () => true,
  requestAnimationFrame: () => 1,
  setTimeout: () => 1, clearTimeout: () => {}, setInterval: () => 1, clearInterval: () => {},
  fetch: async () => ({ ok: true, json: async () => ({ ok: true }) }),
  window: { addEventListener() {}, innerWidth: 1200, innerHeight: 800, location: { protocol: "http:" } },
  document: {
    hidden: false, activeElement: null, fullscreenElement: null,
    getElementById(id) { return byId[id] || (byId[id] = makeEl(id)); },
    querySelectorAll(sel) {
      if (sel === ".gbtn") return gbtns;
      if (sel === ".sec-boundary-btn") return secBtns;
      return [];
    },
    addEventListener() {},
  },
};
sandbox.globalThis = sandbox;
vm.runInNewContext(jsCode, sandbox);

// Click near x=250 (WP 25) while editing S2 (must snap to closest valid < S3=20, i.e. WP 19)
const snappedInvalidRegion = sandbox.findClosestValidSectorWp(250, 0, 1, [0, 10, 20]);
assert.strictEqual(snappedInvalidRegion, 19);

// Click near x=142 (WP 14) while editing S2
const snappedMid = sandbox.findClosestValidSectorWp(142, 0, 1, [0, 10, 20]);
assert.strictEqual(snappedMid, 14);
assert.strictEqual(sandbox.setTimingSectorBoundary(1, snappedMid, "Move S2 boundary"), true);
assert.deepStrictEqual(Array.from(sandbox.getSectorBoundariesWp()), [0, 14, 20]);
assert.ok(byId.lapScrubSectors.innerHTML.includes("0.14km"));

// Undo & Redo
sandbox.undoStudio();
assert.deepStrictEqual(Array.from(sandbox.getSectorBoundariesWp()), [0, 10, 20]);
sandbox.redoStudio();
assert.deepStrictEqual(Array.from(sandbox.getSectorBoundariesWp()), [0, 14, 20]);

// Reset to AIW
sandbox.resetTimingSectorsToAiw();
assert.deepStrictEqual(Array.from(sandbox.getSectorBoundariesWp()), [0, 10, 20]);
"""
        with tempfile.TemporaryDirectory() as td:
            js_path = pathlib.Path(td) / "studio_sec.js"
            h_path = pathlib.Path(td) / "harness.js"
            js_path.write_text(js_code, encoding="utf-8")
            h_path.write_text(harness, encoding="utf-8")
            proc = subprocess.run([node_exe, str(h_path), str(js_path), json.dumps(ids)], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, msg=f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")

    def test_studio_js_delete_activation_point_and_undo(self) -> None:
        node_exe = shutil.which("node")
        if not node_exe:
            self.skipTest("Node.js not installed")

        n_wp = 20
        step_m = 50.0
        track_wp_xyz = [[float(i * step_m), 0.0, 0.0] for i in range(n_wp)]
        track_s = [float(i * step_m) for i in range(n_wp)]
        cam_multi = {
            "idx": 0, "name": "CAM_MULTI", "type": "TrackingCam", "group": 1, "groups_mask": 3,
            "pos": [100.0, 6.0, 14.0], "aim": [100.0, 1.0, 0.0],
            "act": [100.0, 0.0, 0.0], "rad": 22.0, "act_wp": 2, "seg_s": 0, "seg_e": 5,
            "activation_points": [
                {"act": [100.0, 0.0, 0.0], "rad": 22.0, "act_wp": 2, "seg_s": 0, "seg_e": 5, "span_m": 250.0},
                {"act": [400.0, 0.0, 0.0], "rad": 26.0, "act_wp": 8, "seg_s": 5, "seg_e": 11, "span_m": 300.0},
                {"act": [700.0, 0.0, 0.0], "rad": 30.0, "act_wp": 14, "seg_s": 11, "seg_e": 16, "span_m": 250.0},
            ],
            "km": 0.10, "fov": 38.0, "fov_min": 38.0, "min_fov": 5.0, "max_zoom": 0.1,
            "clip_near": 0.5, "clip_far": 10000.0, "flags1": 0, "tier": "bank",
            "dy_g": 2.0, "dy_r": 2.0, "h_dist": 14.0, "vis_m": 250.0, "hp_clr": 50.0,
            "is_hp": False, "is_vil": False, "fol_hits": 0, "mov_rate": 0.0, "anchors": [], "ctrl_pts": [],
        }
        cam_single = {
            "idx": 1, "name": "CAM_SINGLE", "type": "TrackingCam", "group": 1, "groups_mask": 1,
            "pos": [900.0, 6.0, 14.0], "aim": [900.0, 1.0, 0.0],
            "act": [900.0, 0.0, 0.0], "rad": 18.0, "act_wp": 18, "seg_s": 16, "seg_e": 19,
            "activation_points": [
                {"act": [900.0, 0.0, 0.0], "rad": 18.0, "act_wp": 18, "seg_s": 16, "seg_e": 19, "span_m": 200.0},
            ],
            "km": 0.90, "fov": 38.0, "fov_min": 38.0, "min_fov": 5.0, "max_zoom": 0.1,
            "clip_near": 0.5, "clip_far": 10000.0, "flags1": 0, "tier": "bank",
            "dy_g": 2.0, "dy_r": 2.0, "h_dist": 14.0, "vis_m": 200.0, "hp_clr": 50.0,
            "is_hp": False, "is_vil": False, "fol_hits": 0, "mov_rate": 0.0, "anchors": [], "ctrl_pts": [],
        }
        cam_multi_g2 = json.loads(json.dumps(cam_multi))
        cam_multi_g2["group"] = 2
        payload = {
            **rf2_cam_viewer.empty_studio_payload(1),
            "loaded": True,
            "display_name": "Delete Act Point Test",
            "slug": "del_act_test",
            "track_len_m": 1000.0,
            "track_len_exact_m": 1000.0,
            "wp_step_m": step_m,
            "n_wp": n_wp,
            "step": 1,
            "track_xyz": track_wp_xyz,
            "track_wp_xyz": track_wp_xyz,
            "track_wp_lr_off": [[0.0, 4.0, 0.0, -4.0] for _ in range(n_wp)],
            "track_s": track_s,
            "track_hp": [0] * n_wp,
            "cams": [cam_multi, cam_single],
            "groups": {
                "1": {"cams": [cam_multi, cam_single], "overrides": {}},
                "2": {"cams": [cam_multi_g2], "overrides": {}},
                "3": {"cams": [], "overrides": {}},
                "4": {"cams": [], "overrides": {}},
            },
        }
        html_out = rf2_cam_viewer.render_studio_html(payload)
        self.assertIn('id="btnDelActPoint"', html_out)
        ids = sorted(set(re.findall(r'id="([^"]+)"', html_out)))
        script_m = re.search(r"<script>\n(.*)\n</script>", html_out, re.S)
        self.assertIsNotNone(script_m)
        js_code = script_m.group(1)

        harness = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");
const jsCode = fs.readFileSync(process.argv[2], "utf8");
const ids = JSON.parse(process.argv[3]);

function makeEl(id) {
  const listeners = {};
  return {
    id, value: "", textContent: "", innerHTML: "", title: "", checked: false, disabled: false, dataset: {},
    style: { display: "" },
    parentElement: { getBoundingClientRect: () => ({ width: 800, height: 600 }) },
    getBoundingClientRect: () => ({ width: 800, height: 600 }),
    classList: { add() {}, remove() {}, toggle() {}, contains: () => false },
    setCustomValidity() {}, reportValidity() {}, focus() {},
    addEventListener(ev, fn) { (listeners[ev] = listeners[ev] || []).push(fn); },
    dispatch(ev, payload = {}) {
      for (const fn of (listeners[ev] || [])) fn({ target: this, preventDefault() {}, stopPropagation() {}, ...payload });
    },
    getContext(kind) {
      if (kind !== "2d") return null;
      return {
        setTransform() {}, clearRect() {}, save() {}, restore() {}, beginPath() {}, moveTo() {},
        lineTo() {}, arc() {}, stroke() {}, fill() {}, fillRect() {}, closePath() {}, fillText() {},
        setLineDash() {},
      };
    },
  };
}
const byId = Object.fromEntries(ids.map(id => [id, makeEl(id)]));
const gbtns = [1, 2, 3, 4].map(g => { const b = makeEl("g" + g); b.dataset = { g: String(g) }; return b; });
const sandbox = {
  console, Math, Number, String, Boolean, Array, Object, Set, Map, JSON, Date, DataView, Float32Array,
  parseFloat, parseInt, isNaN, isFinite,
  performance: { now: () => 0 },
  location: { protocol: "http:" },
  confirm: () => true,
  requestAnimationFrame: () => 1,
  setTimeout: () => 1, clearTimeout: () => {}, setInterval: () => 1, clearInterval: () => {},
  fetch: async () => ({ ok: true, json: async () => ({ ok: true }) }),
  window: { addEventListener() {}, innerWidth: 1200, innerHeight: 800, location: { protocol: "http:" } },
  document: {
    hidden: false, activeElement: null, fullscreenElement: null,
    getElementById(id) { return byId[id] || (byId[id] = makeEl(id)); },
    querySelectorAll(sel) {
      if (sel === ".gbtn") return gbtns;
      return [];
    },
    addEventListener() {},
  },
};
sandbox.globalThis = sandbox;
const ctx = vm.createContext(sandbox);
vm.runInContext(jsCode, ctx);
const evalIn = expr => vm.runInContext(expr, ctx);

// 1. Single-point camera: delete button is disabled and clicking does not delete the last point
sandbox.selectCam(1, false);
assert.strictEqual(byId.btnDelActPoint.disabled, true);
byId.btnDelActPoint.dispatch("click");
assert.strictEqual(evalIn("cams[1].activation_points.length"), 1);

// 2. Multi-point shared camera: delete Point 1 (index 0, wp 2) -> wp 8 becomes primary across G1 & G2
sandbox.selectCam(0, false);
assert.strictEqual(byId.btnDelActPoint.disabled, false);
byId.btnDelActPoint.dispatch("click");
assert.strictEqual(evalIn("cams[0].activation_points.length"), 2);
assert.strictEqual(evalIn("cams[0].act_wp"), 8);
assert.strictEqual(evalIn("overrides['CAM_MULTI'].activation_points.length"), 2);
assert.strictEqual(evalIn("groupCams['2'].find(c => c.name === 'CAM_MULTI').activation_points.length"), 2);
assert.strictEqual(evalIn("groupCams['2'].find(c => c.name === 'CAM_MULTI').act_wp"), 8);
assert.strictEqual(evalIn("groupOverrides['2']['CAM_MULTI'].activation_points.length"), 2);
assert.strictEqual(byId.btnDelActPoint.disabled, false);

// 3. Switch to Point 2 (index 1, wp 14) and delete -> 1 point left, button disabled, clamped to index 0
byId.ovActPoint.value = "1";
byId.ovActPoint.dispatch("change");
byId.btnDelActPoint.dispatch("click");
assert.strictEqual(evalIn("cams[0].activation_points.length"), 1);
assert.strictEqual(evalIn("cams[0].act_wp"), 8);
assert.strictEqual(evalIn("selectedActivationPointIdx"), 0);
assert.strictEqual(byId.btnDelActPoint.disabled, true);

// Clicking again with 1 point left is a no-op
byId.btnDelActPoint.dispatch("click");
assert.strictEqual(evalIn("cams[0].activation_points.length"), 1);

// 4. Undo twice -> restores 2 points then 3 points (wp 2 primary in G1 & G2)
sandbox.undoStudio();
assert.strictEqual(evalIn("cams[0].activation_points.length"), 2);
assert.strictEqual(byId.btnDelActPoint.disabled, false);
sandbox.undoStudio();
assert.strictEqual(evalIn("cams[0].activation_points.length"), 3);
assert.strictEqual(evalIn("cams[0].act_wp"), 2);
assert.strictEqual(evalIn("groupCams['2'].find(c => c.name === 'CAM_MULTI').activation_points.length"), 3);
assert.strictEqual(byId.btnDelActPoint.disabled, false);

// 5. Redo -> re-deletes Point 1 (2 points, wp 8 primary)
sandbox.redoStudio();
assert.strictEqual(evalIn("cams[0].activation_points.length"), 2);
assert.strictEqual(evalIn("cams[0].act_wp"), 8);
"""
        with tempfile.TemporaryDirectory() as td:
            js_path = pathlib.Path(td) / "studio_del_act.js"
            h_path = pathlib.Path(td) / "harness.js"
            js_path.write_text(js_code, encoding="utf-8")
            h_path.write_text(harness, encoding="utf-8")
            proc = subprocess.run([node_exe, str(h_path), str(js_path), json.dumps(ids)], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, msg=f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")

    def test_studio_js_activation_rim_select_and_drag(self) -> None:
        node_exe = shutil.which("node")
        if not node_exe:
            self.skipTest("Node.js not installed")

        n_wp = 20
        step_m = 50.0
        track_wp_xyz = [[float(i * step_m), 0.0, 0.0] for i in range(n_wp)]
        track_s = [float(i * step_m) for i in range(n_wp)]
        cam_overlap = {
            "idx": 0, "name": "CAM_OVERLAP", "type": "TrackingCam", "group": 1, "groups_mask": 1,
            "pos": [100.0, 6.0, 0.0], "aim": [100.0, 1.0, 0.0],
            "act": [100.0, 0.0, 0.0], "rad": 40.0, "act_wp": 2, "seg_s": 0, "seg_e": 7,
            "activation_points": [
                {"act": [100.0, 0.0, 0.0], "rad": 40.0, "act_wp": 2, "seg_s": 0, "seg_e": 7, "span_m": 350.0},
            ],
            "km": 0.10, "fov": 38.0, "fov_min": 38.0, "min_fov": 5.0, "max_zoom": 0.1,
            "clip_near": 0.5, "clip_far": 10000.0, "flags1": 0, "tier": "bank",
            "dy_g": 2.0, "dy_r": 2.0, "h_dist": 0.0, "vis_m": 350.0, "hp_clr": 50.0,
            "is_hp": False, "is_vil": False, "fol_hits": 0, "mov_rate": 0.0, "anchors": [], "ctrl_pts": [],
        }
        cam_other = {
            "idx": 1, "name": "CAM_OTHER", "type": "TrackingCam", "group": 1, "groups_mask": 1,
            "pos": [600.0, 6.0, 40.0], "aim": [600.0, 1.0, 0.0],
            "act": [600.0, 0.0, 0.0], "rad": 35.0, "act_wp": 12, "seg_s": 7, "seg_e": 14,
            "activation_points": [
                {"act": [600.0, 0.0, 0.0], "rad": 35.0, "act_wp": 12, "seg_s": 7, "seg_e": 14, "span_m": 350.0},
                {"act": [800.0, 0.0, 0.0], "rad": 30.0, "act_wp": 16, "seg_s": 14, "seg_e": 19, "span_m": 250.0},
            ],
            "km": 0.60, "fov": 38.0, "fov_min": 38.0, "min_fov": 5.0, "max_zoom": 0.1,
            "clip_near": 0.5, "clip_far": 10000.0, "flags1": 0, "tier": "bank",
            "dy_g": 2.0, "dy_r": 2.0, "h_dist": 40.0, "vis_m": 350.0, "hp_clr": 50.0,
            "is_hp": False, "is_vil": False, "fol_hits": 0, "mov_rate": 0.0, "anchors": [], "ctrl_pts": [],
        }
        payload = {
            **rf2_cam_viewer.empty_studio_payload(1),
            "loaded": True,
            "display_name": "Rim Drag Test",
            "slug": "rim_drag_test",
            "track_len_m": 1000.0,
            "track_len_exact_m": 1000.0,
            "wp_step_m": step_m,
            "n_wp": n_wp,
            "step": 1,
            "track_xyz": track_wp_xyz,
            "track_wp_xyz": track_wp_xyz,
            "track_wp_lr_off": [[0.0, 4.0, 0.0, -4.0] for _ in range(n_wp)],
            "track_s": track_s,
            "track_hp": [0] * n_wp,
            "cams": [cam_overlap, cam_other],
            "groups": {
                "1": {"cams": [cam_overlap, cam_other], "overrides": {}},
                "2": {"cams": [], "overrides": {}},
                "3": {"cams": [], "overrides": {}},
                "4": {"cams": [], "overrides": {}},
            },
        }
        html_out = rf2_cam_viewer.render_studio_html(payload)
        ids = sorted(set(re.findall(r'id="([^"]+)"', html_out)))
        script_m = re.search(r"<script>\n(.*)\n</script>", html_out, re.S)
        self.assertIsNotNone(script_m)
        js_code = script_m.group(1)

        harness = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");
const jsCode = fs.readFileSync(process.argv[2], "utf8");
const ids = JSON.parse(process.argv[3]);

function makeEl(id) {
  const listeners = {};
  return {
    id, value: "", textContent: "", innerHTML: "", title: "", checked: false, disabled: false, dataset: {},
    style: { display: "" },
    parentElement: { getBoundingClientRect: () => ({ left: 0, top: 0, width: 800, height: 600 }) },
    getBoundingClientRect: () => ({ left: 0, top: 0, width: 800, height: 600 }),
    classList: { add() {}, remove() {}, toggle() {}, contains: () => false },
    setCustomValidity() {}, reportValidity() {}, focus() {},
    addEventListener(ev, fn) { (listeners[ev] = listeners[ev] || []).push(fn); },
    dispatch(ev, payload = {}) {
      for (const fn of (listeners[ev] || [])) fn({ target: this, preventDefault() {}, stopPropagation() {}, ...payload });
    },
    getContext(kind) {
      if (kind !== "2d") return null;
      return {
        setTransform() {}, clearRect() {}, save() {}, restore() {}, beginPath() {}, moveTo() {},
        lineTo() {}, arc() {}, stroke() {}, fill() {}, fillRect() {}, closePath() {}, fillText() {},
        setLineDash() {},
      };
    },
  };
}
const byId = Object.fromEntries(ids.map(id => [id, makeEl(id)]));
byId.chkAct.checked = true;
byId.chkG1.checked = true;
const gbtns = [1, 2, 3, 4].map(g => { const b = makeEl("g" + g); b.dataset = { g: String(g) }; return b; });
const winListeners = {};
const sandbox = {
  console, Math, Number, String, Boolean, Array, Object, Set, Map, JSON, Date, DataView, Float32Array,
  parseFloat, parseInt, isNaN, isFinite,
  performance: { now: () => 0 },
  location: { protocol: "http:" },
  confirm: () => true,
  requestAnimationFrame: () => 1,
  setTimeout: () => 1, clearTimeout: () => {}, setInterval: () => 1, clearInterval: () => {},
  fetch: async () => ({ ok: true, json: async () => ({ ok: true }) }),
  window: {
    addEventListener(ev, fn) { (winListeners[ev] = winListeners[ev] || []).push(fn); },
    dispatch(ev, payload = {}) {
      for (const fn of (winListeners[ev] || [])) fn({ preventDefault() {}, stopPropagation() {}, ...payload });
    },
    innerWidth: 1200, innerHeight: 800, location: { protocol: "http:" },
  },
  document: {
    hidden: false, activeElement: null, fullscreenElement: null,
    getElementById(id) { return byId[id] || (byId[id] = makeEl(id)); },
    querySelectorAll(sel) {
      if (sel === ".gbtn") return gbtns;
      return [];
    },
    addEventListener() {},
  },
};
sandbox.globalThis = sandbox;
const ctx = vm.createContext(sandbox);
vm.runInContext(jsCode, ctx);
const evalIn = expr => vm.runInContext(expr, ctx);

evalIn("view.scale = 1.0; view.cx = 0; view.cz = 0;");
sandbox.selectCam(0, false);

// 1. Left-drag outer rim of CAM_OVERLAP (cam directly on top of center [100, 0]) -> moves activation point preserving grab offset
let [sx, sy] = sandbox.w2s(140, 0);
byId.map.dispatch("mousedown", { button: 0, clientX: sx, clientY: sy, shiftKey: false, ctrlKey: false, metaKey: false });
[sx, sy] = sandbox.w2s(240, 0);
sandbox.window.dispatch("mousemove", { clientX: sx, clientY: sy, shiftKey: false });
sandbox.window.dispatch("mouseup", { clientX: sx, clientY: sy });
assert.strictEqual(evalIn("cams[0].act_wp"), 4);
assert.strictEqual(evalIn("cams[0].rad"), 40.0);
assert.strictEqual(Number(byId.ovDx.value), 0);

// 2. Shift+drag outer rim -> resizes radius instead of moving
[sx, sy] = sandbox.w2s(240, 0);
byId.map.dispatch("mousedown", { button: 0, clientX: sx, clientY: sy, shiftKey: true, ctrlKey: false, metaKey: false });
[sx, sy] = sandbox.w2s(265, 0);
sandbox.window.dispatch("mousemove", { clientX: sx, clientY: sy, shiftKey: true });
sandbox.window.dispatch("mouseup", { clientX: sx, clientY: sy });
assert.strictEqual(evalIn("cams[0].rad"), 65);
assert.strictEqual(evalIn("cams[0].act_wp"), 4);

// 3. Click unselected camera's outer rim (CAM_OTHER Point 2 at [800, 0], rad=30 -> rim [830, 0])
const histLenBeforeClick = evalIn("studioHistory.stack.length");
[sx, sy] = sandbox.w2s(830, 0);
byId.map.dispatch("mousedown", { button: 0, clientX: sx, clientY: sy, shiftKey: false, ctrlKey: false, metaKey: false });
sandbox.window.dispatch("mouseup", { clientX: sx, clientY: sy });
assert.strictEqual(evalIn("selectedIdx"), 1);
assert.strictEqual(evalIn("selectedActivationPointIdx"), 1);
assert.strictEqual(evalIn("studioHistory.stack.length"), histLenBeforeClick);
assert.strictEqual(evalIn("overrides['CAM_OTHER']"), undefined);

// Drag CAM_OTHER Point 2 rim +50m -> moves Point 2 from WP 16 (800m) to WP 17 (850m)
[sx, sy] = sandbox.w2s(830, 0);
byId.map.dispatch("mousedown", { button: 0, clientX: sx, clientY: sy, shiftKey: false, ctrlKey: false, metaKey: false });
[sx, sy] = sandbox.w2s(880, 0);
sandbox.window.dispatch("mousemove", { clientX: sx, clientY: sy, shiftKey: false });
sandbox.window.dispatch("mouseup", { clientX: sx, clientY: sy });
assert.strictEqual(evalIn("cams[1].activation_points[1].act_wp"), 17);
assert.strictEqual(evalIn("studioHistory.stack.length"), histLenBeforeClick + 1);
"""
        with tempfile.TemporaryDirectory() as td:
            js_path = pathlib.Path(td) / "studio_rim_drag.js"
            h_path = pathlib.Path(td) / "harness.js"
            js_path.write_text(js_code, encoding="utf-8")
            h_path.write_text(harness, encoding="utf-8")
            proc = subprocess.run([node_exe, str(h_path), str(js_path), json.dumps(ids)], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, msg=f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")

    def test_studio_js_camera_pool_counter_and_limit_confirm(self) -> None:
        node_exe = shutil.which("node")
        if not node_exe:
            self.skipTest("Node.js not installed")

        n_wp = 10
        step_m = 50.0
        track_wp_xyz = [[float(i * step_m), 0.0, 0.0] for i in range(n_wp)]
        track_s = [float(i * step_m) for i in range(n_wp)]

        def make_cam(idx: int, name: str, ctype: str = "TrackingCam", group: int = 1, groups_mask: int = 1, anchors=None):
            return {
                "idx": idx, "name": name, "type": ctype, "group": group, "groups_mask": groups_mask,
                "pos": [100.0, 6.0, 20.0], "aim": [100.0, 1.0, 0.0],
                "act": [100.0, 0.0, 0.0], "rad": 30.0, "act_wp": 2, "seg_s": 0, "seg_e": 5,
                "activation_points": [{"act": [100.0, 0.0, 0.0], "rad": 30.0, "act_wp": 2, "seg_s": 0, "seg_e": 5, "span_m": 250.0}],
                "km": 0.10, "fov": 38.0, "fov_min": 38.0, "min_fov": 5.0, "max_zoom": 0.1,
                "clip_near": 0.5, "clip_far": 10000.0, "flags1": 0, "tier": "flightpath" if anchors else "bank",
                "dy_g": 2.0, "dy_r": 2.0, "h_dist": 20.0, "vis_m": 250.0, "hp_clr": 50.0,
                "is_hp": False, "is_vil": False, "fol_hits": 0, "mov_rate": 0.04 if anchors else 0.0,
                "anchors": anchors or [], "ctrl_pts": anchors or [],
            }

        cam_shared = make_cam(0, "CAM_SHARED", "TrackingCam", 1, 3)  # shared in G1 and G2
        cam_fp = make_cam(1, "CAM_FP", "TrackingCam", 1, 1, anchors=[[50.0, 3.0, 10.0], [100.0, 3.0, 10.0], [150.0, 3.0, 10.0]])
        cam_g2_static = make_cam(1, "CAM_G2_STATIC", "StaticCam", 2, 2)
        cam_g3_track = make_cam(0, "CAM_G3_TRACK", "TrackingCam", 3, 4)
        cam_g4_static = make_cam(0, "CAM_G4_STATIC", "StaticCam", 4, 8)

        payload = {
            **rf2_cam_viewer.empty_studio_payload(1),
            "loaded": True,
            "display_name": "Pool Counter Test",
            "slug": "pool_counter_test",
            "track_len_m": 500.0,
            "track_len_exact_m": 500.0,
            "wp_step_m": step_m,
            "n_wp": n_wp,
            "step": 1,
            "track_xyz": track_wp_xyz,
            "track_wp_xyz": track_wp_xyz,
            "track_wp_lr_off": [[0.0, 4.0, 0.0, -4.0] for _ in range(n_wp)],
            "track_s": track_s,
            "track_hp": [0] * n_wp,
            "cams": [cam_shared, cam_fp],
            "groups": {
                "1": {"cams": [cam_shared, cam_fp], "overrides": {}},
                "2": {"cams": [cam_shared, cam_g2_static], "overrides": {}},
                "3": {"cams": [cam_g3_track], "overrides": {}},
                "4": {"cams": [cam_g4_static], "overrides": {}},
            },
        }
        html_out = rf2_cam_viewer.render_studio_html(payload)
        ids = sorted(set(re.findall(r'id="([^"]+)"', html_out)))
        script_m = re.search(r"<script>\n(.*)\n</script>", html_out, re.S)
        self.assertIsNotNone(script_m)
        js_code = script_m.group(1)

        harness = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");
const jsCode = fs.readFileSync(process.argv[2], "utf8");
const ids = JSON.parse(process.argv[3]);

function makeEl(id) {
  const listeners = {};
  const classes = new Set();
  return {
    id, value: "", textContent: "", innerHTML: "", title: "", checked: false, disabled: false, dataset: {},
    style: { display: "" },
    parentElement: { getBoundingClientRect: () => ({ left: 0, top: 0, width: 800, height: 600 }) },
    getBoundingClientRect: () => ({ left: 0, top: 0, width: 800, height: 600 }),
    classList: {
      add(...cs) { for (const c of cs) classes.add(c); },
      remove(...cs) { for (const c of cs) classes.delete(c); },
      toggle(c, force) {
        if (force === undefined) {
          if (classes.has(c)) { classes.delete(c); return false; }
          classes.add(c); return true;
        }
        if (force) classes.add(c); else classes.delete(c);
        return Boolean(force);
      },
      contains(c) { return classes.has(c); },
    },
    setCustomValidity() {}, reportValidity() {}, focus() {},
    addEventListener(ev, fn) { (listeners[ev] = listeners[ev] || []).push(fn); },
    dispatch(ev, payload = {}) {
      for (const fn of (listeners[ev] || [])) fn({ target: this, preventDefault() {}, stopPropagation() {}, ...payload });
    },
    getContext(kind) {
      if (kind !== "2d") return null;
      return {
        setTransform() {}, clearRect() {}, save() {}, restore() {}, beginPath() {}, moveTo() {},
        lineTo() {}, arc() {}, stroke() {}, fill() {}, fillRect() {}, closePath() {}, fillText() {},
        setLineDash() {},
      };
    },
  };
}
const byId = Object.fromEntries(ids.map(id => [id, makeEl(id)]));
const gbtns = [1, 2, 3, 4].map(g => { const b = makeEl("g" + g); b.dataset = { g: String(g) }; return b; });
let confirmResult = true;
const confirmCalls = [];
const sandbox = {
  console, Math, Number, String, Boolean, Array, Object, Set, Map, JSON, Date, DataView, Float32Array,
  parseFloat, parseInt, isNaN, isFinite,
  performance: { now: () => 0 },
  location: { protocol: "http:" },
  confirm: (msg) => { confirmCalls.push(String(msg)); return confirmResult; },
  requestAnimationFrame: () => 1,
  setTimeout: () => 1, clearTimeout: () => {}, setInterval: () => 1, clearInterval: () => {},
  fetch: async () => ({ ok: true, json: async () => ({ ok: true }) }),
  window: { addEventListener() {}, innerWidth: 1200, innerHeight: 800, location: { protocol: "http:" } },
  document: {
    hidden: false, activeElement: null, fullscreenElement: null,
    getElementById(id) { return byId[id] || (byId[id] = makeEl(id)); },
    querySelectorAll(sel) {
      if (sel === ".gbtn") return gbtns;
      return [];
    },
    addEventListener() {},
  },
};
sandbox.globalThis = sandbox;
const ctx = vm.createContext(sandbox);
vm.runInContext(jsCode, ctx);
const evalIn = expr => vm.runInContext(expr, ctx);

(async () => {
  // 1. Initial render: CAM_SHARED (G1+G2) counted once, CAM_FP (3 anchors) counted as 1 TrackingCam,
  // CAM_G3_TRACK -> total Tracking = 3; CAM_G2_STATIC + CAM_G4_STATIC -> total Static = 2.
  assert.strictEqual(byId.poolTrackPill.textContent, "Tracking: 3/512 (509 free)");
  assert.strictEqual(byId.poolStaticPill.textContent, "Static: 2/512 (510 free)");
  assert.ok(byId.poolCounterBar.title.includes("Shared active cameras deduplicated: 1"));
  assert.ok(byId.poolCounterBar.title.includes("G1: 2 tracking, 0 static"));
  assert.ok(byId.poolCounterBar.title.includes("G2: 1 tracking, 1 static"));
  assert.ok(byId.poolCounterBar.title.includes("G3: 1 tracking, 0 static"));
  assert.ok(byId.poolCounterBar.title.includes("G4: 0 tracking, 1 static"));

  // 2. Delete & restore via btnDelCam + btnBulkDel / btnBulkRestore
  sandbox.selectCam(1, false); // CAM_FP
  byId.btnDelCam.dispatch("click");
  assert.strictEqual(byId.poolTrackPill.textContent, "Tracking: 2/512 (510 free)");
  byId.btnDelCam.dispatch("click"); // restore
  assert.strictEqual(byId.poolTrackPill.textContent, "Tracking: 3/512 (509 free)");

  evalIn("selectedIdxs = new Set([0, 1]);");
  byId.btnBulkDel.dispatch("click"); // deletes CAM_SHARED (from G1+G2) and CAM_FP
  assert.strictEqual(byId.poolTrackPill.textContent, "Tracking: 1/512 (511 free)");
  byId.btnBulkRestore.dispatch("click");
  assert.strictEqual(byId.poolTrackPill.textContent, "Tracking: 3/512 (509 free)");

  // 3. Switch type via ovType (TrackingCam -> StaticCam -> TrackingCam)
  sandbox.selectCam(1, false);
  byId.ovType.value = "StaticCam";
  byId.ovType.dispatch("input");
  assert.strictEqual(byId.poolTrackPill.textContent, "Tracking: 2/512 (510 free)");
  assert.strictEqual(byId.poolStaticPill.textContent, "Static: 3/512 (509 free)");
  byId.ovType.value = "TrackingCam";
  byId.ovType.dispatch("input");
  assert.strictEqual(byId.poolTrackPill.textContent, "Tracking: 3/512 (509 free)");
  assert.strictEqual(byId.poolStaticPill.textContent, "Static: 2/512 (510 free)");

  // 4. Warning class at <= 32 free (480 used -> 32 free)
  evalIn(`(() => {
    for (let i = 0; i < 477; i++) {
      groupCams["3"].push({
        idx: i + 1, name: "FILL_T_" + i, type: "TrackingCam", group: 3, groups_mask: 4,
        pos: [0, 5, 0], aim: [0, 1, 0], act: [0, 0, 0], rad: 14, act_wp: 0, seg_s: 0, seg_e: 1,
        activation_points: [{ act: [0, 0, 0], rad: 14, act_wp: 0 }],
        km: 0, fov: 35, fov_min: 35, min_fov: 5, max_zoom: 0.1, clip_near: 0.5, clip_far: 10000,
        flags1: 0, tier: "bank", dy_g: 2, dy_r: 2, h_dist: 10, vis_m: 100, hp_clr: 50,
        is_hp: false, is_vil: false, fol_hits: 0, mov_rate: 0, anchors: [], ctrl_pts: [],
      });
    }
    refreshPoolCounter();
  })()`);
  assert.strictEqual(byId.poolTrackPill.textContent, "Tracking: 480/512 (32 free)");
  assert.strictEqual(byId.poolTrackPill.classList.contains("warn"), true);
  assert.strictEqual(byId.poolTrackPill.classList.contains("over"), false);

  // Fill TrackingCam up to exactly 512 -> 0 free + "over" class
  evalIn(`(() => {
    for (let i = 477; i < 509; i++) {
      groupCams["3"].push({
        idx: i + 1, name: "FILL_T_" + i, type: "TrackingCam", group: 3, groups_mask: 4,
        pos: [0, 5, 0], aim: [0, 1, 0], act: [0, 0, 0], rad: 14, act_wp: 0, seg_s: 0, seg_e: 1,
        activation_points: [{ act: [0, 0, 0], rad: 14, act_wp: 0 }],
        km: 0, fov: 35, fov_min: 35, min_fov: 5, max_zoom: 0.1, clip_near: 0.5, clip_far: 10000,
        flags1: 0, tier: "bank", dy_g: 2, dy_r: 2, h_dist: 10, vis_m: 100, hp_clr: 50,
        is_hp: false, is_vil: false, fol_hits: 0, mov_rate: 0, anchors: [], ctrl_pts: [],
      });
    }
    refreshPoolCounter();
  })()`);
  assert.strictEqual(byId.poolTrackPill.textContent, "Tracking: 512/512 (0 free)");
  assert.strictEqual(byId.poolTrackPill.classList.contains("over"), true);
  assert.strictEqual(byId.poolTrackPill.classList.contains("warn"), false);

  // 5a. Adding flightpath / map camera at 512 calls confirm(); false aborts, true allows (+1 over)
  const countBeforeAdd = evalIn("cams.length");
  confirmResult = false;
  confirmCalls.length = 0;
  byId.btnNewFpCam.dispatch("click");
  assert.strictEqual(confirmCalls.length, 1);
  assert.strictEqual(evalIn("cams.length"), countBeforeAdd);

  await sandbox.createCameraAt(120, 15);
  assert.strictEqual(confirmCalls.length, 2);
  assert.strictEqual(evalIn("cams.length"), countBeforeAdd);

  confirmResult = true;
  byId.btnNewFpCam.dispatch("click");
  assert.strictEqual(confirmCalls.length, 3);
  assert.strictEqual(evalIn("cams.length"), countBeforeAdd + 1);
  assert.strictEqual(byId.poolTrackPill.textContent, "Tracking: 513/512 (+1 over)");
  assert.strictEqual(byId.poolTrackPill.classList.contains("over"), true);

  // 5b. Switching ovType to StaticCam when StaticCam === 512 calls confirm(); false reverts, true allows
  evalIn(`(() => {
    for (let i = 0; i < 510; i++) {
      groupCams["4"].push({
        idx: i + 1, name: "FILL_S_" + i, type: "StaticCam", group: 4, groups_mask: 8,
        pos: [0, 5, 0], aim: [0, 1, 0], act: [0, 0, 0], rad: 14, act_wp: 0, seg_s: 0, seg_e: 1,
        activation_points: [{ act: [0, 0, 0], rad: 14, act_wp: 0 }],
        km: 0, fov: 35, fov_min: 35, min_fov: 5, max_zoom: 0.1, clip_near: 0.5, clip_far: 10000,
        flags1: 0, tier: "static", dy_g: 2, dy_r: 2, h_dist: 10, vis_m: 100, hp_clr: 50,
        is_hp: false, is_vil: false, fol_hits: 0, mov_rate: 0, anchors: [], ctrl_pts: [],
      });
    }
    refreshPoolCounter();
  })()`);
  assert.strictEqual(byId.poolStaticPill.textContent, "Static: 512/512 (0 free)");

  sandbox.selectCam(1, false); // CAM_FP (TrackingCam)
  confirmResult = false;
  confirmCalls.length = 0;
  byId.ovType.value = "StaticCam";
  byId.ovType.dispatch("input");
  assert.strictEqual(confirmCalls.length, 1);
  assert.strictEqual(byId.ovType.value, "TrackingCam");
  assert.strictEqual(evalIn("cams[1].type"), "TrackingCam");
  assert.strictEqual(byId.poolStaticPill.textContent, "Static: 512/512 (0 free)");

  confirmResult = true;
  byId.ovType.value = "StaticCam";
  byId.ovType.dispatch("input");
  assert.strictEqual(confirmCalls.length, 2);
  assert.strictEqual(evalIn("cams[1].type"), "StaticCam");
  assert.strictEqual(byId.poolStaticPill.textContent, "Static: 513/512 (+1 over)");
  assert.strictEqual(byId.poolStaticPill.classList.contains("over"), true);
})().catch(err => { console.error(err); process.exit(1); });
"""
        with tempfile.TemporaryDirectory() as td:
            js_path = pathlib.Path(td) / "studio_pool_counter.js"
            h_path = pathlib.Path(td) / "harness.js"
            js_path.write_text(js_code, encoding="utf-8")
            h_path.write_text(harness, encoding="utf-8")
            proc = subprocess.run([node_exe, str(h_path), str(js_path), json.dumps(ids)], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, msg=f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")

    def test_helicam_multi_activation_points_cover_full_flightpath(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            track_dir, _ = _build_synthetic_circuit(root)
            layout = rf2_tracks.select_single_layout(track_dir, cache_root=root / "cache")
            track = rf2_cam_gen.parse_aiw_main_branch(layout.aiw_path)
            geom = rf2_gmt.build_or_load_track_geometry(layout.scn_path, layout.gmt_dirs, layout.cache_dir / "geom_cache.npz")
            village = rf2_cam_gen.detect_village_mask(track, geom)
            ref_world = np.empty((0, 3), dtype=np.float64)

            def assert_signed_distance_flightpaths(cams: list[rf2_cam_gen.PlacedCam]) -> None:
                anchors: list[tuple[int, np.ndarray, float]] = []
                for ci, cam in enumerate(cams):
                    for pt in rf2_cam_gen.activation_points_for_cam(cam):
                        anchors.append((ci, pt.pos, float(pt.radius)))
                act_pos = np.asarray([a[1] for a in anchors], dtype=np.float64)
                act_rad = np.asarray([a[2] for a in anchors], dtype=np.float64)
                act_cam = np.asarray([a[0] for a in anchors], dtype=np.int32)
                for ci, cam in enumerate(cams):
                    if cam.tier != "helicam":
                        continue
                    self.assertEqual(len(cam.activation_points), 3, cam.name)
                    for sample_pt in (cam.control_points[0], cam.control_points[len(cam.control_points) // 2], cam.control_points[-1]):
                        d_xz = (track.pts[:, 0] - sample_pt[0]) ** 2 + (track.pts[:, 2] - sample_pt[2]) ** 2
                        wi = int(np.argmin(d_xz))
                        car = track.pts[wi]
                        scores = np.linalg.norm(act_pos - car[None, :], axis=1) - act_rad
                        winner = int(act_cam[int(np.argmin(scores))])
                        self.assertEqual(winner, ci, f"{cam.name} lost ownership at wp={wi} during its flightpath")

            # 1. Full helicam preset
            heli_cams, _ = rf2_cam_gen.generate_preset_group(
                track, geom, ref_world, village, preset="helicam", target_group=2, target_count=3
            )
            self.assertEqual(len(heli_cams), 3)
            for c in heli_cams:
                self.assertEqual(len(c.activation_points), 3)
                wps = [p.wp_idx for p in c.activation_points]
                d1 = (wps[1] - wps[0]) % len(track.pts)
                d2 = (wps[2] - wps[1]) % len(track.pts)
                self.assertGreater(d1, 0)
                self.assertGreater(d2, 0)
                blk = rf2_cam_gen.format_cam_block(c)
                self.assertEqual(blk.count("ActivationLocation="), 3)
                self.assertEqual(blk.count("ActivationRadius="), 3)

            heli_path = root / "heli_multi.cam"
            rf2_cam_gen.write_cam_file(layout.cam_path, heli_path, heli_cams, target_group=2)
            reloaded = rf2_cam_gen.parse_cam_group_to_placed(heli_path, track, 2, geom=geom)
            self.assertEqual([len(c.activation_points) for c in reloaded], [3, 3, 3])
            assert_signed_distance_flightpaths(reloaded)

            audit_heli = rf2_cam_gen.audit_cam_group(heli_path, track, 2, geom=geom)
            for lname in ("left", "center", "right"):
                self.assertEqual(audit_heli["lines"][lname]["missed"], 0, lname)
                self.assertEqual(audit_heli["lines"][lname]["monotonic_violations"], 0, lname)
            self.assertEqual(audit_heli["swap_risk_camera_count"], 0, audit_heli.get("swap_risk_details"))

            # 2. TV + Helicam preset
            mix_cams, _ = rf2_cam_gen.generate_preset_group(
                track, geom, ref_world, village, preset="tv_helicam", target_group=3, target_count=8, helicam_ratio=0.35
            )
            self.assertTrue(any(c.tier == "helicam" and len(c.activation_points) == 3 for c in mix_cams))
            assert_signed_distance_flightpaths(mix_cams)
            mix_path = root / "mix_multi.cam"
            rf2_cam_gen.write_cam_file(layout.cam_path, mix_path, mix_cams, target_group=3)
            audit_mix = rf2_cam_gen.audit_cam_group(mix_path, track, 3, geom=geom)
            for lname in ("left", "center", "right"):
                self.assertEqual(audit_mix["lines"][lname]["missed"], 0, lname)

            # 3. Selected-sector regeneration with helicam
            tv_cams, _ = rf2_cam_gen.generate_preset_group(
                track, geom, ref_world, village, preset="tv", target_group=4, target_count=8
            )
            sel_names = {tv_cams[4].name, tv_cams[5].name, tv_cams[6].name}
            merged, new_names, _ = rf2_cam_gen.regenerate_selected_sectors(
                track, geom, tv_cams, sel_names, ref_world, village, preset="helicam", target_group=4, target_count=1
            )
            self.assertTrue(any(c.tier == "helicam" and c.name in new_names and len(c.activation_points) == 3 for c in merged))
            assert_signed_distance_flightpaths(merged)
            part_path = root / "part_multi.cam"
            rf2_cam_gen.write_cam_file(layout.cam_path, part_path, merged, target_group=4)
            audit_part = rf2_cam_gen.audit_cam_group(part_path, track, 4, geom=geom)
            for lname in ("left", "center", "right"):
                self.assertEqual(audit_part["lines"][lname]["missed"], 0, lname)

            # 4. Studio JS contiguous playback helper present
            html = rf2_cam_viewer.render_studio_html(rf2_cam_viewer.empty_studio_payload(active_group=2))
            self.assertIn("getContiguousCameraSegment", html)

    def test_update_timing_xsector_gmts_relocates_meshes_and_preserves_normals_and_tail(self) -> None:
        def make_xsector_gmt3(center_x: float, center_y: float, center_z: float, width: float = 12.0) -> bytes:
            # Plane initially facing +Z (tri0_cross = (0,0,+1) along travel_tang, vnorm = (0,0,-1) facing oncoming car)
            hw = width * 0.5
            verts = np.array(
                [
                    [center_x + hw, center_y + 12.5, center_z],
                    [center_x - hw, center_y + 12.5, center_z],
                    [center_x - hw, center_y - 12.5, center_z],
                    [center_x + hw, center_y - 12.5, center_z],
                ],
                dtype=np.float64,
            )
            tris = np.array([[0, 1, 2], [2, 3, 0]], dtype=np.uint16)
            nv = 4
            ni = 6
            stride = 96
            n_floats = stride // 4
            v_buf = np.zeros((nv, n_floats), dtype=np.float32)
            v_buf[:, :3] = verts.astype(np.float32)
            v_buf[:, 3:6] = np.array([0.0, 0.0, -1.0], dtype=np.float32)

            nsub = 1
            nfaces = 2
            nnorm = 1
            face_start = 888 + nsub * 156
            norm_start = face_start + nfaces * 32
            vert_start = norm_start + nnorm * 16
            idx_start = vert_start + nv * stride
            end_off = idx_start + ni * 2
            tail = b"\x01\x00\x00\x00MAT_TIMING_TEST\x00\xab\xcd\xef"

            hdr = bytearray(vert_start)
            struct.pack_into("<2I", hdr, 0, end_off - 4, 0x04000000)
            bmin = verts.min(axis=0)
            bmax = verts.max(axis=0)
            ctr = 0.5 * (bmin + bmax)
            rad = float(np.max(np.linalg.norm(verts - ctr[None, :], axis=1)))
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
                    struct.pack_into("<3f", hdr, box_off + ci * 12, cx, cy, cz)
            struct.pack_into("<6f", hdr, 200, float(bmin[0]), float(bmin[1]), float(bmin[2]), float(bmax[0]), float(bmax[1]), float(bmax[2]))
            struct.pack_into("<f3f3f", hdr, 224, rad, float(ctr[0]), float(ctr[1]), float(ctr[2]), float(ctr[0]), float(ctr[1]), float(ctr[2]))

            struct.pack_into("<10I", hdr, 316, nv, vert_start - 4, ni, idx_start - 4, nsub, 968, nfaces, face_start - 4, nnorm, norm_start - 4)
            struct.pack_into("<4I", hdr, 888, 0, nv, 0, ni)
            struct.pack_into("<4I", hdr, 888 + 24, 0, 0, 0, 0)

            for fi, (i0, i1, i2) in enumerate(tris):
                f_off = face_start + fi * 32
                fv = verts[[i0, i1, i2]]
                fc = fv.mean(axis=0)
                fr = float(np.max(np.linalg.norm(fv - fc[None, :], axis=1)))
                struct.pack_into("<3H", hdr, f_off, int(i0), int(i1), int(i2))
                struct.pack_into("<3f", hdr, f_off + 16, float(fc[0]), float(fc[1]), float(fc[2]))
                struct.pack_into("<f", hdr, f_off + 28, fr)
            struct.pack_into("<3fI", hdr, norm_start, 0.0, 0.0, -1.0, 1)

            return bytes(hdr) + v_buf.tobytes() + tris.tobytes() + tail

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            track_dir, _ = _build_synthetic_circuit(root)
            layout = rf2_tracks.select_single_layout(track_dir, cache_root=root / "cache")
            track = rf2_cam_gen.parse_aiw_main_branch(layout.aiw_path)
            gmt_dir = layout.gmt_dirs[0]

            # Write timing GMTs (including custom layout filename xsector2s.gmt)
            xs1_orig = make_xsector_gmt3(0.0, 0.0, -20.0, width=10.0)
            xs2_orig = make_xsector_gmt3(0.0, 0.0, -40.0, width=10.0)
            xf_orig = make_xsector_gmt3(0.0, 0.0, 0.0, width=18.0)
            (gmt_dir / "xsector1.gmt").write_bytes(xs1_orig)
            (gmt_dir / "xsector2s.gmt").write_bytes(xs2_orig)
            (gmt_dir / "xfinish.gmt").write_bytes(xf_orig)

            # Append Render=False timing instances to SCN (matching real rF2 SCNs)
            scn_txt = layout.scn_path.read_text(encoding="latin-1")
            scn_txt += (
                "\nInstance=xfinish\n{\n  Render=False\n  MeshFile=xfinish.gmt CollTarget=True HATTarget=False\n}\n"
                "Instance=xsector1\n{\n  Render=False\n  MeshFile=xsector1.gmt CollTarget=True HATTarget=False\n}\n"
                "Instance=xsector2\n{\n  Render=False\n  MeshFile=xsector2s.gmt CollTarget=True HATTarget=False\n}\n"
            )
            layout.scn_path.write_text(scn_txt, encoding="latin-1")

            # Choose waypoints with clearly different headings around the loop
            sf_wp, s2_wp, s3_wp = 0, 40, 100
            res = rf2_gmt.update_timing_xsector_gmts(
                layout.scn_path,
                layout.gmt_dirs,
                track,
                (sf_wp, s2_wp, s3_wp),
                update_finish=False,
                make_backup=True,
            )
            self.assertEqual(res["warnings"], [])
            self.assertEqual([u["filename"] for u in res["updated"]], ["xsector1.gmt", "xsector2s.gmt"])
            self.assertTrue((gmt_dir / "xsector1.gmt.bak").exists())
            self.assertTrue((gmt_dir / "xsector2s.gmt.bak").exists())
            # xfinish must remain untouched when update_finish=False
            self.assertEqual((gmt_dir / "xfinish.gmt").read_bytes(), xf_orig)
            self.assertFalse((gmt_dir / "xfinish.gmt.bak").exists())

            for fname, wp_idx in (("xsector1.gmt", s2_wp), ("xsector2s.gmt", s3_wp)):
                gp = gmt_dir / fname
                patched = gp.read_bytes()
                self.assertEqual(patched[-len(b"\x01\x00\x00\x00MAT_TIMING_TEST\x00\xab\xcd\xef"):], b"\x01\x00\x00\x00MAT_TIMING_TEST\x00\xab\xcd\xef")

                v_raw, tris, stride = rf2_gmt._read_gmt_raw_buffers(gp)
                verts = v_raw[:, :3]
                bmin, bmax = rf2_gmt.read_gmt_bbox(gp)
                self.assertTrue(np.allclose(bmin, verts.min(axis=0), atol=1e-4))
                self.assertTrue(np.allclose(bmax, verts.max(axis=0), atol=1e-4))

                # Center X/Z matches target waypoint; width widened to >= 20m
                ctr_xz = verts.mean(axis=0)[[0, 2]]
                self.assertTrue(np.allclose(ctr_xz, track.pts[wp_idx, [0, 2]], atol=0.1))
                xz_width = float(np.linalg.norm(verts.max(axis=0)[[0, 2]] - verts.min(axis=0)[[0, 2]]))
                self.assertGreaterEqual(xz_width, 19.9)

                # Travel tangent alignment: tri0_cross along +tang, vertex normal opposite -tang
                t_xz = np.array([track.tang[wp_idx, 0], 0.0, track.tang[wp_idx, 2]])
                t_xz /= np.linalg.norm(t_xz)
                v0, v1, v2 = verts[tris[0, 0]], verts[tris[0, 1]], verts[tris[0, 2]]
                fn = np.cross(v1 - v0, v2 - v0)
                fn /= np.linalg.norm(fn)
                self.assertGreater(float(np.dot(fn, t_xz)), 0.99)
                self.assertLess(float(np.dot(v_raw[0, 3:6], t_xz)), -0.99)

                # Collision face centroid and face normal table also updated
                face_start = 888 + 156
                norm_start = face_start + 2 * 32
                f_ctr = np.array(struct.unpack_from("<3f", patched, face_start + 16))
                expected_f_ctr = verts[tris[0]].mean(axis=0)
                self.assertTrue(np.allclose(f_ctr, expected_f_ctr, atol=1e-3))
                f_norm = np.array(struct.unpack_from("<3f", patched, norm_start))
                self.assertLess(float(np.dot(f_norm, t_xz)), -0.99)

            # Now test update_finish=True when S/F changes
            res_sf = rf2_gmt.update_timing_xsector_gmts(
                layout.scn_path,
                layout.gmt_dirs,
                track,
                (5, s2_wp, s3_wp),
                update_finish=True,
                make_backup=True,
            )
            self.assertEqual([u["object"] for u in res_sf["updated"]], ["xfinish", "xsector1", "xsector2"])
            self.assertTrue((gmt_dir / "xfinish.gmt.bak").exists())
            xf_verts, _ = rf2_gmt.read_gmt_mesh(gmt_dir / "xfinish.gmt")
            self.assertTrue(np.allclose(xf_verts.mean(axis=0)[[0, 2]], track.pts[5, [0, 2]], atol=0.1))

    def test_trackside_props_classification_cache_roundtrip_and_mesh_range(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            track_dir, layout_dir = _build_synthetic_circuit(root)
            gmt_dir = track_dir / "Assets" / "GMT"

            # Generic trackside props (sign, lamp post, TV truck) + skipped sky/hidden
            prop_v = np.array(
                [
                    [0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 4.0, 0.0], [0.0, 4.0, 0.0],
                    [0.0, 0.0, 2.0], [2.0, 0.0, 2.0], [2.0, 4.0, 2.0], [0.0, 4.0, 2.0],
                ],
                dtype=np.float32,
            )
            prop_t = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]], dtype=np.int32)
            _write_gmt3(gmt_dir / "sign_100m.gmt", prop_v + np.array([-70.0, 0.0, 30.0], dtype=np.float32), prop_t)
            _write_gmt3(gmt_dir / "lamp_post01.gmt", prop_v, prop_t)
            _write_gmt3(gmt_dir / "truck_tv.gmt", prop_v + np.array([-66.0, 0.0, 50.0], dtype=np.float32), prop_t)
            _write_gmt3(gmt_dir / "sky_dome.gmt", prop_v, prop_t)
            _write_gmt3(gmt_dir / "hidden_prop.gmt", prop_v, prop_t)

            # High-detail prop at 350m to verify 450m near_r2 keeps it undecimated
            _write_gmt3(gmt_dir / "board_far350.gmt", prop_v + np.array([350.0, 0.0, 0.0], dtype=np.float32), prop_t)

            scn_path = layout_dir / "CIRCUIT_A.SCN"
            scn_path.write_text(
                scn_path.read_text(encoding="latin-1")
                + "\nInstance=sign_100m\n{\n  MeshFile=sign_100m.gmt CollTarget=False HATTarget=False\n}\n"
                + "Instance=lamp_post01\n{\n  MeshFile=lamp_post01.gmt CollTarget=True HATTarget=False\n  Pos=(-68.0, 0.0, 40.0)\n}\n"
                + "Instance=lamp_post02\n{\n  MeshFile=lamp_post01.gmt CollTarget=True HATTarget=False\n  Pos=(-60.0, 0.0, 42.0)\n}\n"
                + "Instance=truck_tv\n{\n  MeshFile=truck_tv.gmt CollTarget=False HATTarget=False\n}\n"
                + "Instance=board_far350\n{\n  MeshFile=board_far350.gmt CollTarget=False HATTarget=False\n}\n"
                + "Instance=sky_dome\n{\n  MeshFile=sky_dome.gmt CollTarget=False HATTarget=False\n}\n"
                + "Instance=hidden_prop\n{\n  Render=False\n  MeshFile=hidden_prop.gmt CollTarget=False HATTarget=False\n}\n",
                encoding="latin-1",
            )

            classes = rf2_gmt.classify_scn_meshes(scn_path, [gmt_dir])
            prop_names = {p.name.lower() for p, _ in classes["props"]}
            bldg_names = {p.name.lower() for p, _ in classes["buildings"]}
            self.assertTrue({"sign_100m.gmt", "lamp_post01.gmt", "truck_tv.gmt", "board_far350.gmt"}.issubset(prop_names))
            self.assertEqual(sum(1 for p, _ in classes["props"] if p.name.lower() == "lamp_post01.gmt"), 2)
            self.assertNotIn("sky_dome.gmt", prop_names | bldg_names)
            self.assertNotIn("hidden_prop.gmt", prop_names | bldg_names)
            self.assertNotIn("lamp_post01.gmt", bldg_names)

            cache_path = root / "cache" / "geom_cache.npz"
            geom = rf2_gmt.build_or_load_track_geometry(scn_path, [gmt_dir], cache_path, rebuild=True)
            self.assertGreater(len(geom.prop_tris), 0)
            # Both repeated lamp_post01 instances are placed at their distinct Pos= offsets
            self.assertGreater(len(geom._query_box_prop_tris(-61.0, -57.0, 41.0, 45.0)), 0)
            # Props must NOT block LOS checks
            self.assertTrue(
                geom.is_segment_visible(
                    np.array([-72.0, 1.5, 31.0], dtype=np.float32),
                    np.array([-66.0, 1.5, 31.0], dtype=np.float32),
                )
            )

            # Cache round-trip preserves prop_verts/prop_tris/pgrid
            geom2 = rf2_gmt.build_or_load_track_geometry(scn_path, [gmt_dir], cache_path, rebuild=False)
            self.assertEqual(len(geom2.prop_tris), len(geom.prop_tris))
            self.assertGreater(len(geom2._query_box_prop_tris(-75.0, -60.0, 25.0, 55.0)), 0)

            buf_with = rf2_cam_viewer.extract_local_gmt_mesh(geom2, -68.0, 1.0, 40.0, radius=1230.0, include_props=True)
            buf_without = rf2_cam_viewer.extract_local_gmt_mesh(geom2, -68.0, 1.0, 40.0, radius=1230.0, include_props=False)
            magic_w, op_with, f_with, t_with = struct.unpack_from("<4I", buf_with, 0)
            magic_wo, op_without, f_wo, t_wo = struct.unpack_from("<4I", buf_without, 0)
            self.assertEqual(magic_w, rf2_cam_viewer.RFM2_MAGIC)
            self.assertEqual(magic_wo, rf2_cam_viewer.RFM2_MAGIC)
            self.assertEqual(len(buf_with), 16 + (op_with + f_with + t_with) * 48)
            self.assertEqual(len(buf_without), 16 + (op_without + f_wo + t_wo) * 48)
            self.assertGreater(op_with, op_without)

    def test_fences_translucent_pass_los_solid_and_cluster_decimation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            track_dir, layout_dir = _build_synthetic_circuit(root)
            gmt_dir = track_dir / "Assets" / "GMT"

            # Catchfence wall across [-60, 0..8, 10..30]
            fence_v = np.array(
                [[-60.0, 0.0, 10.0], [-60.0, 0.0, 30.0], [-60.0, 8.0, 30.0], [-60.0, 8.0, 10.0]],
                dtype=np.float32,
            )
            fence_t = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
            _write_gmt3(gmt_dir / "catchfence_01.gmt", fence_v, fence_t)

            # High-poly subdivided grid (40x40 = 3200 tris) to verify vertex-cluster decimation
            gx, gz = np.meshgrid(np.linspace(0.0, 20.0, 41), np.linspace(0.0, 20.0, 41))
            hi_v = np.column_stack([gx.ravel(), np.zeros(gx.size), gz.ravel()]).astype(np.float32)
            hi_t_list = []
            for r in range(40):
                for c in range(40):
                    i0 = r * 41 + c
                    hi_t_list.append([i0, i0 + 1, i0 + 42])
                    hi_t_list.append([i0, i0 + 42, i0 + 41])
            hi_t = np.array(hi_t_list, dtype=np.int32)
            _write_gmt3(gmt_dir / "grandstand_hi.gmt", hi_v, hi_t)
            dec_v, dec_t = rf2_gmt.read_gmt_simplified_mesh(gmt_dir / "grandstand_hi.gmt", max_tris=400)
            self.assertGreater(len(dec_t), 0)
            self.assertLessEqual(len(dec_t), 400)
            self.assertEqual((dec_t[:, 0] == dec_t[:, 1]).sum(), 0)
            self.assertLess(len(dec_v), len(hi_v))

            scn_path = layout_dir / "CIRCUIT_A.SCN"
            scn_path.write_text(
                scn_path.read_text(encoding="latin-1")
                + "\nInstance=safetyfence_t1\n{\n  MeshFile=catchfence_01.gmt CollTarget=True HATTarget=False\n}\n",
                encoding="latin-1",
            )

            classes = rf2_gmt.classify_scn_meshes(scn_path, [gmt_dir])
            self.assertIn("catchfence_01.gmt", {p.name.lower() for p, _ in classes["fences"]})
            self.assertNotIn("catchfence_01.gmt", {p.name.lower() for p, _ in classes["buildings"]})

            cache_path = root / "cache" / "geom_cache.npz"
            geom = rf2_gmt.build_or_load_track_geometry(scn_path, [gmt_dir], cache_path, rebuild=True)
            self.assertLess(geom.n_solid_tris, len(geom.tris))
            # Fences remain solid LOS blockers for camera auto-generation
            self.assertFalse(
                geom.is_segment_visible(
                    np.array([-64.0, 2.0, 20.0], dtype=np.float32),
                    np.array([-56.0, 2.0, 20.0], dtype=np.float32),
                )
            )
            geom2 = rf2_gmt.build_or_load_track_geometry(scn_path, [gmt_dir], cache_path, rebuild=False)
            self.assertEqual(geom2.n_solid_tris, geom.n_solid_tris)

            buf_low = rf2_cam_viewer.extract_local_gmt_mesh(geom2, -60.0, 2.0, 20.0, quality="low")
            magic, op_cnt, fence_cnt, tree_cnt = struct.unpack_from("<4I", buf_low, 0)
            self.assertEqual(magic, rf2_cam_viewer.RFM2_MAGIC)
            self.assertEqual(fence_cnt, 2)
            self.assertEqual(len(buf_low), 16 + (op_cnt + fence_cnt + tree_cnt) * 48)

    def test_no_terrain_backdrop_and_road_ribbon_present(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            track_dir, _ = _build_synthetic_circuit(root)
            layout = rf2_tracks.select_single_layout(track_dir, cache_root=root / "cache")
            session = rf2_cam_viewer.ViewerSession(html_path=None, geom=None, layout=layout, active_group=2, cache_root=root / "cache")
            html = rf2_cam_viewer.render_studio_html(rf2_cam_viewer.empty_studio_payload())
            for removed in ("chkTerrain", "loadTerrainMapImage", "/api/terrain-map", "terrain_bounds", "#586370"):
                self.assertNotIn(removed, html)
            for present in ("chkProps", "track_wp_lr_off", "track_fast_xyz", "meshQuality", "#3b434d"):
                self.assertIn(present, html)

            srv = rf2_cam_viewer.create_viewer_server(None, None, host="127.0.0.1", port=0, session=session)
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
                conn.request("GET", "/api/terrain-map")
                resp = conn.getresponse()
                self.assertEqual(resp.status, 404)
                _ = resp.read()
                conn.close()
            finally:
                srv.shutdown()
                srv.server_close()

    def test_first_launch_rf2_root_prompt_and_cached_tracks_api(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            rf2_root = root / "rF2"
            moddev_loc = rf2_root / "ModDev" / "Locations"
            track_dir, _ = _build_synthetic_circuit(moddev_loc)
            cache_root = root / "cache"

            # 1. First launch (no saved rf2_root): must NOT scan disks; prompts user instead
            session1 = rf2_cam_viewer.ViewerSession(html_path=None, geom=None, active_group=2, cache_root=cache_root)
            srv1 = rf2_cam_viewer.create_viewer_server(None, None, host="127.0.0.1", port=0, session=session1)
            port1 = srv1.server_address[1]
            th1 = threading.Thread(target=srv1.serve_forever, daemon=True)
            th1.start()
            try:
                conn = http.client.HTTPConnection("127.0.0.1", port1, timeout=15)
                conn.request("GET", "/")
                html = conn.getresponse().read().decode("utf-8")
                for marker in ("tpSetupBanner", "btnSetupBrowseRf2", "btnSetupSaveRf2", "btnAutoDetectRf2", "tpCachedWrap", "btnChangeRf2Root"):
                    self.assertIn(marker, html)

                conn.request("POST", "/api/scan-tracks", body=b"{}", headers={"Content-Type": "application/json"})
                first = json.loads(conn.getresponse().read())
                self.assertTrue(first["needs_rf2_root"])
                self.assertEqual(first["rf2_roots"], [])
                self.assertEqual(first["discovered"], [])
                self.assertEqual(first["cached"], [])

                # 2. User provides rF2 root -> persisted and scanned
                conn.request("POST", "/api/scan-tracks", body=json.dumps({"rf2_root": str(rf2_root)}).encode("utf-8"), headers={"Content-Type": "application/json"})
                configured = json.loads(conn.getresponse().read())
                self.assertFalse(configured["needs_rf2_root"])
                self.assertEqual(len(configured["discovered"]), 1)
                self.assertTrue((cache_root / "studio_prefs.json").exists())

                # 3. Load track -> writes track_meta.json + geom_cache.npz
                conn.request("POST", "/api/load-track", body=json.dumps({"track_path": str(track_dir), "layout": "CIRCUIT_A", "group": 2}).encode("utf-8"), headers={"Content-Type": "application/json"})
                loaded = json.loads(conn.getresponse().read())
                self.assertTrue(loaded["loaded"])
                conn.close()
            finally:
                srv1.shutdown()
                srv1.server_close()

            # 4. Subsequent launch: saved rf2_root & cached track appear immediately without passing rf2_root
            session2 = rf2_cam_viewer.ViewerSession(html_path=None, geom=None, active_group=2, cache_root=cache_root)
            info2 = session2.list_tracks_info()
            self.assertFalse(info2["needs_rf2_root"])
            self.assertEqual(pathlib.Path(info2["rf2_root"]).resolve(), rf2_root.resolve())
            self.assertEqual(len(info2["discovered"]), 1)
            self.assertEqual(len(info2["cached"]), 1)
            self.assertTrue(info2["cached"][0]["has_geom_cache"])
            self.assertEqual(info2["cached"][0]["layout_name"], "CIRCUIT_A")

    def test_parse_aiw_fast_line_wp_pathinfo2_and_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            aiw_p2 = root / "fast_p2.aiw"
            lines_p2 = []
            for i in range(16):
                z = i * 10.0
                lines_p2.append(
                    f"wp_pos=(0.0,0.0,{z:.1f})\n"
                    f"wp_perp=(1.0,0.0,0.0)\n"
                    f"wp_normal=(0.0,1.0,0.0)\n"
                    f"wp_pathinfo2=(0,2.5,0.5,30.0)\n"
                    f"wp_pathinfo2=(1,-2.0,0.5,25.0)\n"
                    f"wp_width=(6.0,6.0,8.0,8.0)\n"
                    f"wp_branchID=(0)\n"
                )
            aiw_p2.write_text("".join(lines_p2), encoding="latin-1")
            tr2 = rf2_cam_gen.parse_aiw_main_branch(aiw_p2)
            self.assertIsNotNone(tr2.fast_pts)
            self.assertTrue(np.allclose(tr2.fast_pts[:, 0], 2.5, atol=1e-5))

            aiw_legacy = root / "fast_legacy.aiw"
            lines_leg = []
            for i in range(16):
                z = i * 10.0
                lines_leg.append(
                    f"wp_pos=(0.0,0.0,{z:.1f})\n"
                    f"wp_perp=(1.0,0.0,0.0)\n"
                    f"wp_normal=(0.0,1.0,0.0)\n"
                    f"wp_path=(-3.0,0.0)\n"
                    f"wp_width=(6.0,6.0,8.0,8.0)\n"
                    f"wp_branchID=(0)\n"
                )
            aiw_legacy.write_text("".join(lines_leg), encoding="latin-1")
            tr_leg = rf2_cam_gen.parse_aiw_main_branch(aiw_legacy)
            self.assertTrue(np.allclose(tr_leg.fast_pts[:, 0], -3.0, atol=1e-5))

            aiw_none = root / "no_fast.aiw"
            lines_none = []
            for i in range(16):
                z = i * 10.0
                lines_none.append(
                    f"wp_pos=(0.0,0.0,{z:.1f})\n"
                    f"wp_perp=(1.0,0.0,0.0)\n"
                    f"wp_width=(6.0,6.0,8.0,8.0)\n"
                    f"wp_branchID=(0)\n"
                )
            aiw_none.write_text("".join(lines_none), encoding="latin-1")
            tr_none = rf2_cam_gen.parse_aiw_main_branch(aiw_none)
            self.assertTrue(np.allclose(tr_none.fast_pts, tr_none.pts, atol=1e-6))

    def test_gmt3_ground_surface_materials_and_people_crowd_routing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            track_dir, layout_dir = _build_synthetic_circuit(root)
            gmt_dir = track_dir / "Assets" / "GMT"

            # Build a 2-submesh GMT3 with material table: mat 0 = ROADE_WET, mat 1 = RMBL_WET
            verts = np.array(
                [
                    [0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [5.0, 0.0, 5.0],
                    [5.0, 0.0, 5.0], [10.0, 0.0, 5.0], [10.0, 0.0, 10.0],
                ],
                dtype=np.float32,
            )
            tris = np.array([[0, 1, 2], [0, 1, 2]], dtype=np.int32)
            nv = len(verts)
            ni = len(tris) * 3
            nsub = 2
            submesh_table_off = 888
            vert_start = submesh_table_off + nsub * 156
            idx_start = vert_start + nv * 12
            end_off = idx_start + ni * 2
            buf = bytearray(end_off)
            struct.pack_into("<2I", buf, 0, end_off - 4, 0)
            bmin, bmax = verts.min(axis=0), verts.max(axis=0)
            struct.pack_into("<6f", buf, 200, *bmin.tolist(), *bmax.tolist())
            struct.pack_into("<4I", buf, 316, nv, vert_start - 4, ni, idx_start - 4)
            struct.pack_into("<I", buf, 332, nsub)
            struct.pack_into("<10I", buf, submesh_table_off, 0, 3, 0, 3, 0, 0, 0, 0, 0, 0)
            struct.pack_into("<10I", buf, submesh_table_off + 156, 0, 3, 0, 3, 0, 0, 3, 0, 3, 1)
            buf[vert_start:idx_start] = verts.astype("<f4").tobytes()
            buf[idx_start:end_off] = np.array([0, 1, 2, 0, 1, 2], dtype="<u2").tobytes()

            tail = bytearray()
            tail.extend(struct.pack("<I", 2))
            for mat_name in (b"ROADE_WET", b"RMBL_WET"):
                rec = bytearray(260)
                rec[: len(mat_name)] = mat_name
                struct.pack_into("<I", rec, 256, 0)
                tail.extend(rec)
            road_gmt = gmt_dir / "racesurface_mat_test.gmt"
            road_gmt.write_bytes(bytes(buf) + bytes(tail))

            _v, _t, sids = rf2_gmt.read_gmt_mesh_with_surfaces(road_gmt)
            self.assertEqual(sids.tolist(), [rf2_gmt.SURF_ASPHALT, rf2_gmt.SURF_KERB])

            # People / crew / marshal / photographer / animated worker meshes must route to crowds
            pv = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.25, 1.8, 0.0]], dtype=np.float32)
            pt = np.array([[0, 1, 2]], dtype=np.int32)
            for fn in ("teammember_48.gmt", "pitworker_01.gmt", "pitofficial_000.gmt", "camman_01.gmt", "cornerworker_001.gmt", "fotografo_01.gmt"):
                _write_gmt3(gmt_dir / fn, pv, pt)

            scn_path = layout_dir / "CIRCUIT_A.SCN"
            scn_path.write_text(
                scn_path.read_text(encoding="latin-1")
                + "\nInstance=racesurface_mat_test\n{\n  MeshFile=racesurface_mat_test.gmt CollTarget=True HATTarget=True\n}\n"
                + "Instance=teammember_48\n{\n  MeshFile=teammember_48.gmt CollTarget=False HATTarget=False\n  Pos=(2.0, 0.0, 2.0)\n}\n"
                + "Instance=pitworker_01\n{\n  MeshFile=pitworker_01.gmt CollTarget=False HATTarget=False\n  Pos=(4.0, 0.0, 2.0)\n}\n"
                + "Instance=PitOfficial_000\n{\n  MeshFile=pitofficial_000.gmt CollTarget=False HATTarget=False\n  Pos=(6.0, 0.0, 2.0)\n}\n"
                + "Instance=camman_01\n{\n  MeshFile=camman_01.gmt CollTarget=False HATTarget=False\n  Pos=(8.0, 0.0, 2.0)\n}\n"
                + "Instance=CornerWorker_001\n{\n  MeshFile=cornerworker_001.gmt CollTarget=False HATTarget=False\n  AnimFile=CW_FLAGWAVE.ANM\n  Pos=(10.0, 0.0, 2.0)\n}\n"
                + "Instance=fotografo_01\n{\n  MeshFile=fotografo_01.gmt CollTarget=False HATTarget=False\n  Pos=(12.0, 0.0, 2.0)\n}\n",
                encoding="latin-1",
            )

            classes = rf2_gmt.classify_scn_meshes(scn_path, [gmt_dir])
            crowd_names = {p.name.lower() for p, _ in classes["crowds"]}
            prop_names = {p.name.lower() for p, _ in classes["props"]}
            bldg_names = {p.name.lower() for p, _ in classes["buildings"]}
            for fn in ("teammember_48.gmt", "pitworker_01.gmt", "pitofficial_000.gmt", "camman_01.gmt", "cornerworker_001.gmt", "fotografo_01.gmt"):
                self.assertIn(fn, crowd_names)
                self.assertNotIn(fn, prop_names)
                self.assertNotIn(fn, bldg_names)

            cache_path = root / "cache" / "geom_cache.npz"
            geom = rf2_gmt.build_or_load_track_geometry(scn_path, [gmt_dir], cache_path, rebuild=True)
            self.assertEqual(len(geom.ground_surf), geom.n_ground_tris)
            self.assertIn(rf2_gmt.SURF_ASPHALT, set(geom.ground_surf.tolist()))
            self.assertIn(rf2_gmt.SURF_KERB, set(geom.ground_surf.tolist()))

            geom2 = rf2_gmt.build_or_load_track_geometry(scn_path, [gmt_dir], cache_path, rebuild=False)
            self.assertTrue(np.array_equal(geom2.ground_surf, geom.ground_surf))

            buf_with_c = rf2_cam_viewer.extract_local_gmt_mesh(geom2, 6.0, 0.0, 2.0, radius=100.0, include_crowds=True)
            buf_no_c = rf2_cam_viewer.extract_local_gmt_mesh(geom2, 6.0, 0.0, 2.0, radius=100.0, include_crowds=False)
            _, op_wc, _, _ = struct.unpack_from("<4I", buf_with_c, 0)
            _, op_nc, _, _ = struct.unpack_from("<4I", buf_no_c, 0)
            self.assertGreater(op_wc, op_nc)

            html = rf2_cam_viewer.render_studio_html(rf2_cam_viewer.empty_studio_payload())
            self.assertIn("chkPeople", html)
            self.assertIn("chkAiw3d", html)

    def test_dynamic_window_title_and_mas_userdata_cameras_save(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            rf2_root = root / "rF2"
            mas_dir = rf2_root / "Installed" / "Locations" / "TestMasCircuit" / "1.0"
            mas_dir.mkdir(parents=True, exist_ok=True)
            player_dir = rf2_root / "UserData" / "player"
            player_dir.mkdir(parents=True, exist_ok=True)
            player_json = player_dir / "player.json"
            player_json.write_text(
                '{\n'
                '  "Miscellaneous": {\n'
                '    "Broadcast Custom Cameras":false,\n'
                '    "Broadcast Custom Cameras#":"Whether to load custom cameras from Userdata\\\\Cameras"\n'
                '  }\n'
                '}\n',
                encoding="utf-8",
            )

            # Empty HTML title vs loaded HTML title + JS dynamic document.title hooks
            empty_html = rf2_cam_viewer.render_studio_html(rf2_cam_viewer.empty_studio_payload())
            self.assertIn("<title>rF2 Camera Studio</title>", empty_html)
            self.assertNotIn("No Track Loaded — rF2 Camera Studio", empty_html)
            self.assertIn('document.title = (DATA && DATA.loaded && DATA.display_name) ? `${DATA.display_name} — rF2 Camera Studio` : "rF2 Camera Studio";', empty_html)
            self.assertIn('document.title = "Server Stopped — rF2 Camera Studio";', empty_html)

            # Build synthetic simple MAS track inside Installed/Locations/TestMasCircuit/1.0
            stage = root / "stage"
            stage_track_dir, layout_dir = _build_synthetic_circuit(stage)
            gmt_dir = stage_track_dir / "Assets" / "GMT"
            mas_files: dict[str, bytes] = {}
            for p in layout_dir.iterdir():
                if p.is_file():
                    mas_files[p.name] = p.read_bytes()
            for p in gmt_dir.iterdir():
                if p.is_file():
                    mas_files[p.name] = p.read_bytes()
            rf2_tracks.create_simple_mas(mas_dir / "track.mas", mas_files)

            cache_root = root / "cache"
            session = rf2_cam_viewer.ViewerSession(cache_root=cache_root)
            payload = session.load_track(mas_dir.parent, group=1)
            self.assertTrue(payload["loaded"])
            expected_ud_cam = (rf2_root / "UserData" / "Cameras" / "CIRCUIT_A.cam").resolve()
            self.assertEqual(pathlib.Path(payload["out_cam_path"]).resolve(), expected_ud_cam)

            loaded_html = rf2_cam_viewer.render_studio_html(payload)
            self.assertIn(f"<title>{payload['display_name']} — rF2 Camera Studio</title>", loaded_html)

            # Apply saves directly to UserData\Cameras\CIRCUIT_A.cam and reports custom_cameras.enabled=False
            apply_res1 = session.apply({"group": 1, "active_group": 1})
            self.assertTrue(apply_res1["ok"])
            self.assertEqual(apply_res1["mode"], "userdata_cameras")
            self.assertEqual(pathlib.Path(apply_res1["saved_path"]).resolve(), expected_ud_cam)
            self.assertTrue(expected_ud_cam.is_file())
            self.assertIsNotNone(apply_res1["custom_cameras"])
            self.assertFalse(apply_res1["custom_cameras"]["enabled"])

            # Second apply creates a backup under cache/<slug>/export/_backups
            apply_res2 = session.apply({"group": 1, "active_group": 1})
            self.assertIsNotNone(apply_res2["backup_path"])
            self.assertIn("_backups", apply_res2["backup_path"])

            # Enable via HTTP endpoint and verify player.json preserves comments & formatting
            server = rf2_cam_viewer.create_viewer_server(host="127.0.0.1", port=0, session=session)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                conn.request("POST", "/api/enable-custom-cameras", body="{}", headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                en_res = json.loads(resp.read().decode("utf-8"))
                conn.close()
                self.assertEqual(resp.status, 200)
                self.assertTrue(en_res["ok"])
                self.assertTrue(en_res["enabled"])
                pj_text = player_json.read_text(encoding="utf-8")
                self.assertIn('"Broadcast Custom Cameras":true,', pj_text)
                self.assertIn('"Broadcast Custom Cameras#":"Whether to load custom cameras from Userdata\\\\Cameras"', pj_text)
            finally:
                server.shutdown()
                server.server_close()

            # Loose track outside ModDev still saves in-place
            loose_root = root / "StandaloneLoose"
            _loose_track_dir, loose_layout_dir = _build_synthetic_circuit(loose_root)
            loose_session = rf2_cam_viewer.ViewerSession(cache_root=cache_root)
            loose_session.load_track(loose_layout_dir, group=1)
            loose_res = loose_session.apply({"group": 1, "active_group": 1})
            self.assertEqual(loose_res["mode"], "loose")
            self.assertEqual(pathlib.Path(loose_res["saved_path"]).resolve(), (loose_layout_dir / "CIRCUIT_A.cam").resolve())

    def test_frozen_cache_root_and_folder_picker_guard(self) -> None:
        import sys
        from unittest import mock

        self.assertEqual(rf2_cam_viewer.default_cache_root(), pathlib.Path("cache"))

        with tempfile.TemporaryDirectory() as tmp:
            fake_exe = pathlib.Path(tmp) / "rF2camtool" / "rF2camtool.exe"
            fake_exe.parent.mkdir(parents=True, exist_ok=True)
            with mock.patch.object(sys, "frozen", True, create=True), mock.patch.object(
                sys, "executable", str(fake_exe)
            ):
                self.assertEqual(
                    rf2_cam_viewer.default_cache_root(),
                    fake_exe.resolve().parent / "cache",
                )
                calls: list[list[str]] = []

                def fake_run(cmd, **kwargs):
                    calls.append(list(cmd))
                    return mock.Mock(returncode=0, stdout="C:\\rF2\n")

                with mock.patch.object(rf2_cam_viewer.subprocess, "run", side_effect=fake_run):
                    chosen = rf2_cam_viewer.browse_folder_native(str(fake_exe.parent))
                self.assertEqual(chosen, "C:\\rF2")
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0][0], "powershell")


if __name__ == "__main__":
    unittest.main()
