"""Track-agnostic unit and integration tests for rf2camtool (tracks, gmt, cam_gen, cam_viewer)."""

from __future__ import annotations

import http.client
import json
import math
import pathlib
import struct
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

            # Verify binary mesh <2I header (opaque_cnt, tree_cnt) with & without billboard trees
            buf_with_trees = rf2_cam_viewer.extract_local_gmt_mesh(geom, -66.0, 2.0, 120.0, radius=100.0, include_trees=True)
            buf_no_trees = rf2_cam_viewer.extract_local_gmt_mesh(geom, -66.0, 2.0, 120.0, radius=100.0, include_trees=False)
            op_w, tr_w = struct.unpack("<2I", buf_with_trees[:8])
            op_n, tr_n = struct.unpack("<2I", buf_no_trees[:8])
            self.assertGreater(tr_w, 0)
            self.assertEqual(tr_n, 0)
            self.assertEqual(op_w, op_n)
            self.assertEqual(len(buf_with_trees), 8 + (op_w + tr_w) * 3 * 6 * 4)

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
                m_op, m_tr = struct.unpack("<2I", m_bytes[:8])
                self.assertGreater(m_tr, 0)
                self.assertEqual(len(m_bytes), 8 + (m_op + m_tr) * 3 * 6 * 4)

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
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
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
                self.assertEqual(struct.unpack("<2I", empty_mesh[:8]), (0, 0))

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
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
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
                ap_req = json.dumps({"group": 2, "cameras": edited, "overrides": {}}).encode("utf-8")
                conn.request("POST", "/api/apply", body=ap_req, headers={"Content-Type": "application/json"})
                ap_res = json.loads(conn.getresponse().read())
                self.assertTrue(ap_res["ok"])
                cam_txt = pathlib.Path(ap_res["saved_path"]).read_text(encoding="latin-1")
                self.assertIn("MinimumFOV=(3.250000)", cam_txt)
                self.assertIn("MaximumZoomFactor=(0.080000)", cam_txt)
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
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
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


if __name__ == "__main__":
    unittest.main()
