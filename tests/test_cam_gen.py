"""Unit and integration tests for rf2camtool (gmt, cam_gen, cam_viewer)."""

from __future__ import annotations

import http.client
import math
import pathlib
import re
import struct
import threading
import unittest

import numpy as np

from rf2camtool import cam_gen as rf2_cam_gen
from rf2camtool import cam_viewer as rf2_cam_viewer
from rf2camtool import gmt as rf2_gmt

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
TARGA_DIR = pathlib.Path(r"e:\SteamLibrary\steamapps\common\rFactor 2\ModDev\Locations\TargaFlorio73\Targa_Florio_73")
TARGA_GMT_DIR = pathlib.Path(r"e:\SteamLibrary\steamapps\common\rFactor 2\ModDev\Locations\TargaFlorio73\Assets\GMT")


class TestRF2CamGen(unittest.TestCase):
    def test_rf2_orientation_matches_real_targa_cam(self) -> None:
        cam_file = TARGA_DIR / "TARGA_FLORIO_73.cam"
        if not cam_file.exists():
            self.skipTest("Targa .cam not present")
        _, blocks = rf2_cam_gen.parse_existing_cam_blocks(cam_file)
        checked = 0
        for ctype, cname, body in blocks[:8]:
            if ctype != "TrackingCam":
                continue
            pos_w = -np.array([float(x) for x in re.search(r"Position=\(([^)]+)\)", body).group(1).split(",")])
            act_w = -np.array([float(x) for x in re.search(r"ActivationLocation=\(([^)]+)\)", body).group(1).split(",")])
            ori = [float(x) for x in re.search(r"Orientation=\(([^)]+)\)", body).group(1).split(",")]
            pitch, yaw, roll = rf2_cam_gen.compute_rf2_orientation(pos_w, act_w)
            self.assertAlmostEqual(roll, 0.0, places=6)
            # Existing cams may be aimed slightly ahead/offset of ActivationLocation, so within ~0.15 rad
            self.assertLess(abs(pitch - ori[0]), 0.15, f"{cname} pitch mismatch")
            dyaw = min(abs(yaw - ori[1]), 2 * math.pi - abs(yaw - ori[1]))
            self.assertLess(dyaw, 0.25, f"{cname} yaw mismatch")
            checked += 1
        self.assertGreaterEqual(checked, 5)

    def test_gmt3_mesh_reader_on_real_targa_assets(self) -> None:
        if not TARGA_GMT_DIR.exists():
            self.skipTest("Targa GMT dir not present")
        for fn in ("bldg_campo_rosalia-004.gmt", "crowd_high_001.gmt", "terrain_near_001.gmt"):
            p = TARGA_GMT_DIR / fn
            bmin, bmax = rf2_gmt.read_gmt_bbox(p)
            verts, tris = rf2_gmt.read_gmt_mesh(p)
            self.assertGreater(len(verts), 0, fn)
            self.assertGreater(len(tris), 0, fn)
            self.assertEqual(tris.shape[1], 3)
            self.assertLess(int(tris.max()), len(verts))
            self.assertTrue(np.all((verts >= bmin - 0.1) & (verts <= bmax + 0.1)), fn)

    def test_synthetic_tight_hairpin_activation_safety(self) -> None:
        # Build a 180-degree hairpin whose incoming and outgoing straights are only 12 m apart!
        pts_list = []
        # Incoming straight: x=0, z from 0 to -100 (21 pts, 5m step)
        for k in range(21):
            pts_list.append([0.0, 0.0, -5.0 * k])
        # Semicircle radius 6 m (12 m leg spacing): center (6, 0, -100)
        for deg in range(15, 180, 15):
            rad = math.radians(deg)
            pts_list.append([6.0 - 6.0 * math.cos(rad), 0.0, -100.0 - 6.0 * math.sin(rad)])
        # Outgoing straight: x=12, z from -100 to 0
        for k in range(21):
            pts_list.append([12.0, 0.0, -100.0 + 5.0 * k])
        # Return loop smoothly via wide arc back to (0, 0, 0)
        for deg in range(15, 180, 15):
            rad = math.radians(deg)
            pts_list.append([6.0 + 6.0 * math.cos(rad), 0.0, 50.0 * math.sin(rad)])

        pts = np.asarray(pts_list, dtype=np.float64)
        n = len(pts)
        seg = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg[:-1])])
        tang = np.roll(pts, -1, axis=0) - np.roll(pts, 1, axis=0)
        tang = tang / np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-6)
        lat = np.column_stack([tang[:, 2], np.zeros(n), -tang[:, 0]])
        lat = lat / np.maximum(np.linalg.norm(lat, axis=1, keepdims=True), 1e-6)
        width = np.tile([3.0, 3.0, 3.2, 3.2], (n, 1))
        track = rf2_cam_gen.AIWTrack(
            pts=pts,
            perp=lat,
            normal=np.tile([0.0, 1.0, 0.0], (n, 1)),
            width=width,
            dwidth=width,
            tang=tang,
            lat_left=lat,
            s=s,
            total_len=float(seg.sum()),
            kappa=np.zeros(n),
            is_hairpin=np.ones(n, dtype=bool),
        )
        # Verify clearance check flags an activation point right across the 12 m hairpin legs
        mid_in = 10  # x=0, z=-50 (12 m from outgoing straight x=12, z=-50!)
        clr = rf2_cam_gen.compute_nonlocal_clearance(pts[mid_in], mid_in, track, local_arc_guard=35.0)
        # Distance to opposite leg center is 12 m minus 3.2 m half-width = 8.8 m
        self.assertLess(clr, 9.5)
        self.assertGreater(clr, 8.0)

    def test_generated_targa_cam_full_audit(self) -> None:
        cam_file = TARGA_DIR / "TARGA_FLORIO_73.cam"
        aiw_file = TARGA_DIR / "TARGA_FLORIO_73.AIW"
        cache_file = REPO_ROOT / "cache" / "targa_geom_cache.npz"
        if not (cam_file.exists() and aiw_file.exists() and cache_file.exists()):
            self.skipTest("Targa files or geometry cache not present")

        raw = cam_file.read_text(encoding="latin-1")
        self.assertEqual(raw.count("{"), raw.count("}"))

        track = rf2_cam_gen.parse_aiw_main_branch(aiw_file)
        geom = rf2_gmt.SpatialTrackGeometry.load_cache(cache_file)

        g1 = rf2_cam_gen.audit_cam_group(cam_file, track, 1, geom=None)
        self.assertEqual(g1["total_cams"], 220)
        self.assertEqual(g1["groups_15_count"], 0)

        g2 = rf2_cam_gen.audit_cam_group(cam_file, track, 2, geom=geom)
        self.assertGreaterEqual(g2["total_cams"], 250)
        self.assertLessEqual(g2["total_cams"], 300)
        self.assertGreaterEqual(g2["types"].get("StaticCam", 0), 20)
        self.assertEqual(g2["autozoom_enabled_count"], 0)
        for fval in ("0", "4", "8", "12"):
            self.assertIn(fval, g2["flags1"])
        self.assertEqual(g2["disconnected_sphere_hits"], 0)
        self.assertEqual(g2["overlapping_wps_center"], 0)
        self.assertEqual(g2["occluded_at_activation"], 0)
        self.assertAlmostEqual(g2["dy_ground_median"], 1.80, delta=0.25)
        for line_name in ("left", "center", "right"):
            st = g2["lines"][line_name]
            self.assertEqual(st["missed"], 0, line_name)
            self.assertEqual(st["overlapping_wps"], 0, line_name)
            self.assertEqual(st["monotonic_violations"], 0, line_name)

    def test_html_viewer_north_up_and_compass(self) -> None:
        html_file = REPO_ROOT / "cache" / "targa_group2_review.html"
        if not html_file.exists():
            self.skipTest("HTML report not present")
        html = html_file.read_text(encoding="utf-8")
        # North-up projection negates Z on screen Y
        self.assertIn("-(z - view.cz) * view.scale", html)
        self.assertIn("-(sy - canvas.height * 0.5)", html)
        self.assertIn("drawCompass", html)
        self.assertIn('id="glPeek"', html)

    def test_local_gmt_mesh_extraction_and_http_endpoint(self) -> None:
        cache_file = REPO_ROOT / "cache" / "targa_geom_cache.npz"
        html_file = REPO_ROOT / "cache" / "targa_group2_review.html"
        if not (cache_file.exists() and html_file.exists()):
            self.skipTest("Geometry cache or HTML report not present")
        geom = rf2_gmt.SpatialTrackGeometry.load_cache(cache_file)
        # Floriopoli area (-6638, 34, 4890)
        buf = rf2_cam_viewer.extract_local_gmt_mesh(geom, -6638.0, 34.0, 4890.0, radius=200.0)
        tri_cnt = struct.unpack("<I", buf[:4])[0]
        self.assertGreater(tri_cnt, 1000)
        self.assertEqual(len(buf), 4 + tri_cnt * 3 * 6 * 4)

        # In-process HTTP endpoint smoke test on ephemeral port
        srv = rf2_cam_viewer.create_viewer_server(html_file, geom, host="127.0.0.1", port=0)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", "/")
            r_html = conn.getresponse()
            self.assertEqual(r_html.status, 200)
            self.assertIn(b"glPeek", r_html.read())
            conn.request("GET", "/api/mesh?x=-4271&y=280&z=180&r=200")
            r_mesh = conn.getresponse()
            self.assertEqual(r_mesh.status, 200)
            data = r_mesh.read()
            m_tris = struct.unpack("<I", data[:4])[0]
            self.assertGreater(m_tris, 500)
            self.assertEqual(len(data), 4 + m_tris * 3 * 6 * 4)
            conn.close()
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
