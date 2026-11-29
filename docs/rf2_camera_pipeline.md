# rFactor 2 Multi-Track Camera Studio (`rf2camtool`)

Automated, geometry-aware trackside & flightpath camera generator, hairpin-safe activation solver, lowest-LOD foliage engine, and interactive WebGL 3D studio for rFactor 2 tracks (supporting both loose unpacked DevMode tracks and `.MAS`-packed Installed tracks).

---

## 1. Why This Toolchain Exists

Authoring trackside and moving camera sets (`Groups=1..4`) in rF2 DevMode or legacy editors has four structural bottlenecks:
1. **DevMode free-camera & TweakBar GUI:** Slow for full-circuit placement and offers no automated line-of-sight or non-local activation sphere overlap checker.
2. **Legacy GMT / rF1 CAM tools:** Unreliable rendering and strip modern rF2 fields (`mPostProcessPresetIndex`, `ShadowParams`, `ListenerVol`, `MinimumFOV`, nested `MovementPath` blocks).
3. **Hairpin & switchback ping-pong:** Unchecked `ActivationRadius` spheres intersect opposite legs of tight corners or hairpins, causing abrupt mid-corner cuts.
4. **Foliage & dense treelines:** Dense roadside trees can swallow static viewpoints or block sightlines if foliage volumes are ignored.

`rf2camtool` solves these cleanly via **on-disk / `.MAS`-extracted `.SCN` + `.AIW` + `.GMT` analysis**, **cyclic dynamic programming**, **3-line hairpin audits**, **Centripetal Catmull-Rom `MovementPath` flightpaths**, and an **interactive 2D + Fullscreen `WASD+Q/E` 3D studio**.

---

## 2. Architecture & Data Flow

```mermaid
flowchart TD
    TRK["Loose Track Dir OR Installed .MAS Dir"] --> DISC["src/rf2camtool/tracks.py\n(Layout Discovery, SearchPath, ModMgr.exe Extract)"]
    DISC --> GMT["src/rf2camtool/gmt.py\n(GMT3 + Lowest-LOD Trees + 25 m CSR Grid)"]
    DISC --> GEN["src/rf2camtool/cam_gen.py\n(AIW + Foliage Hints + DP + Hairpin Solver + Flightpaths)"]
    GMT --> CACHE["cache/<slug>/geom_cache.npz & cands_cache.json\n(gitignored)"]
    CACHE --> GEN
    GEN --> CAM["Loose: Backup + Write .CAM\nMAS: Export cache/<slug>/export/*.cam"]
    CACHE --> SRV["src/rf2camtool/cam_viewer.py\n(2D Flightpath Canvas + Fullscreen WASD WebGL 3D Studio)"]
    GEN --> SRV
    SRV -->|/api/apply & /api/regenerate| CAM
```

---

## 3. Modules & Tracked/Untracked Boundaries

| File | Tracked | Responsibility |
| :--- | :---: | :--- |
| [`src/rf2camtool/tracks.py`](../src/rf2camtool/tracks.py) | Yes | Discovers multi-layout loose or `.MAS` tracks, resolves `.SCN` `SearchPath=`, locates `ModMgr.exe` to extract `.SCN`/`.AIW`/`.CAM`/`.GDB`/`.GMT` cleanly (plus pure-Python reader for simple unencrypted MAS), and enforces safe export paths for `.MAS` tracks. |
| [`src/rf2camtool/gmt.py`](../src/rf2camtool/gmt.py) | Yes | Decodes unencrypted GMT3 meshes, classifies `.SCN` instances using generic rF2 flags (`HATTarget`, `CollTarget`, `Render=False`) + non-track-specific patterns, extracts lowest-LOD 3D/billboard trees, builds 2D CSR spatial grids, and exposes `sample_ground_y`, `is_segment_visible`, `check_point_in_foliage`, and `count_foliage_hits`. |
| [`src/rf2camtool/cam_gen.py`](../src/rf2camtool/cam_gen.py) | Yes | Parses main-branch `.AIW` with track-length-adaptive spacing, evaluates crowd & bank candidates with foliage hints, solves cyclic DP coverage for target camera count/spacing, auto-generates dolly/crane `MovementPath` flightpaths via centripetal Catmull-Rom splines, supports multi-group `Groups` bitmasks & brace-balanced `.CAM` parsing, writes `.CAM` with `_backups/`, and runs the 3-line `--audit-cam` verifier. |
| [`src/rf2camtool/cam_viewer.py`](../src/rf2camtool/cam_viewer.py) | Yes | Renders interactive North-up 2D Canvas (with `Draw Flightpath` click/drag/insert/delete) + WebGL 3D GMT & crossed-quad tree preview + Fullscreen `WASD`/`Q`/`E`/`LShift`/`LCtrl` free-cam + Active Group banner + linked count/spacing `Regenerate` + `Apply & Save .CAM`. |
| [`tests/test_cam_gen.py`](../tests/test_cam_gen.py) | Yes | Synthetic track, GMT3/billboard tree, MAS archive, flightpath spline, hairpin audit, and HTTP studio API test suite. |
| `cache/<slug>/` | **No** | Extracted `.MAS` files, `geom_cache.npz`, `cands_cache.json`, generated studio HTML, and `.MAS` `.CAM` exports. |

---

## 4. Verified Engine Findings & Invariants

### 4.1 `.CAM` Negated Coordinates, Orientation & Multi-Group Bitmask
- **`Position`, `ActivationLocation`, and `ControlPoint` store negated world coordinates `(-X, -Y, -Z)`** relative to `.AIW`/`.GMT` (more negative `Y` = higher elevation).
- **`Orientation=(pitch, yaw, roll)`** in radians, where `d = aim_world - cam_world`:
  - `pitch = atan2(d.y, hypot(d.x, d.z))`
  - `yaw = atan2(-d.x, d.z) mod 2π`
- **`Groups=<bitmask>`:** Bits `1, 2, 4, 8` correspond to Groups `1..4` and can be OR'd (`Groups=3` shares a camera in both Group 1 and Group 2).
- **Fixed FOV vs Auto-Zoom:** Keeping `Flags1` bit `0` (`1`) OFF holds fixed FOV while permitting `4` (Shake), `8` (Handheld), and `12` (`4+8`).
- **`MovementPath`:** `TrackingCam` blocks with `MovementRate=(...)` contain a nested `MovementPath { ControlPoint=(...) }` block — parsers must track `{`/`}` brace depth rather than matching `[^}]*`.

### 4.2 Coordinate Handedness Across Renderers
- **rF2 World `(X, Y-up, Z)` (Direct3D LH):** `+X = East`, `+Y = Up`, `+Z = North`.
- **2D Canvas (`+Y` down):** Screen Y negates `Z` (`-(z - view.cz)`) for true North-up compass alignment.
- **WebGL 3D Studio (OpenGL RH):** Vertex shader maps `(x, y, z) -> (x, y, -z)` and `lookAt` transforms `eye`/`tgt` identically. Camera-relative horizontal `WASD` uses forward `(fx, 0, fz)` and right `(fz, 0, -fx)` to preserve exact left/right in-game parity.

### 4.3 Unencrypted GMT3 & Collapsed Billboard Tree Decoding
- GMT3 headers store `u0, u1 = 2×u32 @ 0..8` (`end_off = 4 + u0`), AABB `bmin, bmax @ 200..224`, `nv, voff, ni, ioff @ 316..332` (`stride = (ioff - voff) // nv`), and `nsub @ 332`.
- **32-bit index flag (`u1 & 0x100`):** Meshes with `u1 & 0x100` use 32-bit `<u4` indices even when `nv <= 65,535`; multi-submesh meshes can keep 16-bit `<u2` indices even above `65,535` total vertices.
- **Multi-submesh `base_vertex` table:** Both legacy (`0x374`) and DX11 (`0x3c8`) GMT3 headers store a `156`-byte-per-submesh record table starting at byte offset `888` (`0x378`), with `(s_nv=w[1], s_ni=w[3], base_v=w[6], base_i=w[8])`. When a submesh's indices are local (`< s_nv`), `base_v` is added to `idx[base_i : base_i + s_ni]`.
- **Direct vs end-relative validation:** Evaluates direct (`4 + voff`, `4 + ioff`, handling trailing animation/footer bytes) and end-relative (`4 + u0 - ni*idx_size`, handling DX11 shifted offsets) candidates against finite bounds and the header AABB (`bbox_err < 0.05` short-circuit).
- **Cache versioning:** `geom_cache.npz` embeds `cache_version = 2` (`GEOM_CACHE_VERSION`); older caches auto-rebuild on load.
- **Lowest-LOD Trees:** `.SCN` tree instances with multiple `MeshFile=` LODs choose the lowest-detail mesh (largest `LODOut` / `2D`/`billboard` naming). Single high-poly 3D tree meshes are strided to `<= 4,000` triangles for preview & grid efficiency.
- **Billboard Tree Quads:** Camera-facing billboard tree GMTs pack 4 collapsed quad vertices at each tree's ground origin and encode `(±half_width, height)` in the final 2 vertex floats (`stride >= 24`). `rf2camtool` decodes these real dimensions to drive both foliage spawn exclusion / soft LOS penalties and crossed-quad 3D preview proxies.

### 4.4 `.AIW` Guards & Hairpin Invariants
- Strip trailing `//` comments before parsing and flush waypoint records when `wp_pos=` begins.
- Clamp open-cliff `30.0 m` `wp_width`/`wp_dwidth` sentinels via `min(far_or_coll, road + 2.5 m)`.
- Every placed camera enforces `R_min <= ActRadius <= min(14.0, D_other - 4.0, 0.5 * d_peer - 3.0)` and passes `left`/`center`/`right` traversal with zero disconnected sphere hits and zero monotonic violations.

---

## 5. Studio Controls & Usage

### Interactive 2D + 3D Studio Controls
- **Instant Zero-Arg Browser Studio & Track Picker:** Running `uv run rf2-cam-viewer` (or `launch_studio.bat`) boots immediately unloaded and opens `#trackModal` in the browser with a native OS folder picker (`/api/browse-folder`), auto-detected DevMode & Installed `.MAS` tracks (`/api/tracks`), multi-layout selection (`/api/scan-layouts`), and live studio hydration (`/api/load-track`).
- **Active Group Switcher (`G1`–`G4`):** Color-coded top banner displays the active group and allows switching or regenerating groups `1..4`, plus per-camera `G1/G2/G3/G4` sharing checkboxes.
- **Linked Regenerate Drawer:** Adjusting `Target Cameras` updates `Avg Spacing (m)` (`round(track_len / count)`), and adjusting spacing updates target camera count automatically.
- **2D Flightpath Drawing:** Toggle `Draw Flightpath` (or `+ New Flightpath Cam`) to click ground-snapped anchors on the map (`> 2` points auto-smooth via centripetal Catmull-Rom splines), drag anchors, click segment midpoints to insert, right-click to delete, or snap an anchor to your current 3D free-cam position (`Snap Path Pt`).
- **Fullscreen 3D Editor (`F`):** Toggles fullscreen WebGL preview with optional `Trees` lowest-LOD translucent layer (`<2I` opaque + tree binary `/api/mesh` payload rendered with `depthMask=false` at default `50%` opacity and a live `0%–100%` opacity slider), full `act_wp[k] -> act_wp[k+1]` car playback span, `>4 px` drag threshold on `TrackingCam`, and automatic `Free-Look` reset when exiting fullscreen, switching cameras, or pressing Play:
  - `W/A/S/D`: Move horizontal forward/strafe left/back/strafe right
  - `Q / E`: Fly Up / Down (`+Y` / `-Y`)
  - `LShift` (`4x` fast) / `LCtrl` (`0.2x` slow)
  - Left-drag: Rotate aim (`StaticCam` updates orientation directly; `TrackingCam` stays aimed at car unless `Free-Look` is toggled)
  - Mouse wheel: Adjust `FOV` · Auto-refetches `/api/mesh` if camera flies `> 60 m` · `Undo` & `Reset` included
- **Apply & Save `.CAM`:** Writes backup + updated `.CAM` in place for loose tracks, or exports standalone `.CAM` + `overrides.json` into `cache/<slug>/export/` for `.MAS` tracks.

### Launch & CLI Recipes

```powershell
# Fastest: open browser studio directly & pick any ModDev / Installed .MAS / custom folder in UI
uv run rf2-cam-viewer

# Loose unpacked track via CLI (auto-discovers layout, builds cache/<slug>/geom_cache.npz)
uv run rf2-cam-gen --track "E:\rFactor 2\ModDev\Locations\MyTrack" --group 2 --html-report "cache/studio.html"

# .MAS-packed Installed track via CLI (specify --layout if multi-layout; ModMgr.exe auto-located)
uv run rf2-cam-gen --track "E:\rFactor 2\Installed\Locations\MyTrack" --layout LayoutName --spacing 220

# Standalone .CAM 3-line audit
uv run rf2-cam-gen --track "E:\rFactor 2\ModDev\Locations\MyTrack" --audit-cam "path/to/track.cam" --group 2
```
