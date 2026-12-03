# rFactor 2 Multi-Track Camera Studio (`rf2camtool`)

Automated, geometry-aware trackside & flightpath camera generator, hairpin-safe activation solver, lowest-LOD foliage & trackside-object engine, and interactive WebGL 3D studio for rFactor 2 tracks (supporting both loose unpacked DevMode tracks and `.MAS`-packed Installed tracks).

---

## 1. Why This Toolchain Exists

Authoring trackside and moving camera sets (`Groups=1..4`) in rF2 DevMode or legacy editors has four structural bottlenecks:
1. **DevMode free-camera & TweakBar GUI:** Slow for full-circuit placement and offers no automated line-of-sight or non-local activation sphere overlap checker.
2. **Legacy GMT / rF1 CAM tools:** Unreliable rendering and strip modern rF2 fields (`mPostProcessPresetIndex`, `ShadowParams`, `ListenerVol`, `MinimumFOV`, nested `MovementPath` blocks).
3. **Activation-point handoffs:** Camera selection follows the nearest activation point along the lap, so transitions occur halfway between adjacent points—not when the car crosses either point. Treating each activation point as a segment boundary shifts handoffs and can cause cameras to engage too early or late.
4. **Foliage & dense treelines:** Dense roadside trees can swallow static viewpoints or block sightlines if foliage volumes are ignored.

`rf2camtool` solves these cleanly via **on-disk / `.MAS`-extracted `.SCN` + `.AIW` + `.GMT` analysis**, **cyclic dynamic programming**, **3-line hairpin audits**, **Centripetal Catmull-Rom `MovementPath` flightpaths**, and an **interactive 2D + Fullscreen `WASD+Q/E` 3D studio**.

---

## 2. Architecture & Data Flow

```mermaid
flowchart TD
    TRK["Loose Track Dir OR Installed .MAS Dir"] --> DISC["src/rf2camtool/tracks.py\n(Layout Discovery, SearchPath, ModMgr.exe Extract, UserData\\Cameras)"]
    DISC --> GMT["src/rf2camtool/gmt.py\n(GEOM_CACHE_VERSION = 6: GMT3 Surfaces, Fences, Props, Trees, 25 m CSR Grid)"]
    DISC --> GEN["src/rf2camtool/cam_gen.py\n(AIW + Foliage/Crowd Exclusion + DP + StaticCam + Flightpaths)"]
    GMT --> CACHE["cache/<slug>/geom_cache.npz & cands_v3_*.json\n(gitignored)"]
    CACHE --> GEN
    GEN --> CAM["Loose: Backup + Write .CAM\nMAS: Auto-export UserData\\Cameras\\*.cam (fallback cache/<slug>/export/)"]
    CACHE --> SRV["src/rf2camtool/cam_viewer.py\n(2D Flightpath Canvas + RFM2 WebGL 3D Studio + player.json Toggle)"]
    GEN --> SRV
    SRV -->|/api/apply, /api/regenerate, /api/enable-custom-cameras| CAM
```

---

## 3. Modules & Tracked/Untracked Boundaries

| File | Tracked | Responsibility |
| :--- | :---: | :--- |
| [`src/rf2camtool/tracks.py`](../src/rf2camtool/tracks.py) | Yes | Discovers multi-layout loose or `.MAS` tracks, persists selected rF2 root (`studio_prefs.json`), resolves `.SCN` `SearchPath=`, locates `ModMgr.exe` to extract `.SCN`/`.AIW`/`.CAM`/`.GDB`/`.GMT` cleanly (plus pure-Python reader for simple unencrypted MAS), resolves `UserData\Cameras\<layout>.cam` export paths for `.MAS` tracks, and reads/enables `"Broadcast Custom Cameras"` in `UserData\player\player.json`. |
| [`src/rf2camtool/gmt.py`](../src/rf2camtool/gmt.py) | Yes | Decodes unencrypted GMT3 meshes (`GEOM_CACHE_VERSION = 6`), classifies `.SCN` instances using generic rF2 flags (`HATTarget`, `CollTarget`, `Render=False`) + non-track-specific patterns, extracts ground surface materials, translucent fences (`DEFAULT_FENCE_RE`), trackside props, lightweight people/crowd markers (`DEFAULT_CROWD_RE` + `ANIM_PEOPLE_RE`), and lowest-LOD 3D/billboard trees, builds 2D CSR spatial & `1.5 m` crowd grids, and relocates ModDev `xsector` `.gmt` timing planes (`update_timing_xsector_gmts`). |
| [`src/rf2camtool/cam_gen.py`](../src/rf2camtool/cam_gen.py) | Yes | Parses main-branch `.AIW` (including `fast_pts` & fixed edge offset signs), evaluates front-of-crowd/front-of-foliage bank & TV-crane candidates with strict continuous 10 m LOS, empirical approach/exit DP timing, corner-exit & open-space bias, low direction-aware `StaticCam` promotion (`0.50 m`..eye height) with view-cone checks, terrain-verified intercept `Chase` (`Flags1 +2`, `0.40–0.65`) vs `fixed_mps` Helicam (3-point activation) & roadside Catmull-Rom `MovementPath` flightpaths, emits `MinimumFOV`/`MaximumZoomFactor` & multi-group `Groups` bitmasks, writes `.CAM` with `_backups/`, and runs 3-line audits. |
| [`src/rf2camtool/cam_viewer.py`](../src/rf2camtool/cam_viewer.py) | Yes | Renders interactive North-up 2D Canvas (click/`LCtrl+Click` multi-select, Share Groups, `512`-camera pool counter, `Edit Sectors`, `Draw Flightpath` splines) + `RFM2` WebGL 3D studio (`#meshQuality` Low/Med/High, `+1000 m` render distance, translucent fences & trees, `#chkPeople`, `#chkAiw3d`, AIW fast-line preview car, decoupled 3D editing) + live horizontal progress bar (`/api/progress`) + Fullscreen `WASD`/`Q`/`E` free-cam + first-launch rF2 folder setup & Scan/Open Track Picker + 3-step Regenerate Wizard + dynamic window title + `UserData\Cameras` auto-export & `player.json` toggle + frozen-exe `default_cache_root()`. |
| [`scripts/studio_entry.py`](../scripts/studio_entry.py) | Yes | Minimal PyInstaller entry point invoking `rf2camtool.cam_viewer:main`. |
| [`scripts/build_release.py`](../scripts/build_release.py) | Yes | Builds the standalone portable Windows `--onedir` + `--console` PyInstaller bundle (`dist/rF2camtool/rF2camtool.exe`) and packages `dist/rF2camtool-<tag>-win64.zip` (excluding `cache/`). |
| [`tests/test_cam_gen.py`](../tests/test_cam_gen.py) | Yes | Synthetic track, GMT3/billboard tree, ground surface & translucent fence, people/crowd routing, `xsector` relocation, front-of-crowd & sightline exclusion, terrain-verified Helicam, Chase vs Fixed `MovementPath`, MAS/`UserData\Cameras`/`player.json`, frozen-exe pathing, `/api/progress`, and HTTP studio API test suite. |
| [`CHANGELOG.md`](../CHANGELOG.md) | Yes | Track-agnostic Keep-a-Changelog release history. |
| `cache/<slug>/` | **No** | Extracted `.MAS` files, `geom_cache.npz`, `cands_v3_*.json`, `studio_edits.json`, generated studio HTML, and `.MAS` `.CAM` fallback exports/backups (resolved next to `rF2camtool.exe` when frozen). |

---

## 4. Verified Engine Findings & Invariants

### 4.1 `.CAM` Negated Coordinates, Orientation & Multi-Group Bitmask
- **`Position`, `ActivationLocation`, and `ControlPoint` store negated world coordinates `(-X, -Y, -Z)`** relative to `.AIW`/`.GMT` (more negative `Y` = higher elevation).
- **`Orientation=(pitch, yaw, roll)`** in radians, where `d = aim_world - cam_world`:
  - `pitch = atan2(d.y, hypot(d.x, d.z))`
  - `yaw = atan2(-d.x, d.z) mod 2π`
- **`Groups=<bitmask>`:** Bits `1, 2, 4, 8` correspond to Groups `1..4` and can be OR'd (`Groups=3` shares a camera in both Group 1 and Group 2).
- **Fixed FOV vs Auto-Zoom:** Keeping `Flags1` bit `0` (`1`) OFF holds fixed FOV while permitting `4` (Shake), `8` (Handheld), and `12` (`4+8`).
- **`MovementPath` & `Flags1` Chase Bit (`+2`):** `TrackingCam` blocks with active `MovementPath { ControlPoint=(...) }` omit `ValidPaths=(0)` and interpret `MovementRate=(...)` according to `Flags1` bit 1 (`2`):
  - **Chase ON (`Flags1 |= 2`, default `chase` mode):** `MovementRate` multiplies target car speed along the spline (`~0.40–0.65` for intercept Helicam sweeps that start `~16%` ahead so the car catches and overtakes cleanly; `~0.12–0.30` for roadside dollies/cranes).
  - **Chase OFF (`fixed_mps` mode):** `MovementRate` is an absolute travel speed in `m/s` along `MovementPath` (`~18–32 m/s` Helicam; `~1.8–5.0 m/s` dolly/crane). Small values like `0.04` without `+2` move at only `4 cm/s` and look visually stationary.

### 4.2 Coordinate Handedness Across Renderers
- **rF2 World `(X, Y-up, Z)` (Direct3D LH):** `+X = East`, `+Y = Up`, `+Z = North`.
- **2D Canvas (`+Y` down):** Screen Y negates `Z` (`-(z - view.cz)`) for true North-up compass alignment.
- **WebGL 3D Studio (OpenGL RH):** Vertex shader maps `(x, y, z) -> (x, y, -z)` and `lookAt` transforms `eye`/`tgt` identically. Camera-relative horizontal `WASD` uses forward `(fx, 0, fz)` and right `(fz, 0, -fx)` to preserve exact left/right in-game parity.

### 4.3 Unencrypted GMT3, Surface Materials, Fences & Decimation
- GMT3 headers store `u0, u1 = 2×u32 @ 0..8` (`end_off = 4 + u0`), AABB `bmin, bmax @ 200..224`, `nv, voff, ni, ioff @ 316..332` (`stride = (ioff - voff) // nv`), and `nsub @ 332`.
- **32-bit index flag (`u1 & 0x100`):** Meshes with `u1 & 0x100` use 32-bit `<u4` indices even when `nv <= 65,535`; multi-submesh meshes can keep 16-bit `<u2` indices even above `65,535` total vertices.
- **Multi-submesh `base_vertex` table:** Both legacy (`0x374`) and DX11 (`0x3c8`) GMT3 headers store a `156`-byte-per-submesh record table starting at byte offset `888` (`0x378`), with `(s_nv=w[1], s_ni=w[3], base_v=w[6], base_i=w[8])`. When a submesh's indices are local (`< s_nv`), `base_v` is added to `idx[base_i : base_i + s_ni]`.
- **Direct vs end-relative validation:** Evaluates direct (`4 + voff`, `4 + ioff`, handling trailing animation/footer bytes) and end-relative (`4 + u0 - ni*idx_size`, handling DX11 shifted offsets) candidates against finite bounds and the header AABB (`bbox_err < 0.05` short-circuit).
- **Cache versioning:** `geom_cache.npz` embeds `cache_version = 6` (`GEOM_CACHE_VERSION = 6`); older caches auto-rebuild on load (`1.5 m` crowd grid). Candidate caches use `cands_v3_*.json`.
- **Ground Surface Classification:** Submesh material tables classify ground triangles into `grass`, `asphalt`, `kerb`, `gravel`, `paint`, `water`, and `concrete` for accurate 3D viewport coloring.
- **Translucent Fences (`DEFAULT_FENCE_RE`) & `RFM2` Streaming:** Catchfences and mesh barriers pack after solid `buildings` via `n_solid_tris` so line-of-sight occlusion stays solid while the 3D viewport renders fences at `0.25` alpha. `/api/mesh` streams `RFM2` binary payloads (`<4I` header + `16 B/vert` `f32 xyz + u8 rgba`), using vertex-grid cluster decimation (`_cluster_decimate_mesh`) to preserve silhouette quality across `#meshQuality` (`Low`/`Med`/`High`).
- **Lightweight People Markers (`DEFAULT_CROWD_RE` + `ANIM_PEOPLE_RE`):** Spectators, pit crew, marshals, photographers, and animated workers are routed out of heavy 3D meshes into lightweight `crowds` markers (toggled via `#chkPeople`).
- **Lowest-LOD Trees & Billboard Quads:** `.SCN` tree instances with multiple `MeshFile=` LODs choose the lowest-detail mesh (largest `LODOut` / `2D`/`billboard` naming). Camera-facing billboard tree GMTs pack 4 collapsed quad vertices at each tree's ground origin and encode `(±half_width, height)` in the final 2 vertex floats (`stride >= 24`), driving full-canopy foliage exclusion (`half_width * 1.05 + 0.8 m` + padded 3D foliage triangle AABBs via `check_point_in_foliage(..., full_canopy=True)`), spectator/crowd exclusion (`check_point_in_crowd(..., min_dist=2.2)`), soft LOS penalties, and crossed-quad 3D preview proxies.

### 4.4 `.AIW` Guards, Continuous LOS & Placement Invariants
- Strip trailing `//` comments before parsing and flush waypoint records when `wp_pos=` begins.
- Clamp open-cliff `30.0 m` `wp_width`/`wp_dwidth` sentinels via `min(far_or_coll, road + 2.5 m)`.
- `AIWTrack.fast_pts` (`wp_pathinfo2` / `wp_path`) drives the 3D preview car along the racing line, and `compute_track_edge_offsets` uses `-lat_left` (left) and `+lat_left` (right) so viewport road ribbons align accurately with track geometry.
- Spectator eye-level placement detects front crowd/foliage edges via `nearest_crowd_or_foliage_edge`, places viewpoints strictly *in front* of 2D spectator cutouts and shrubs (`0.10–3.2 m` off road edges), hard-rejects sightlines crossing crowd cutouts (`count_crowd_hits`) or shrubs within `9 m` of the lens (`count_near_foliage_hits`), enforces strict continuous `10 m` LOS without skipping occluded gaps, targets empirical approach/exit splits (`~30–40%` approach / `~60–70%` exit), favors corner exits & open stretches (`1.35x` DP spacing boost), and promotes occluded/one-sided points into direction-aware low `StaticCam` shots (`[0.50 m, eye_height]`, sliding downstream `StaticCam` activation forward near `-10..0 m` so preceding cameras are never cut short, with view-cone checks). Helicams support 3-point activation placement.
- **ModDev Timing Sector Relocation (`update_timing_xsector_gmts`):** Applying sector edits in ModDev relocates `xsector` `.gmt` meshes cleanly while preserving vertex normals and trailing GMT footer bytes.
- Each camera activation point owns the cyclic AIW-route interval bounded by the route-distance midpoints to its previous and next activation points. The active camera therefore changes at the average route distance between adjacent points; for repeated activation pairs, every point participates independently. Do not model this handoff as a radius-sphere crossing.
- Automatically generated radii use the road-width, non-local-clearance, and peer-spacing heuristic (nominally `R_min <= ActRadius <= min(14.0, D_other - 4.0, 0.5 * d_peer - 3.0)`). Existing/manual radii remain unchanged; the audit reports oversized-radius warnings rather than silently clamping them. Disconnected sphere intersections remain diagnostic only and do not determine which camera is active.

### 4.5 Live Studio, `UserData\Cameras` & Portable Exe Invariants
- **3D Signed-Distance Swap Detection:** `analyze_activation_swap_risks()` (mirrored in JS `updateSwapRisk()`) evaluates `dist_3D(p, act) - ActivationRadius` across `left`, `center`, and `right` lines with `SWAP_NEAR_MARGIN_M = 2.0`. Consecutive same-camera waypoints are compressed into cyclic runs (`len(runs) >= 3` guard prevents false positives on 2-camera laps or adjacent same-camera activation points), and `near-swap` intervals merge gaps won exclusively by the same camera.
- **Chronological Swap Resolution:** `resolve_activation_swap_risks()` preserves camera `Position` and cyclic route order: Pass 1 tunes `ActivationRadius` via safe clearance bounds; Pass 2 runs bounded coordinate descent on `(wp_idx, radius)` with `geom.batch_los_visible` as a soft preference so triggers do not slide behind blind crests; Pass 3 expands to directly conflicting peer cameras only if adjusting the selected camera(s) alone leaves conflicts.
- **Live 2D Camera Drag Elevation (`_live_ground_y`):** Height above ground must be computed from `effPos[1] - c._live_ground_y` (never `c.dy_g + ovDy`, which compounds terrain deltas across successive hill/valley drags). `applyLiveCameraGround()` coalesces in-flight `/api/ground` calls during `mousemove` and guards against stale responses after `mouseup`.
- **Reloadable Studio Drafts:** `ViewerSession` stores per-group drafts in `cache/<slug>/studio_edits.json` (auto-restored on track load and group switch; pruned for every applied group on `Apply & Save .CAM`, or cleared selectively via **Discard Group** / **Discard All**), keeping `.cam` and `.mas` files untouched until explicit export.
- **`UserData\Cameras` Auto-Export & `player.json` Toggle:** `.MAS` tracks in `Installed\Locations` with a configured `rf2_root` automatically write formatted `.cam` overrides to `<rF2_root>\UserData\Cameras\<layout>.cam` (with timestamped backups in `cache/<slug>/export/_backups/`). When `"Broadcast Custom Cameras"` is `false` in `UserData\player\player.json`, the studio surfaces an inline warning and one-click **Enable in player.json** button (`POST /api/enable-custom-cameras`), performing a targeted regex edit that preserves rF2 `#` comments and formatting.
- **Dynamic Window Title:** `<title>` updates live from `rF2 Camera Studio` to `<Track Display Name> — rF2 Camera Studio` on track load and `Server Stopped — rF2 Camera Studio` on shutdown.
- **Frozen-Executable Portability:** When packaged via PyInstaller (`sys.frozen` is true), `default_cache_root()` resolves `cache/` next to `rF2camtool.exe` rather than `_MEIPASS` or an arbitrary working directory, and `browse_folder_native()` skips the `sys.executable -c` tkinter child process in favor of the PowerShell `FolderBrowserDialog` (`RF2_PICKER_INIT_DIR`).

---

## 5. Studio Controls & Usage

### Interactive 2D + 3D Studio Controls
- **First-Launch rF2 Setup & Track Picker (`#trackModal`):** On first launch (when no `rf2_root` is saved in `cache/studio_prefs.json`), prompts for the user's rFactor 2 folder instead of scanning hardcoded paths, while keeping already-cached tracks accessible immediately. `Scan rF2 Tracks` (`POST /api/scan-tracks`) scans both `ModDev\Locations` and `Installed\Locations`, while `Open Selected` (or double-clicking) opens the highlighted layout into the editor.
- **Active Group Switcher, Share Groups & Camera Pool (`G1`–`G4`):** Studio launches and track loads default to **Group 1**; the color-coded top banner displays the active group, **Share Groups** sync across `G1–G4`, and a live `512`-camera pool counter (`tracking_total/512`).
- **Map Group Visibility, Camera Placement & Timing Sectors:** Toggle each of the four camera groups independently on the map. Use `+ New Camera`, then click the track map to place a camera at the clicked ground position, or use **Edit Sectors** to adjust AIW timing sectors (and relocate ModDev `xsector` GMTs).
- **3-Step Regenerate Wizard (`#regenModal`):** Walk through **Style & Scope → Tune Parameters (`Path Move Mode`: `chase` vs `fixed_mps`, and `Distance Culling` far clip in meters) → Review & Generate** (or `Quick Generate (Defaults)`) across 4 camera presets. New sets default to a `10,000 m` far clip; each camera’s `Distance Culling` can be edited in the Inspector.
  - **`TV Cameras` (`tv`):** Elevated broadcast cranes (`4.5–9 m`), prolonged straight-section spacing, `StaticCam` + `TrackingCam` mix, and dynamic Auto-Zoom (`Flags1 |= 1`, `MinimumFOV`, `MaximumZoomFactor`).
  - **`Spectator Eye-Level` (`spectator`):** Trackside human eye-level viewpoints (`1.8 m`) adjacent to crowd volumes and tight road edges with full-canopy foliage/crowd exclusion, low `[0.50 m, eye_height]` `StaticCam` shots on occluded corners, and optional dolly/crane `MovementPath`.
  - **`Helicam` (`helicam`):** Aerial helicopter passes (`25–45 m` altitude) spanning prolonged sections smoothly via Catmull-Rom `MovementPath` splines (`Flags1 |= 2` Chase speed scaling by default, 3-point activation).
  - **`TV + Helicam` (`tv_helicam`):** Blends elevated TV cranes on corners with sweeping aerial Helicam passes across open sections.
- **Multi-Select & Bulk Edit (`LCtrl+Click` / `Shift+Click`):** Select multiple cameras on either the 2D map or camera list to open the Bulk Edit panel; use **Select All** to select every camera in the active group dataset (including filtered-out rows), or **Select Visible** for the current list filter. In the sidebar, `Shift+ArrowUp/Down` extends a contiguous selection from the selection anchor. Bulk actions include tri-state group checkboxes (`G1–G4`), **`Regenerate Selected (N)`** (runs the Regenerate Wizard scoped to the selected lap sectors while preserving unselected cameras), Delete/Restore toggles, and batch Type/FOV/Auto-Zoom/Chase Path (`+2`)/`dY`/Distance Culling (`100–1,000,000 m`) edits.
- **2D Flightpath Drawing:** Toggle `Draw Flightpath` (or `+ New Flightpath Cam`) to click ground-snapped anchors on the map (`> 2` points auto-smooth via centripetal Catmull-Rom splines), drag anchors, click segment midpoints to insert, right-click to delete, or snap an anchor to your current 3D free-cam position (`Snap Path Pt`).
- **Activation-Point Editing & Live Swap-Risk Alerts:** The Inspector selects each activation point and exposes its AIW waypoint, radius, and add/rim/delete controls. On the 2D map, drag a selected activation marker to snap it to the nearest AIW waypoint, or drag the displayed radius ring to resize it. Repeated activation-location/radius pairs from existing `.CAM` files are preserved through editing and apply/export. Both `audit_cam_group` and the live studio emulate rF2's signed 3D distance switching (`dist_3D - ActivationRadius`) across `left`/`center`/`right` lines with a `2.0 m` near-tie margin, pulsing risky activation markers red (`~500 ms` in/out) and surfacing `SWAP` badges, a `Swap Risk` filter, and Inspector peer warnings.
- **Fullscreen 3D Editor (`F`):** Toggles fullscreen WebGL preview streaming `RFM2` geometry with `#meshQuality` (`Low`/`Med`/`High`), `+1000 m` render distance, hemisphere+sun shading, horizon fog, GMT3 ground surface colors, translucent fences (`0.25` alpha), optional translucent `Trees` (`depthMask=false`, `0%–100%` slider), lightweight `#chkPeople` crowd markers, `#chkAiw3d` AIW path overlay, decoupled 3D editing, AIW fast-line car playback over the selected activation point's midpoint-bounded route interval, `>4 px` drag threshold on `TrackingCam`, and automatic `Free-Look` reset when exiting fullscreen, switching cameras, or pressing Play:
  - `W/A/S/D`: Move horizontal forward/strafe left/back/strafe right
  - `Q / E`: Fly Up / Down (`+Y` / `-Y`)
  - `LShift` (`4x` fast) / `LCtrl` (`0.2x` slow)
  - Left-drag: Rotate aim (`StaticCam` updates orientation directly; `TrackingCam` stays aimed at car unless `Free-Look` is toggled)
  - Mouse wheel: Adjust `FOV` · Auto-refetches `/api/mesh` if camera flies `> 60 m` · `Undo` & `Reset` included
- **Live 2D/3D Sync, Camera Dragging & Studio Undo/Redo:** All Inspector edits (`dX/dY/dZ`, `FOV`, `Type`, `Flags`, `Act WP`, `Activation radius`) and 2D map drags (camera position with real-time terrain-following height above ground, activation waypoint/radius, flightpath anchors) update the 2D map, 3D viewfinder, and swap-risk status immediately. The 3D viewfinder scrubs over the selected activation point's midpoint-bounded route interval, renders nearby peer cameras and activation rings in 3D, and pulses risky activation rings red (`~500 ms` in/out). Use **Auto-Resolve Swap Risk** in the Inspector or Bulk Inspector to chronologically tune `ActivationLocation`/`ActivationRadius` (preferring GMT line-of-sight when available). Studio-wide **Undo / Redo** (`Ctrl+Z` / `Ctrl+Y`, up to 80 steps per group) covers every camera, activation, flightpath, bulk, and regenerate action.
- **Full-Circuit Car Playback (`#circuitPlaybackBar`):** Bottom 2D-map bar (`Play Lap`/`Pause Lap`, `S/F` reset, `0.5x`/`1x`/`2x`/`4x` speed around `45.0 m/s`, clickable/draggable proportional `S1`/`S2`/`S3` sector scrubber) drives a live car marker along the cyclic AIW route with `S/F`, `S2`, and `S3` map markers extracted from `.AIW` `wp_score` transitions or `[Waypoint]` `sector_1_length`/`sector_2_length` (falling back to equal thirds). Switches the active camera and 3D viewport live using rF2's minimum signed 3D distance (`dist_3D - ActivationRadius`), smoothly advances `MovementPath` cameras, prefetches upcoming `/api/mesh` geometry with stale-request guards, clears `Free-Look` on start, and stays mutually exclusive with per-camera `#btnPlay` playback.
- **Save Studio Edits vs. Apply & Save `.CAM`:** **Save Studio Edits** (`Ctrl+S`) persists reloadable drafts across every edited group in `cache/<slug>/studio_edits.json` (auto-restored on reopen, with **Discard Group** to revert the active group and **Discard All** to clear every group's session edits and drafts after confirmation) without writing `.cam` or mutating `.mas`. **Apply & Save `.CAM`** applies every group modified in-session, regenerated, or stored in `studio_edits.json` (with one backup, preserving untouched `.cam` groups verbatim — writing in place for loose tracks, or auto-exporting to `<rF2_root>\UserData\Cameras\<layout>.cam` for `.MAS` tracks with inline **Enable in player.json** support, falling back to `cache/<slug>/export/` when no rF2 root is set) and clears saved drafts across all applied groups.

### Launch & CLI Recipes

```powershell
# Portable Windows release: extract rF2camtool-v1.0-win64.zip and run:
.\rF2camtool\rF2camtool.exe

# From source: open browser studio directly & pick any ModDev / Installed .MAS / custom folder in UI
uv run rf2-cam-viewer

# Loose unpacked track via CLI (auto-discovers layout, builds cache/<slug>/geom_cache.npz)
uv run rf2-cam-gen --track "E:\rFactor 2\ModDev\Locations\MyTrack" --group 2 --html-report "cache/studio.html"

# .MAS-packed Installed track via CLI (specify --layout if multi-layout; ModMgr.exe auto-located)
uv run rf2-cam-gen --track "E:\rFactor 2\Installed\Locations\MyTrack" --layout LayoutName --spacing 220

# Standalone .CAM 3-line audit
uv run rf2-cam-gen --track "E:\rFactor 2\ModDev\Locations\MyTrack" --audit-cam "path/to/track.cam" --group 2

# Build the portable Windows release zip locally (requires PyInstaller)
uv run python scripts/build_release.py --tag v1.0
```
