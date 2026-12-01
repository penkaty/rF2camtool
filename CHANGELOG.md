# Changelog

All notable changes to `rF2camtool` are documented in this file. The project remains 100% track-agnostic and operates across both loose ModDev track folders and `.MAS`-packed Installed locations.

## [Unreleased]

### Added
- **Full-Circuit Car Playback & AIW Timing Sectors (`#circuitPlaybackBar`):** Added a bottom 2D-map playback bar (`Play Lap`/`Pause Lap`, `S/F` reset, `0.5x`/`1x`/`2x`/`4x` speed selector around `45.0 m/s`, live lap HUD) with proportional clickable/draggable `S1`/`S2`/`S3` sectors and `S/F`, `S2`, `S3` 2D map ticks extracted from `.AIW` `wp_score` transitions or `[Waypoint]` header lengths (with equal-thirds fallback). Emulates live rF2 signed 3D distance camera switching (`dist_3D - ActivationRadius`) across the active group, drives the live car marker and synced 3D viewport/`MovementPath` progression (clearing `Free-Look` on start and mutually pausing per-camera `#btnPlay`), and prefetches the upcoming camera's `/api/mesh` with stale-response cancellation.
- **3D Signed-Distance Swap-Risk Detection & Pulsing Alerts:** Both `audit_cam_group` and the live studio emulate `dist_3D - ActivationRadius` across `left`, `center`, and `right` road lines with a `2.0 m` near-tie margin. Conflicting activation points (`swap`, `near-swap`, `shadowed`) pulse red (`~500 ms` in/out) in 2D and 3D, display `SWAP` badges, a `Swap Risk` sidebar filter, and Inspector peer warnings.
- **Chronological Auto-Resolve Swap Risk:** Added `resolve_activation_swap_risks()` and `POST /api/resolve-swaps` (plus offline JS fallback) to tune `ActivationRadius` and slide `ActivationLocation` chronologically with soft GMT line-of-sight preference, automatically expanding to directly conflicting peers when needed. Available in both the Inspector warning box and Bulk Inspector.
- **Studio Group 1 Default & Multi-Group Save/Apply/Discard:** Fresh studio launches and track loads now default to **Group 1**; **Save Studio Edits** (`Ctrl+S`) and **Apply & Save `.CAM`** persist changes across every edited, regenerated, or drafted group (preserving untouched `.CAM` groups with a single backup), alongside separate **Discard Group** and confirmed **Discard All** actions.
- **Bulk Distance Culling Editor (`#bkClipFar`):** Exposed far clipping (`100–1,000,000 m`) in the mass-selection Bulk Inspector with keep/mixed placeholders and validation.
- **Save Studio Edits Drafts & Studio-Wide Undo/Redo:** Added `POST /api/save-draft` and `POST /api/discard-draft` persisting per-track, per-group drafts in `cache/<slug>/studio_edits.json` (auto-restored on reopen and cleared on `Apply & Save .CAM`, never touching `.mas`), plus per-group 80-step Undo/Redo (`Ctrl+Z` / `Ctrl+Y`) and `Ctrl+S` save shortcuts.
- **Live 2D/3D Camera Sync & 2D Camera Dragging:** Removed the redundant `Queue Override` button; Inspector edits and 2D camera drags now update the 2D map, `#selMetrics`, and 3D viewfinder (including nearby peer cameras/activation rings) immediately.

### Changed
- **Nearest-Activation-Point Handoffs:** Generated camera segments now switch at route-distance midpoints between adjacent activation points. Existing `.CAM` files retain repeated activation pairs, and the audit reports oversized activation-radius warnings without overriding manually chosen values.

### Fixed
- **Live Terrain-Following 2D Drag Height:** Tracked `_live_ground_y` with in-flight `/api/ground` request coalescing during 2D camera drags, updating camera Y continuously in the 3D viewfinder and eliminating hill-to-valley elevation compounding.

### Added
- **Activation-Point Studio Editing:** Select and edit each activation point's AIW waypoint and radius in the Inspector, drag points to snap to AIW waypoints on the 2D map, and resize their radii by dragging the displayed rings.
- **Distance Culling & Camera Placement:** Configure generated camera far clipping, edit it per camera, toggle map visibility for all four groups, and add cameras by clicking the track map.
- **Dataset Selection & Keyboard Range Selection:** Select all cameras in the active group regardless of list filters, or extend a contiguous sidebar selection with `Shift+ArrowUp/Down`; existing `Ctrl+Click` and `Shift+Click` selection remain available.

## [0.3.0] - 2026-11-29

### Added
- **Live Horizontal Progress Bar & `/api/progress` Endpoint:** Displays real-time horizontal loading bars inside the studio header, track picker modal, and regeneration wizard, polling `/api/progress` every `250 ms` and rendering live single-line `LOS progress: <done>/<total> (valid=<n>)` updates directly on the bar.
- **Dense Crowd Grid, Sightline Raycasting & Front-Edge Probing (`GEOM_CACHE_VERSION = 3`):**
  - Tightened `extract_crowd_anchors` deduplication to `1.5 m`.
  - Added `count_crowd_hits`, `count_near_foliage_hits`, and `nearest_crowd_or_foliage_edge` on `SpatialTrackGeometry`.
- **Empirical Timing & `Chase` Path Controls (`Flags1 +2`):**
  - Calibrated `TrackingCam` and `StaticCam` activation/hold rules across 15 diverse track `.CAM`/`.AIW` datasets.
  - Added `#ovChasePath` (`Chase Path (+2)`), `#bkChase` bulk selector, and `#wzPathMode` (`chase` vs `fixed_mps`) wizard control, plus `cands_v3_*.json` candidate cache versioning.

### Changed
- **Spectator Eye-Level Placement:** Allows placement down to `0.10 m` off road edges, places Tier-1/Tier-2 viewpoints strictly *in front* of 2D spectator cutouts and roadside foliage, and hard-rejects eye-level candidates whose sightline passes through crowd cutouts or shrubs within `9 m` of the lens.
- **Direction-Aware `StaticCam` Activation & Low Height:** Downstream-aimed `StaticCam`s slide activation forward near/at the camera (`-10..0 m`) and extend the preceding camera cleanly instead of cutting it short; upstream `StaticCam`s keep clean oncoming approach distance and cut shortly after pass-through; all auto-placed `StaticCam`s lower into `[0.50 m, eye_height]` with `+0.20 m` kerb/wall LOS step-up and view-cone checks.
- **Terrain-Verified Intercept Helicams:** Evaluates left/right/inner lateral profiles with `+10 m` vertical ridge-avoidance lifts and vertical spline smoothing to maximize full-pass LOS, pacing at `0.40–0.65×` car speed (`Flags1 |= 2`) in `chase` mode (or `18–32 m/s` in `fixed_mps`) while starting `~16%` ahead so the car overtakes the helicopter cleanly.

## [0.2.0] - 2026-11-29

### Added
- **Browser-First Studio & Separated Track Picker:** Zero-argument `rf2-cam-viewer` launch with separate `Scan rF2 Tracks` (`ModDev` + `Installed` `.MAS`) and `Open Selected` buttons plus persistent custom root storage (`studio_prefs.json`).
- **4-Preset Regenerate Wizard & Multi-Select Bulk Editing:** Step-by-step generator supporting `TV Cameras`, `Spectator Eye-Level`, `Helicam`, and `TV + Helicam`, plus `LCtrl+Click`/`Shift+Click` sector regeneration and batch property editing.
- **Interactive 2D Flightpaths & Fullscreen `WASD+Q/E` 3D Preview:** Centripetal Catmull-Rom spline editor, lowest-LOD billboard tree decoding, translucent 50% tree WebGL overlay, and `Fixed` vs `Auto-Zoom` FOV simulation.

## [0.1.0] - 2026-11-28

### Added
- Initial track-agnostic GMT3 binary decoder, 2D CSR spatial grid, cyclic DP lap camera solver with hairpin `ActivationRadius` safety guards, 3-line `.CAM` auditor, and prototype WebGL 3D peek viewer.
