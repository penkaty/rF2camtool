# `rF2camtool` — rFactor 2 Camera Studio & Generator

Geometry-aware spectator & flightpath camera generator, unencrypted GMT3 + `.MAS` occlusion engine, hairpin-safe activation solver, lowest-LOD tree previewer, and interactive 2D Canvas + Fullscreen `WSAD` WebGL 3D camera studio for rFactor 2 tracks.

## Package Layout

| Path | Tracked | Purpose |
| :--- | :---: | :--- |
| [`src/rf2camtool/tracks.py`](src/rf2camtool/tracks.py) | Yes | Multi-track layout discovery (loose unpacked & `.MAS` archives via `ModMgr.exe`), `.SCN` `SearchPath=` resolver (`rf2_tracks`) |
| [`src/rf2camtool/gmt.py`](src/rf2camtool/gmt.py) | Yes | Unencrypted GMT3 binary reader (`u1 & 0x100` 32-bit indices, multi-submesh `base_vertex`, AABB validation), generic `.SCN` classifier, lowest-LOD tree & billboard decoder, versioned `geom_cache.npz` & `25 m` CSR spatial/crowd/foliage grids (`rf2-gmt`) |
| [`src/rf2camtool/cam_gen.py`](src/rf2camtool/cam_gen.py) | Yes | Main-branch `.AIW` parser, 4-preset solver (`tv`, `spectator`, `helicam`, `tv_helicam`) with strict continuous LOS, crowd/canopy exclusion, low `StaticCam` promotion, `Chase` (`Flags1 +2`) vs `fixed_mps` Catmull-Rom `MovementPath` flightpaths, hairpin-safe `ActivationRadius` solver, multi-group `.CAM` writer & 3-line auditor (`rf2-cam-gen`) |
| [`src/rf2camtool/cam_viewer.py`](src/rf2camtool/cam_viewer.py) | Yes | Browser track picker (separate `Scan rF2 Tracks` & `Open Selected`), 3-step `Regenerate` wizard (`Path Move Mode`), `LCtrl+Click` multi-select bulk editor (`Chase Path +2`), 2D flightpath drawer, active-group switcher, fullscreen `WASD+Q/E` WebGL 3D studio with translucent 50% tree overlay & `/api/*` server (`rf2-cam-viewer`) |
| [`launch_studio.bat`](launch_studio.bat) | Yes | Double-clickable Windows launcher for `uv run rf2-cam-viewer` |
| [`tests/test_cam_gen.py`](tests/test_cam_gen.py) | Yes | Track-agnostic synthetic unit & integration tests (GMT3, trees, foliage/crowd exclusion, Chase/Fixed flightpaths, MAS, HTTP studio + progress endpoints) |
| [`docs/rf2_camera_pipeline.md`](docs/rf2_camera_pipeline.md) | Yes | Architecture, verified rF2 coordinate/GMT3/billboard/`Flags1` findings, CLI & UI guide |
| [`CHANGELOG.md`](CHANGELOG.md) | Yes | Versioned release history covering multi-track studio, flightpaths, empirical tuning, and live progress UI |
| `cache/` | **No** | Per-track local caches (`cache/<track_slug>/geom_cache.npz`, `cands_v3_*.json`, studio HTML, extracted `.MAS` assets & safe `.CAM` exports) |

## Requirements (Running Locally)

- **OS:** Windows 10/11 (64-bit) — required for rFactor 2, `ModMgr.exe` `.MAS` extraction, and the native folder picker.
- **Python:** `>= 3.12` (recommended via [`uv`](https://docs.astral.sh/uv/), or standard `pip` + `.venv`).
- **Python Dependencies:** `numpy >= 1.26` only (the HTTP server, JSON, WebGL studio UI, and ZIP/MAS helpers use Python stdlib).
- **Browser:** Any modern WebGL-capable browser (Chrome, Edge, Firefox).

## Setup

```powershell
git clone https://github.com/penkaty/rF2camtool.git
cd rF2camtool
uv sync
```

## Quickstart (Instant Browser Studio)

```powershell
# Launch the browser Camera Studio directly (or double-click launch_studio.bat):
# Opens your browser with a native OS folder picker + auto-detected ModDev & .MAS tracks.
uv run rf2-cam-viewer
```

## Save Behavior (DevMode vs Installed / `.MAS`)

- **Loose tracks (including `ModDev\Locations`):** Clicking **Apply & Save .CAM** writes in-place to the layout `.cam` file with timestamped backups in `_backups/`.
- **Installed `.MAS` tracks (e.g., `Installed\Locations`):** Clicking **Apply & Save .CAM** automatically writes the formatted `.cam` override directly to `<rF2_root>\UserData\Cameras\<layout>.cam` (with backups in `cache/<slug>/export/_backups/`), ready for rFactor 2 Retail once `"Broadcast Custom Cameras"` is enabled. If no rF2 root is configured, it falls back safely to `cache/<slug>/export/`.

## CLI Recipes (Optional Direct Track Run)

```powershell
# 1. Pre-load a specific loose or .MAS track into the studio
uv run rf2-cam-viewer --track "E:\SteamLibrary\steamapps\common\rFactor 2\ModDev\Locations\<TrackName>"

# 2. Generate cameras via CLI (auto-scales count from track length; .MAS exports go safely to cache/<slug>/export/)
uv run rf2-cam-gen --track "<path-to-track-folder>" --group 2 --spacing 220 --flightpath-style dolly --flightpath-ratio 0.12 --html-report "cache/studio.html"

# 3. Audit an existing .CAM group across left / center / right trajectories
uv run rf2-cam-gen --track "<path-to-track-folder>" --audit-cam "<path-to-file>.cam" --group 2

# 4. Run unit & integration tests (synthetic fixtures; no game installation needed)
uv run python -m unittest discover -s tests -v
```

See [`docs/rf2_camera_pipeline.md`](docs/rf2_camera_pipeline.md) for verified coordinate math, GMT3 billboard channel findings, fullscreen `WSAD+Q/E` controls, flightpath spline editing, and safe `.MAS` export behavior.
