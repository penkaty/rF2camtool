# `rF2camtool` — rFactor 2 Camera Studio & Generator

Automated, geometry-aware camera generator and interactive 2D + fullscreen `WASD+Q/E` WebGL 3D Camera Studio for rFactor 2 tracks. Works with both loose `ModDev` track folders and `.MAS`-packed `Installed` locations.

## Key Features

- **4 Automated Camera Presets:** Generate `TV Cameras`, `Spectator Eye-Level`, `Helicam`, or `TV + Helicam` sets with continuous GMT3 line-of-sight checking and foliage/crowd avoidance.
- **Interactive 2D & Fullscreen 3D Studio:** Edit camera positions, flightpath splines, and activation points on a North-up 2D map or fly freely in a WebGL 3D viewport featuring ground surface materials, translucent fences/trees, and full-circuit car playback.
- **Swap-Risk Detection & Group Tools:** Live 3D signed-distance swap-risk alerts with one-click chronological auto-resolve, Share Groups (`G1–G4`), studio-wide Undo/Redo, and reloadable per-track drafts.
- **DevMode & Installed `.MAS` Support:** Discovers both loose tracks and `.MAS` archives (via `ModMgr.exe`), prompting for your rFactor 2 folder on first launch.

## Quickstart — Portable Windows Release (Recommended)

1. Download **`rF2camtool-v1.0-win64.zip`** from [GitHub Releases](https://github.com/penkaty/rF2camtool/releases).
2. Extract the folder anywhere and double-click **`rF2camtool.exe`** (no Python installation required).
3. On first launch, select your rFactor 2 installation folder in the browser picker. Track caches and preferences are stored in `cache\` next to `rF2camtool.exe`.

## Running from Source (Optional)

- **Requirements:** Windows 10/11 (64-bit), Python `>= 3.12` (recommended via [`uv`](https://docs.astral.sh/uv/)), `numpy >= 1.26`, and a modern WebGL-capable browser (Chrome, Edge, or Firefox).

```powershell
git clone https://github.com/penkaty/rF2camtool.git
cd rF2camtool
uv sync
uv run rf2-cam-viewer
```

You can also double-click [`launch_studio.bat`](launch_studio.bat) to start the browser studio.

## Save Behavior (DevMode vs Installed `.MAS`)

- **Loose tracks (including `ModDev\Locations`):** Clicking **Apply & Save .CAM** writes in-place to the layout `.cam` file with timestamped backups in `_backups/`.
- **Installed `.MAS` tracks (`Installed\Locations`):** Clicking **Apply & Save .CAM** automatically writes the formatted `.cam` override to `<rF2_root>\UserData\Cameras\<layout>.cam` (with backups in `cache/<slug>/export/_backups/`). If `"Broadcast Custom Cameras"` is disabled in `UserData\player\player.json`, the studio shows an inline **Enable in player.json** button. If no rF2 root is configured, exports fall back safely to `cache/<slug>/export/`.

## CLI Recipes (Optional)

```powershell
# 1. Pre-load a specific loose or .MAS track into the studio
uv run rf2-cam-viewer --track "E:\SteamLibrary\steamapps\common\rFactor 2\ModDev\Locations\<TrackName>"

# 2. Generate cameras via CLI (.MAS exports go safely to cache/<slug>/export/)
uv run rf2-cam-gen --track "<path-to-track-folder>" --group 2 --spacing 220 --flightpath-style dolly --flightpath-ratio 0.12 --html-report "cache/studio.html"

# 3. Audit an existing .CAM group across left / center / right trajectories
uv run rf2-cam-gen --track "<path-to-track-folder>" --audit-cam "<path-to-file>.cam" --group 2

# 4. Run unit & integration tests (synthetic fixtures; no game installation needed)
uv run python -m unittest discover -s tests -v
```

## Documentation

- [`docs/rf2_camera_pipeline.md`](docs/rf2_camera_pipeline.md) — Architecture, GMT3/CAM internals, and full studio controls reference.
- [`CHANGELOG.md`](CHANGELOG.md) — Versioned release history.
