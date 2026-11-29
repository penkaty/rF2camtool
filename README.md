# `rF2camtool` — rFactor 2 Automated Spectator Camera Toolkit

Geometry-aware spectator camera generator, unencrypted GMT3 binary occlusion engine, hairpin-safe activation solver, and interactive 2D Canvas + WebGL 3D GMT peek viewer for rFactor 2 tracks.

## Package Layout

| Path | Tracked | Purpose |
| :--- | :---: | :--- |
| [`src/rf2camtool/gmt.py`](src/rf2camtool/gmt.py) | Yes | GMT3 binary mesh reader, `.SCN` instance classifier, `25 m` CSR spatial grid, ground height & 2D-DDA line-of-sight queries (`rf2-gmt`) |
| [`src/rf2camtool/cam_gen.py`](src/rf2camtool/cam_gen.py) | Yes | Main-branch `.AIW` parser, candidate generation, cyclic DP solver, hairpin-safe `ActivationRadius` solver, `.CAM` writer & 3-line auditor (`rf2-cam-gen`) |
| [`src/rf2camtool/cam_viewer.py`](src/rf2camtool/cam_viewer.py) | Yes | North-up 2D Canvas + WebGL 3D GMT peek review UI & `/api/mesh` local HTTP server (`rf2-cam-viewer`) |
| [`tests/test_cam_gen.py`](tests/test_cam_gen.py) | Yes | Unit and Targa Florio integration tests |
| [`docs/rf2_camera_pipeline.md`](docs/rf2_camera_pipeline.md) | Yes | Detailed architecture, verified rF2 coordinate/GMT3 findings, `overrides.json` schema, and benchmarks |
| `cache/` | **No** | Local spatial caches (`targa_geom_cache.npz`, `targa_candidates_cache.json`) and generated HTML review map (`targa_group2_review.html`) |

## Setup

```powershell
git clone https://github.com/penkaty/rF2camtool.git
cd rF2camtool
uv sync
```

## CLI Quickstart

```powershell
# 1. Build or refresh the GMT3 spatial geometry cache
uv run rf2-gmt `
  --scn "E:\SteamLibrary\steamapps\common\rFactor 2\ModDev\Locations\TargaFlorio73\Targa_Florio_73\TARGA_FLORIO_73.SCN" `
  --gmt-dir "E:\SteamLibrary\steamapps\common\rFactor 2\ModDev\Locations\TargaFlorio73\Assets\GMT" `
  --cache "cache/targa_geom_cache.npz" --rebuild

# 2. Generate Group 2 spectator cameras + audit + interactive HTML review map
uv run rf2-cam-gen `
  --track-dir "E:\SteamLibrary\steamapps\common\rFactor 2\ModDev\Locations\TargaFlorio73\Targa_Florio_73" `
  --gmt-dir "E:\SteamLibrary\steamapps\common\rFactor 2\ModDev\Locations\TargaFlorio73\Assets\GMT" `
  --out-cam "E:\SteamLibrary\steamapps\common\rFactor 2\ModDev\Locations\TargaFlorio73\Targa_Florio_73\TARGA_FLORIO_73.cam" `
  --html-report "cache/targa_group2_review.html"

# 3. Launch the 2D/3D WebGL GMT peek viewer (http://127.0.0.1:8766/)
uv run rf2-cam-viewer --serve --open

# 4. Run unit & integration tests
uv run python -m unittest discover -s tests -v
```

See [`docs/rf2_camera_pipeline.md`](docs/rf2_camera_pipeline.md) for full engine findings, `overrides.json` schema, and the roadmap (Blender sector-chunk export, live `POST /api/apply` web rebuild, multi-track generalization, animated `MovementPath` cameras).
