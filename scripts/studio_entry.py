"""PyInstaller entry point for the standalone rF2camtool Camera Studio."""

from rf2camtool.cam_viewer import main

if __name__ == "__main__":
    raise SystemExit(main())
