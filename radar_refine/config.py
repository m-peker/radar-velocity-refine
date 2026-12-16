"""Paths and sensor lists. Override with environment variables."""
import os
from pathlib import Path

NUSC_ROOT = os.environ.get("NUSC_ROOT", "data/nuscenes")
NUSC_VERSION = os.environ.get("NUSC_VERSION", "v1.0-trainval")
TS_ROOT = os.environ.get("TS_ROOT", "data/man-truckscenes")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", PROJECT_ROOT / "outputs"))

RADARS = ["RADAR_FRONT", "RADAR_FRONT_LEFT", "RADAR_FRONT_RIGHT",
          "RADAR_BACK_LEFT", "RADAR_BACK_RIGHT"]
