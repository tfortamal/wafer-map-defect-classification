"""Paths and settings in one place."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# The raw WM-811K file (LSWMD.pkl, 2 GB). Set WM811K_PATH to use another location.
DATA_FILE = Path(os.environ.get(
    "WM811K_PATH",
    "/Volumes/Tamal-T7/Portfolio-Projects/datasets/wm811k/LSWMD.pkl"))

CACHE = ROOT / "data" / "wafers_48.npz"   # prepared maps, features and splits
REPORT_DIR = ROOT / "report"
MODEL_DIR = ROOT / "data" / "models"

SIZE = 48     # every wafer map is resized to SIZE x SIZE
SEED = 7

# The 9 labels in WM-811K, in a fixed order.
CLASSES = ["none", "Center", "Donut", "Edge-Loc", "Edge-Ring",
           "Loc", "Near-full", "Random", "Scratch"]
