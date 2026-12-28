"""Paths to the raw and cleaned rainfall datasets."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

UNCLEAN_DATA_PATH = PROJECT_ROOT / "unclean_data" / "rainfall.csv"
CLEAN_DATA_PATH = PROJECT_ROOT / "clean_data" / "rainfall_clean.csv"
