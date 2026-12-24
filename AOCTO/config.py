"""User-supplied AOCTO paths. Set input paths to Path objects before running."""
from pathlib import Path

VERTICAL_MODEL_PATH = None
INCLINED_MODEL_PATH = None
PREFIX_STATES_PATH = None
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
