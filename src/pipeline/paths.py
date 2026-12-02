"""Project-relative locations. Never hardcode OS-specific paths anywhere else."""

from __future__ import annotations

import os
from pathlib import Path

# src/pipeline/paths.py -> parents[2] is the project root (editable install / source checkout).
PROJECT_ROOT = Path(os.environ.get("FPP_HOME", Path(__file__).resolve().parents[2])).resolve()

MODELS_DIR = PROJECT_ROOT / "models"
FONTS_DIR = PROJECT_ROOT / "assets" / "fonts"

DEFAULT_MODEL_PATH = MODELS_DIR / "det_10g.onnx"
DEFAULT_FONT_PATH = FONTS_DIR / "Roboto-Bold.ttf"
