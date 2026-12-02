"""Stage 1 — orientation: EXIF normalization + uniform portrait (docs/SPEC.md §3.1)."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps

HIGH_BIT_MODES = {"I", "I;16", "I;16B", "I;16L", "I;16N", "F"}

# rotated_deg convention: +90 = image turned 90° counter-clockwise, -90 = 90° clockwise, 0 = untouched.


def normalize_upright(img: Image.Image) -> Image.Image:
    """Bake EXIF orientation into pixels (ceiling up) and return an RGB image.

    Trust EXIF per the standard — never skip it based on pixel aspect (KNOWLEDGE_BASE §2.3).
    """
    upright = ImageOps.exif_transpose(img)
    if upright is None:  # pragma: no cover - only when in_place=True
        upright = img
    if upright.mode in HIGH_BIT_MODES:
        # Pillow clips >255 when converting 16/32-bit grey to RGB -> scale to 8 bits ourselves.
        arr = np.asarray(upright, dtype=np.float64)
        peak = 65535.0 if arr.max(initial=0) > 255 else 255.0
        upright = Image.fromarray(np.clip(arr * (255.0 / peak) + 0.5, 0, 255).astype(np.uint8), "L")
    if upright.mode != "RGB":
        upright = upright.convert("RGB")
    return upright


def force_portrait(img: Image.Image, rotation: str) -> tuple[Image.Image, int]:
    """Rotate every landscape image the same fixed way. Lossless transpose, no interpolation."""
    if rotation == "keep" or img.width <= img.height:
        return img, 0
    if rotation == "ccw":
        return img.transpose(Image.Transpose.ROTATE_90), 90
    if rotation == "cw":
        return img.transpose(Image.Transpose.ROTATE_270), -90
    raise ValueError(f"Unknown rotation: {rotation}")


def map_box_to_rotated(
    box: tuple[float, float, float, float], rotated_deg: int, upright_w: int, upright_h: int
) -> tuple[float, float, float, float]:
    """Map an (x1, y1, x2, y2) box from the upright view into the rotated output frame.

    Continuous coordinates. Upright frame is W x H.
      CCW (+90): (x, y) -> (y, W - x)     output frame is H x W
      CW  (-90): (x, y) -> (H - y, x)
    """
    x1, y1, x2, y2 = box
    if rotated_deg == 0:
        return box
    if rotated_deg == 90:
        pts = [(y, upright_w - x) for x, y in ((x1, y1), (x2, y2))]
    elif rotated_deg == -90:
        pts = [(upright_h - y, x) for x, y in ((x1, y1), (x2, y2))]
    else:
        raise ValueError(f"Unsupported rotation: {rotated_deg}")
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return (min(xs), min(ys), max(xs), max(ys))
