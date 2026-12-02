"""Stage 4 — resize + single encode, metadata stripped (docs/SPEC.md §3.4)."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from .config import OutputConfig
from .io_utils import save_image


def resize_to_max(img: Image.Image, max_dimension: int) -> tuple[Image.Image, float]:
    """Downscale so the longest edge <= max_dimension. Returns (image, scale)."""
    longest = max(img.width, img.height)
    if longest <= max_dimension:
        return img, 1.0
    scale = max_dimension / longest
    size = (max(1, round(img.width * scale)), max(1, round(img.height * scale)))
    return img.resize(size, Image.Resampling.LANCZOS), scale


def compress_and_save(
    img: Image.Image, out_path: Path, cfg: OutputConfig, icc_profile: bytes | None
) -> tuple[int, float, tuple[int, int]]:
    """Resize then encode once. Returns (bytes_written, scale, (w, h))."""
    resized, scale = resize_to_max(img, cfg.max_dimension)
    size = save_image(resized, out_path, cfg.format, cfg.quality, icc_profile)
    return size, scale, resized.size
