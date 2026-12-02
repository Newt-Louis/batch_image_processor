"""Synthetic fixtures only — no real (NDA) photos are ever used in tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import ExifTags, Image, ImageDraw

MARKER = (255, 0, 0)

# For EXIF orientation o, the transpose that turns the *upright* scene into the raw sensor pixels
# (the inverse of what a viewer applies).
RAW_FROM_UPRIGHT = {
    1: None,
    3: Image.Transpose.ROTATE_180,
    6: Image.Transpose.ROTATE_90,  # viewer rotates raw 90° CW -> raw is upright turned CCW
    8: Image.Transpose.ROTATE_270,
}


def make_scene(w: int = 400, h: int = 300) -> Image.Image:
    """Upright landscape scene: grey background, red marker in the top-left corner."""
    img = Image.new("RGB", (w, h), (128, 128, 128))
    d = ImageDraw.Draw(img)
    d.rectangle((0, 0, w // 5, h // 5), fill=MARKER)
    return img


def save_with_exif(
    img: Image.Image,
    path: Path,
    orientation: int | None = None,
    dto: str | None = None,
    dt_ifd0: str | None = None,
    gps: bool = False,
) -> Path:
    exif = Image.Exif()
    if orientation is not None:
        exif[0x0112] = orientation
    if dt_ifd0 is not None:
        exif[0x0132] = dt_ifd0
    if dto is not None:
        exif.get_ifd(ExifTags.IFD.Exif)[0x9003] = dto
    if gps:
        exif.get_ifd(ExifTags.IFD.GPSInfo)[2] = (10.0, 20.0, 30.0)
    img.save(path, format="JPEG", quality=95, exif=exif.tobytes())
    return path


def make_photo(path: Path, orientation: int = 1, dto: str | None = "2026:09:21 08:01:37", **kw) -> Path:
    raw = make_scene()
    t = RAW_FROM_UPRIGHT[orientation]
    if t is not None:
        raw = raw.transpose(t)
    return save_with_exif(raw, path, orientation=orientation, dto=dto, **kw)


def marker_corner(img: Image.Image) -> str:
    """Which corner holds the red marker: 'tl', 'tr', 'bl', 'br' or '?'."""
    w, h = img.size
    rgb = img.convert("RGB")
    pts = {"tl": (2, 2), "tr": (w - 3, 2), "bl": (2, h - 3), "br": (w - 3, h - 3)}
    for name, xy in pts.items():
        r, g, b = rgb.getpixel(xy)
        if r > 200 and g < 60 and b < 60:
            return name
    return "?"


class FakeDetector:
    """Returns fixed boxes (in upright coordinates) and records the image it saw."""

    def __init__(self, boxes=None, score: float = 0.9):
        from pipeline.faces.detector import Face

        self.faces = [Face(*b, score) for b in (boxes or [])]
        self.seen_shapes: list[tuple[int, ...]] = []
        self.providers_used = ["Fake"]

    def detect(self, rgb, score_threshold=None):
        self.seen_shapes.append(rgb.shape)
        return list(self.faces)


@pytest.fixture
def photo_dir(tmp_path: Path) -> Path:
    d = tmp_path / "Lô ảnh Kon Tum"  # Vietnamese + space on purpose
    d.mkdir()
    for i, o in enumerate((1, 3, 6, 8)):
        make_photo(d / f"IMG_{i}.jpg", orientation=o)
    return d
