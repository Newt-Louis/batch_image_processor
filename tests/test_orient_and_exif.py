from datetime import datetime

import pytest
from PIL import Image

from conftest import make_photo, make_scene, marker_corner, save_with_exif
from pipeline import orient
from pipeline.io_utils import parse_exif_datetime, read_exif, resolve_capture_datetime


@pytest.mark.parametrize("orientation", [1, 3, 6, 8])
def test_exif_transpose_gives_upright_landscape(tmp_path, orientation):
    p = make_photo(tmp_path / "a.jpg", orientation=orientation)
    with Image.open(p) as im:
        info = read_exif(im)
        up = orient.normalize_upright(im)
    assert info.orientation == orientation
    assert up.mode == "RGB"
    assert up.size == (400, 300)
    assert marker_corner(up) == "tl"


@pytest.mark.parametrize(
    ("rotation", "expected_corner", "deg"), [("ccw", "bl", 90), ("cw", "tr", -90), ("keep", "tl", 0)]
)
def test_force_portrait_is_uniform(rotation, expected_corner, deg):
    out, rotated = orient.force_portrait(make_scene(), rotation)
    assert rotated == deg
    if rotation == "keep":
        assert out.size == (400, 300)
    else:
        assert out.size == (300, 400)
    assert marker_corner(out) == expected_corner


def test_portrait_input_is_never_rotated():
    img = make_scene(300, 400)
    out, rotated = orient.force_portrait(img, "ccw")
    assert rotated == 0 and out is img


@pytest.mark.parametrize("rotation", ["ccw", "cw"])
def test_box_mapping_matches_real_transpose(rotation):
    w, h = 400, 300
    img = Image.new("L", (w, h), 0)
    box = (50, 40, 120, 100)  # x1, y1, x2, y2
    img.paste(255, box)
    rot, deg = orient.force_portrait(img, rotation)
    mx1, my1, mx2, my2 = orient.map_box_to_rotated(box, deg, w, h)
    assert rot.getbbox() == (int(mx1), int(my1), int(mx2), int(my2))


def test_exif_date_read_before_transpose(tmp_path):
    p = make_photo(tmp_path / "a.jpg", orientation=6, dto="2026:09:21 08:01:37")
    with Image.open(p) as im:
        info = read_exif(im)
        up = orient.normalize_upright(im)
    assert info.datetime_original == datetime(2026, 9, 21, 8, 1, 37)
    # exif_transpose removes the orientation tag from the transposed copy
    assert up.getexif().get(0x0112) in (None, 1)


def test_date_fallback_order(tmp_path):
    p1 = save_with_exif(make_scene(), tmp_path / "ifd0.jpg", orientation=1, dt_ifd0="2025:01:02 03:04:05")
    with Image.open(p1) as im:
        dt, src = resolve_capture_datetime(read_exif(im), p1)
    assert (dt, src) == (datetime(2025, 1, 2, 3, 4, 5), "exif_datetime")

    p2 = save_with_exif(make_scene(), tmp_path / "none.jpg", orientation=None)
    with Image.open(p2) as im:
        info = read_exif(im)
        dt, src = resolve_capture_datetime(info, p2)
    assert info.orientation is None
    assert src == "file_mtime" and dt is not None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("2026:09:21 08:01:37", datetime(2026, 9, 21, 8, 1, 37)),
        (b"2026:09:21 08:01:37\x00", datetime(2026, 9, 21, 8, 1, 37)),
        ("2026-09-21 08:01:37", datetime(2026, 9, 21, 8, 1, 37)),
        ("0000:00:00 00:00:00", None),
        ("", None),
        (None, None),
        ("garbage", None),
    ],
)
def test_parse_exif_datetime(raw, expected):
    assert parse_exif_datetime(raw) == expected


def test_heic_orientation_and_date(tmp_path):
    pillow_heif = pytest.importorskip("pillow_heif")
    raw = make_scene().transpose(Image.Transpose.ROTATE_90)  # sensor pixels for orientation 6
    exif = Image.Exif()
    exif[0x0112] = 6
    exif.get_ifd(0x8769)[0x9003] = "2026:09:21 09:00:00"
    p = tmp_path / "x.heic"
    try:
        heif = pillow_heif.from_pillow(raw)
        heif.save(p, exif=exif.tobytes(), quality=95)
    except Exception as exc:  # encoder not available on this platform build
        pytest.skip(f"HEIC encoder unavailable: {exc}")
    with Image.open(p) as im:
        info = read_exif(im)
        up = orient.normalize_upright(im)
    assert info.datetime_original == datetime(2026, 9, 21, 9, 0, 0)
    assert up.size == (400, 300)
    assert marker_corner(up) == "tl"
