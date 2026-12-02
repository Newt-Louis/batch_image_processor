import numpy as np
import pytest
from PIL import Image

from conftest import save_with_exif
from pipeline.compress import resize_to_max
from pipeline.config import BlurConfig, OutputConfig, StampConfig
from pipeline.faces.blur import blur_region, expand_box, odd
from pipeline.io_utils import save_image
from pipeline.timestamp import build_lines, draw_stamp, format_stamp_date


def noisy(w=600, h=400, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (h, w, 3), dtype=np.uint8)


# ----------------------------------------------------------------------------- blur


def test_odd():
    assert [odd(x) for x in (0, 1, 2, 51, 52)] == [1, 1, 3, 51, 53]


def test_expand_box_asymmetric_and_clamped():
    cfg = BlurConfig()
    assert expand_box((100, 100, 200, 200), 1000, 1000, cfg) == (55, 48, 245, 242)
    assert expand_box((0, 0, 50, 50), 60, 60, cfg) == (0, 0, 60, 60)


@pytest.mark.parametrize("mode", ["gaussian", "pixelate"])
def test_blur_changes_face_only(mode):
    arr = noisy()
    orig = arr.copy()
    box = (250, 150, 330, 250)
    cfg = BlurConfig(mode=mode)
    blur_region(arr, box, cfg)
    x0, y0, x1, y1 = expand_box(box, 600, 400, cfg)
    center = arr[175:225, 270:310].astype(int) - orig[175:225, 270:310].astype(int)
    assert np.abs(center).mean() > 40  # strongly altered
    if mode == "gaussian":
        assert arr[175:225, 270:310].std() < 20  # detail destroyed (near-flat)
    outside = np.ones(arr.shape[:2], bool)
    outside[y0:y1, x0:x1] = False
    assert np.array_equal(arr[outside], orig[outside])


def test_blur_box_at_image_edge_does_not_crash():
    arr = noisy(100, 80)
    blur_region(arr, (90, 70, 100, 80), BlurConfig())
    blur_region(arr, (-5, -5, 3, 3), BlurConfig())


# ----------------------------------------------------------------------------- timestamp


def test_format_stamp_date():
    from datetime import date, datetime

    assert format_stamp_date(datetime(2026, 9, 21, 8, 1, 37), False) == "21/09/2026"
    assert format_stamp_date(datetime(2026, 9, 21, 8, 1, 37), True) == "21/09/2026 08:01"
    assert format_stamp_date(date(2026, 1, 2), True) == "02/01/2026"


def test_build_lines_sources():
    from datetime import datetime

    dt = datetime(2026, 9, 21, 8, 1)
    assert build_lines(StampConfig(), dt) == ["21/09/2026"]
    assert build_lines(StampConfig(source="custom", custom_date="01/12/2026"), dt) == ["01/12/2026"]
    assert build_lines(StampConfig(extra_text="Nhà máy Kon Tum"), dt) == ["Nhà máy Kon Tum", "21/09/2026"]
    assert build_lines(StampConfig(), None) == []


def test_stamp_lands_in_bottom_right_with_margin():
    img = Image.new("RGB", (1000, 1400), (0, 0, 0))
    draw_stamp(img, ["21/09/2026"], StampConfig())
    a = np.asarray(img)
    ys, xs = np.nonzero(a.max(axis=2) > 0)
    assert xs.min() > 500 and ys.min() > 1100  # bottom-right quadrant only
    assert xs.max() <= 1000 - 30 + 1 and ys.max() <= 1400 - 42 + 1  # 3% margins
    # yellow fill present
    yellow = (a[..., 0] > 200) & (a[..., 1] > 180) & (a[..., 2] < 80)
    assert yellow.sum() > 100


def test_vietnamese_text_renders_real_glyphs():
    from pipeline.paths import DEFAULT_FONT_PATH
    from pipeline.timestamp import load_font

    font = load_font(str(DEFAULT_FONT_PATH), 40)
    # Missing glyphs fall back to the same .notdef box; real glyphs differ from each other.
    masks = {ch: bytes(font.getmask(ch)) for ch in "ĐệữƯ"}
    assert len(set(masks.values())) == 4


# ----------------------------------------------------------------------------- compress


def test_resize_to_max():
    img = Image.new("RGB", (4032, 3024))
    out, scale = resize_to_max(img, 1920)
    assert out.size == (1920, 1440) and scale == pytest.approx(1920 / 4032)
    small = Image.new("RGB", (800, 600))
    assert resize_to_max(small, 1920) == (small, 1.0)


@pytest.mark.parametrize("fmt", ["jpeg", "webp"])
def test_saved_output_has_no_exif(tmp_path, fmt):
    src = save_with_exif(
        Image.new("RGB", (64, 48), (10, 200, 10)),
        tmp_path / "in.jpg",
        orientation=6,
        dto="2026:09:21 08:01:37",
        gps=True,
    )
    with Image.open(src) as im:
        im.load()
        assert im.getexif().get(0x0112) == 6
        out = tmp_path / ("o.jpg" if fmt == "jpeg" else "o.webp")
        size = save_image(im.convert("RGB"), out, fmt, OutputConfig().quality, None)
    assert size == out.stat().st_size > 0
    with Image.open(out) as o:
        assert len(o.getexif()) == 0
        assert "exif" not in o.info
    assert not list(tmp_path.glob("*.part"))
