"""Regression tests for the qa-auditor findings (02/12/2026)."""

import threading
import time

import numpy as np
import pytest
from PIL import Image, ImageCms

from conftest import make_photo
from pipeline import orient, processor
from pipeline.batch import run_batch
from pipeline.config import FaceConfig, OutputConfig, PipelineConfig
from pipeline.io_utils import OUTPUT_MARKER, check_dirs, rgb_icc_profile, save_image

NO_FACES = FaceConfig(enabled=False)


def test_jpeg_comment_is_not_carried_to_output(tmp_path):
    src = tmp_path / "c.jpg"
    Image.new("RGB", (64, 48), (50, 60, 70)).save(src, comment=b"SECRET-FACTORY-NOTE")
    for rotation in ("ccw", "keep"):
        dst = tmp_path / f"o_{rotation}.jpg"
        r = processor.process_one(src, dst, PipelineConfig(rotation=rotation, faces=NO_FACES))
        assert r.status != "error", r.error
        assert b"SECRET-FACTORY-NOTE" not in dst.read_bytes()
        with Image.open(dst) as o:
            assert "comment" not in o.info


def test_only_rgb_icc_profiles_are_kept(tmp_path):
    srgb = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    assert rgb_icc_profile(srgb) == srgb
    fake_cmyk = srgb[:16] + b"CMYK" + srgb[20:]
    assert rgb_icc_profile(fake_cmyk) is None
    assert rgb_icc_profile(None) is None
    out = tmp_path / "o.jpg"
    save_image(Image.new("RGB", (8, 8)), out, "jpeg", 80, fake_cmyk)
    with Image.open(out) as o:
        assert "icc_profile" not in o.info


def test_cmyk_jpeg_input_is_processed(tmp_path):
    src = tmp_path / "cmyk.jpg"
    Image.new("CMYK", (80, 60), (0, 255, 255, 0)).save(src)  # red-ish
    r = processor.process_one(src, tmp_path / "o.jpg", PipelineConfig(rotation="keep", faces=NO_FACES))
    assert r.status != "error", r.error


@pytest.mark.parametrize("mode", ["I;16", "I"])
def test_16bit_grey_png_is_scaled_not_clipped(tmp_path, mode):
    arr = np.full((40, 60), 32768, dtype=np.uint16 if mode == "I;16" else np.int32)
    img = Image.fromarray(arr)
    assert img.mode == mode
    up = orient.normalize_upright(img)
    r, g, b = up.getpixel((10, 10))
    assert 120 <= r <= 135 and r == g == b


def test_refuses_foreign_output_folder_with_images(tmp_path, photo_dir):
    foreign = tmp_path / "other_originals"
    foreign.mkdir()
    make_photo(foreign / "IMG_0.jpg")
    with pytest.raises(ValueError, match="không do công cụ này tạo"):
        check_dirs(photo_dir, foreign)
    (foreign / OUTPUT_MARKER).write_text("x")
    check_dirs(photo_dir, foreign)  # our own previous output: allowed


def test_rerun_into_same_output_is_allowed(photo_dir):
    cfg = PipelineConfig(faces=NO_FACES, workers=1)
    list(run_batch(photo_dir, cfg))
    final = list(run_batch(photo_dir, cfg))[-1]
    assert final.summary.ok == 4


def test_case_variant_of_input_is_rejected(photo_dir, monkeypatch):
    import pipeline.io_utils as iu

    monkeypatch.setattr(iu, "CASE_INSENSITIVE_FS", True)
    upper = photo_dir.parent / photo_dir.name.upper()
    with pytest.raises(ValueError):
        check_dirs(photo_dir, upper)
    with pytest.raises(ValueError):
        check_dirs(photo_dir, upper / "out")


def test_corrupt_model_fails_before_spawning(photo_dir, tmp_path):
    bad = tmp_path / "det_10g.onnx"
    bad.write_bytes(b"not an onnx model")
    cfg = PipelineConfig(faces=FaceConfig(model_path=bad), workers=2)
    with pytest.raises(ValueError, match="Không nạp được model"):
        list(run_batch(photo_dir, cfg))


def test_pause_works_in_dry_run(photo_dir):
    pause, stop = threading.Event(), threading.Event()
    gen = run_batch(photo_dir, PipelineConfig(), dry_run=True, pause_event=pause, stop_event=stop)
    next(gen)
    pause.set()
    holder = {}

    def consume():
        holder["ev"] = next(gen)

    t = threading.Thread(target=consume)
    t.start()
    time.sleep(0.4)
    assert "ev" not in holder  # blocked while paused
    pause.clear()
    t.join(timeout=5)
    assert holder["ev"].index == 2
    list(gen)


def test_output_dir_gets_marker(photo_dir, tmp_path):
    out = tmp_path / "out"
    list(run_batch(photo_dir, PipelineConfig(faces=NO_FACES, workers=1, output=OutputConfig(output_dir=out))))
    assert (out / OUTPUT_MARKER).is_file()


