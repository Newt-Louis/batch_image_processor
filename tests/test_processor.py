from PIL import Image

from conftest import FakeDetector, make_photo, marker_corner
from pipeline import processor
from pipeline.config import FaceConfig, PipelineConfig, StampConfig


def cfg(**kw) -> PipelineConfig:
    return PipelineConfig(**kw)


def test_process_one_end_to_end(tmp_path):
    src = make_photo(tmp_path / "a.jpg", orientation=6)  # upright 400x300 landscape
    dst = tmp_path / "out" / "a.jpg"
    det = FakeDetector(boxes=[(150, 100, 210, 170)])
    r = processor.process_one(src, dst, cfg(), det)
    assert r.status == "ok", r
    assert r.exif_orientation == 6
    assert r.rotated_deg == 90
    assert r.faces_found == 1
    assert det.seen_shapes == [(300, 400, 3)]  # detection ran on the UPRIGHT landscape view
    with Image.open(dst) as o:
        assert o.size == (300, 400)  # portrait output
        assert len(o.getexif()) == 0
        assert marker_corner(o) == "bl"  # top of scene now on the left edge (CCW)
    # box mapped into the rotated frame: (x, y) -> (y, W - x), W = 400
    assert r.boxes_out == [(100, 190, 170, 250)]


def test_detect_on_upright_view_blur_on_rotated(tmp_path, monkeypatch):
    calls = {}

    def spy_blur(arr, boxes, bcfg):
        calls["shape"] = arr.shape
        calls["boxes"] = boxes

    monkeypatch.setattr(processor, "blur_faces", spy_blur)
    src = make_photo(tmp_path / "a.jpg", orientation=1)
    processor.process_one(src, tmp_path / "o.jpg", cfg(rotation="cw"), FakeDetector([(10, 20, 50, 80)]))
    assert calls["shape"] == (400, 300, 3)
    # CW: (x, y) -> (H - y, x), H = 300
    assert calls["boxes"] == [(220, 10, 280, 50)]


def test_stage_order_is_enforced(tmp_path, monkeypatch):
    order: list[str] = []
    real = {
        "force_portrait": processor.orient.force_portrait,
        "blur_faces": processor.blur_faces,
        "draw_stamp": processor.draw_stamp,
        "compress_and_save": processor.compress_and_save,
        "read_exif": processor.read_exif,
    }

    def wrap(name):
        def f(*a, **k):
            order.append(name)
            return real[name](*a, **k)

        return f

    det = FakeDetector([(100, 100, 150, 160)])
    orig_detect = det.detect

    def detect(*a, **k):
        order.append("detect")
        return orig_detect(*a, **k)

    det.detect = detect
    monkeypatch.setattr(processor.orient, "force_portrait", wrap("force_portrait"))
    for name in ("blur_faces", "draw_stamp", "compress_and_save", "read_exif"):
        monkeypatch.setattr(processor, name, wrap(name))
    processor.process_one(make_photo(tmp_path / "a.jpg"), tmp_path / "o.jpg", cfg(), det)
    assert order == ["read_exif", "force_portrait", "detect", "blur_faces", "draw_stamp", "compress_and_save"]


def test_missing_exif_date_flags_review(tmp_path):
    src = make_photo(tmp_path / "a.jpg", dto=None)
    r = processor.process_one(src, tmp_path / "o.jpg", cfg(faces=FaceConfig(enabled=False)))
    assert r.status == "needs_review"
    assert "date_fallback:file_mtime" in r.warnings


def test_custom_date_does_not_flag_missing_exif_date(tmp_path):
    src = make_photo(tmp_path / "a.jpg", dto=None)
    c = cfg(faces=FaceConfig(enabled=False), stamp=StampConfig(source="custom", custom_date="02/12/2026"))
    r = processor.process_one(src, tmp_path / "o.jpg", c)
    assert r.status == "ok", r.warnings


def test_borderline_score_flags_review(tmp_path):
    det = FakeDetector([(100, 100, 150, 160)], score=0.40)
    r = processor.process_one(make_photo(tmp_path / "a.jpg"), tmp_path / "o.jpg", cfg(), det)
    assert r.status == "needs_review" and "borderline_face_score" in r.warnings


def test_corrupt_file_becomes_error_not_exception(tmp_path):
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"not an image at all")
    r = processor.process_one(bad, tmp_path / "o.jpg", cfg(faces=FaceConfig(enabled=False)))
    assert r.status == "error" and r.error
    assert not (tmp_path / "o.jpg").exists()


def test_scan_one_dry_run(tmp_path):
    r = processor.scan_one(make_photo(tmp_path / "a.jpg", orientation=3))
    assert r.status == "ok" and r.exif_orientation == 3 and r.datetime.startswith("2026-09-21")
    assert r.out_file == ""
