import csv
import threading

import pytest
from PIL import Image

from conftest import make_photo
from pipeline import cli
from pipeline.batch import run_batch
from pipeline.config import FaceConfig, OutputConfig, PipelineConfig
from pipeline.io_utils import check_dirs, list_images, normalize_user_path, plan_output_paths

NO_FACES = FaceConfig(enabled=False)


def read_report(path):
    with path.open(encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


# ----------------------------------------------------------------------------- io helpers


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('  "D:\\Ảnh\\Lô 1"  ', "D:\\Ảnh\\Lô 1"),
        ("'/Users/a/Ảnh'", "/Users/a/Ảnh"),
        ("file:///C:/Photos/L%C3%B4%201", "C:/Photos/Lô 1"),
        ("file:///Users/a/x", "/Users/a/x"),
    ],
)
def test_normalize_user_path(raw, expected):
    assert str(normalize_user_path(raw)) == str(type(normalize_user_path("x"))(expected))


def test_normalize_user_path_empty():
    assert normalize_user_path("   ") is None
    assert normalize_user_path('""') is None
    assert normalize_user_path(None) is None


def test_list_images_filters_and_sorts(tmp_path):
    for n in ("b.JPG", "a.heic", ".hidden.jpg", "._a.jpg", "notes.txt", "c.png"):
        (tmp_path / n).write_bytes(b"x")
    (tmp_path / "sub").mkdir()
    assert [p.name for p in list_images(tmp_path)] == ["a.heic", "b.JPG", "c.png"]


def test_plan_output_paths_resolves_collisions(tmp_path):
    files = [tmp_path / "IMG_1.heic", tmp_path / "IMG_1.jpg", tmp_path / "img_1.png"]
    outs, notes = plan_output_paths(files, tmp_path / "o", "jpeg")
    assert [p.name for p in outs] == ["IMG_1.jpg", "IMG_1_1.jpg", "img_1_2.jpg"]
    assert notes[0] == "" and notes[1].startswith("name_collision")


def test_check_dirs_refuses_dangerous_output(tmp_path):
    src = tmp_path / "in"
    src.mkdir()
    with pytest.raises(ValueError):
        check_dirs(src, src)
    with pytest.raises(ValueError):
        check_dirs(src, src / "out")
    with pytest.raises(ValueError):
        check_dirs(tmp_path / "missing", tmp_path / "o")
    check_dirs(src, tmp_path / "in_processed")


# ----------------------------------------------------------------------------- batch


def test_batch_skips_corrupt_files_and_writes_report(photo_dir):
    (photo_dir / "broken.jpg").write_bytes(b"garbage")
    cfg = PipelineConfig(faces=NO_FACES, workers=1)
    events = list(run_batch(photo_dir, cfg))
    final = events[-1]
    s = final.summary
    assert final.finished and s.total == 5 and s.done == 5
    assert s.errors == 1 and s.ok == 4
    out_dir = photo_dir.parent / f"{photo_dir.name}_processed"
    rows = read_report(out_dir / "report.csv")
    assert [r["file"] for r in rows] == ["broken.jpg", "IMG_0.jpg", "IMG_1.jpg", "IMG_2.jpg", "IMG_3.jpg"]
    assert rows[0]["status"] == "error"
    assert (out_dir / "process.log").is_file()
    for i in range(4):
        with Image.open(out_dir / f"IMG_{i}.jpg") as o:
            assert o.size == (300, 400)
    # originals untouched
    assert sorted(p.name for p in photo_dir.iterdir()) == [
        "IMG_0.jpg", "IMG_1.jpg", "IMG_2.jpg", "IMG_3.jpg", "broken.jpg"
    ]


def test_batch_contact_sheet_for_review_images(photo_dir):
    make_photo(photo_dir / "no_date.jpg", dto=None)
    cfg = PipelineConfig(faces=NO_FACES, workers=1)
    final = list(run_batch(photo_dir, cfg))[-1]
    assert final.summary.needs_review == 1
    assert len(final.summary.contact_sheets) == 1


def test_batch_multiprocess(photo_dir):
    cfg = PipelineConfig(faces=NO_FACES, workers=2)
    final = list(run_batch(photo_dir, cfg))[-1]
    assert final.summary.done == 4 and final.summary.ok == 4


def test_batch_stop_event(photo_dir):
    stop = threading.Event()
    cfg = PipelineConfig(faces=NO_FACES, workers=1)
    gen = run_batch(photo_dir, cfg, stop_event=stop)
    first = next(gen)
    assert first.result is not None
    stop.set()
    final = list(gen)[-1]
    assert final.finished and final.summary.stopped and final.summary.done == 1


def test_batch_dry_run_writes_nothing(photo_dir):
    final = list(run_batch(photo_dir, PipelineConfig(), dry_run=True))[-1]
    assert final.summary.done == 4
    assert not (photo_dir.parent / f"{photo_dir.name}_processed").exists()


def test_batch_missing_model_fails_fast(photo_dir, tmp_path):
    from pipeline.faces.detector import ModelMissingError

    cfg = PipelineConfig(faces=FaceConfig(model_path=tmp_path / "missing.onnx"))
    with pytest.raises(ModelMissingError):
        list(run_batch(photo_dir, cfg))


def test_custom_output_dir(photo_dir, tmp_path):
    out = tmp_path / "kết quả"
    cfg = PipelineConfig(faces=NO_FACES, workers=1, output=OutputConfig(output_dir=out, format="webp"))
    list(run_batch(photo_dir, cfg))
    assert len(list(out.glob("*.webp"))) == 4


# ----------------------------------------------------------------------------- CLI


def test_cli_run_and_exit_codes(photo_dir, capsys):
    code = cli.main(["run", "--input", str(photo_dir), "--no-blur", "--workers", "1", "--date", "02/12/2026"])
    assert code == 0
    out = capsys.readouterr().out
    assert "Hoàn tất" in out and "4/4" in out
    (photo_dir / "broken.jpg").write_bytes(b"x")
    assert cli.main(["run", "--input", str(photo_dir), "--no-blur", "--workers", "1"]) == 1


def test_cli_bad_arguments(photo_dir):
    assert cli.main(["run", "--input", str(photo_dir), "--threshold", "0.9"]) == 2
    assert cli.main(["run", "--input", str(photo_dir), "--date", "31/02/2026", "--no-blur"]) == 2
    assert cli.main(["run", "--input", str(photo_dir / "missing")]) == 2


def test_config_defaults_are_valid():
    PipelineConfig().validate()
