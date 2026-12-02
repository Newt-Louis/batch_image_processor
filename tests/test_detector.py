import numpy as np
import pytest

from pipeline.faces.detector import (
    ModelMissingError,
    ScrfdDetector,
    nms,
    select_providers,
    tile_windows,
)
from pipeline.paths import DEFAULT_MODEL_PATH

needs_model = pytest.mark.skipif(
    not DEFAULT_MODEL_PATH.is_file(), reason="models/det_10g.onnx not installed"
)


def test_select_providers_keeps_priority_order():
    avail = ["CPUExecutionProvider", "CoreMLExecutionProvider", "AzureExecutionProvider"]
    assert select_providers(avail) == ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    assert select_providers([]) == ["CPUExecutionProvider"]


def test_nms_suppresses_overlaps():
    dets = np.array(
        [[0, 0, 10, 10, 0.9], [1, 1, 10, 10, 0.8], [50, 50, 60, 60, 0.7]], dtype=np.float32
    )
    kept = nms(dets, 0.4)
    assert kept[:, 4].tolist() == pytest.approx([0.9, 0.7])
    assert nms(np.zeros((0, 5), np.float32), 0.4).shape == (0, 5)


def test_tile_windows_cover_image_with_overlap():
    tiles = tile_windows(4032, 3024)
    assert len(tiles) == 4
    cover = np.zeros((3024, 4032), bool)
    for x0, y0, x1, y1 in tiles:
        cover[y0:y1, x0:x1] = True
    assert cover.all()
    assert tiles[0][2] > 4032 // 2 + 300  # real overlap


def test_missing_model_message(tmp_path):
    with pytest.raises(ModelMissingError):
        ScrfdDetector(tmp_path / "nope.onnx")


@needs_model
def test_blank_image_has_no_faces():
    det = ScrfdDetector(DEFAULT_MODEL_PATH, det_size=640, tiling=False)
    assert det.detect(np.full((480, 640, 3), 127, np.uint8)) == []
    assert "CPUExecutionProvider" in det.providers_used


@needs_model
def test_tiling_path_runs_on_large_image():
    det = ScrfdDetector(DEFAULT_MODEL_PATH, det_size=640, tiling=True, tiling_min_side=1000)
    rng = np.random.default_rng(1)
    img = rng.integers(0, 255, (1200, 1600, 3), dtype=np.uint8)
    faces = det.detect(img)
    assert all(0 <= f.x1 < f.x2 <= 1600 and 0 <= f.y1 < f.y2 <= 1200 for f in faces)
