"""SCRFD (InsightFace det_10g.onnx) face detector on ONNX Runtime — self-decoded, no `insightface` pip.

Pre-processing matches InsightFace: letterbox into a square det_size (pad right/bottom with 0),
RGB, (x - 127.5) / 128, NCHW float32. InsightFace receives BGR from cv2.imread and swaps to RGB
inside blobFromImage(swapRB=True); we receive RGB from Pillow and feed it as-is, so there is
no channel swap at all (no double-swap risk, no extra full-resolution copy). Outputs: 3 score maps, 3 bbox maps, 3 kps maps
(strides 8/16/32, 2 anchors per location). See docs/SPEC.md §3.2.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

PREFERRED_PROVIDERS = ("CUDAExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider")
STRIDES = (8, 16, 32)
NUM_ANCHORS = 2


class ModelMissingError(FileNotFoundError):
    pass


@dataclass(frozen=True)
class Face:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float

    @property
    def box(self) -> tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1


def select_providers(available: list[str]) -> list[str]:
    chosen = [p for p in PREFERRED_PROVIDERS if p in available]
    return chosen or ["CPUExecutionProvider"]


def nms(dets: np.ndarray, iou_threshold: float) -> np.ndarray:
    """Greedy NMS on an (N, 5) array [x1, y1, x2, y2, score]. Returns kept rows, best first."""
    if dets.size == 0:
        return dets.reshape(0, 5)
    x1, y1, x2, y2, scores = dets.T
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / np.maximum(areas[i] + areas[rest] - inter, 1e-9)
        order = rest[iou <= iou_threshold]
    return dets[keep]


def tile_windows(width: int, height: int, overlap: float = 0.2) -> list[tuple[int, int, int, int]]:
    """2x2 overlapping tiles (x0, y0, x1, y1) covering the whole image."""
    tw = min(width, int(round(width * (1 + overlap) / 2)))
    th = min(height, int(round(height * (1 + overlap) / 2)))
    xs = sorted({0, width - tw})
    ys = sorted({0, height - th})
    return [(x, y, x + tw, y + th) for y in ys for x in xs]


class ScrfdDetector:
    def __init__(
        self,
        model_path: Path,
        det_size: int = 1024,
        score_threshold: float = 0.35,
        nms_threshold: float = 0.4,
        tiling: bool = True,
        tiling_min_side: int = 2000,
        intra_op_threads: int = 0,
        providers: list[str] | None = None,
    ) -> None:
        import onnxruntime as ort

        model_path = Path(model_path)
        if not model_path.is_file():
            raise ModelMissingError(
                f"Thiếu model nhận diện khuôn mặt: {model_path}. "
                "Chạy: python scripts/download_models.py"
            )
        so = ort.SessionOptions()
        so.log_severity_level = 3
        # Do not keep a grown memory arena between images (lower steady RAM per worker).
        so.enable_cpu_mem_arena = False
        if intra_op_threads > 0:
            so.intra_op_num_threads = intra_op_threads
        chosen = providers or select_providers(ort.get_available_providers())
        self.session = ort.InferenceSession(str(model_path), sess_options=so, providers=chosen)
        self.providers_used: list[str] = list(self.session.get_providers())
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]
        if len(self.output_names) not in (6, 9):
            raise ValueError(f"Unexpected SCRFD output count: {len(self.output_names)}")
        self.det_size = int(det_size)
        self.score_threshold = float(score_threshold)
        self.nms_threshold = float(nms_threshold)
        self.tiling = tiling
        self.tiling_min_side = tiling_min_side
        self._anchor_cache: dict[tuple[int, int], np.ndarray] = {}
        log.info("SCRFD loaded with providers=%s", self.providers_used)

    # ------------------------------------------------------------------ internals

    def _anchors(self, size: int, stride: int) -> np.ndarray:
        key = (size, stride)
        if key not in self._anchor_cache:
            n = size // stride
            ys, xs = np.mgrid[:n, :n]
            centers = np.stack([xs, ys], axis=-1).reshape(-1, 2).astype(np.float32) * stride
            self._anchor_cache[key] = np.repeat(centers, NUM_ANCHORS, axis=0)
        return self._anchor_cache[key]

    def _detect_square(self, rgb: np.ndarray, threshold: float) -> np.ndarray:
        """Run one letterboxed inference. Returns (N, 5) boxes in the coordinates of `rgb`."""
        h, w = rgb.shape[:2]
        size = self.det_size
        scale = min(size / w, size / h)
        new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        resized = cv2.resize(rgb, (new_w, new_h), interpolation=interp)
        canvas = np.zeros((size, size, 3), dtype=np.float32)
        canvas[:new_h, :new_w] = resized
        blob = ((canvas - 127.5) / 128.0).transpose(2, 0, 1)[None]
        outs = self.session.run(self.output_names, {self.input_name: np.ascontiguousarray(blob)})
        fmc = len(STRIDES)
        all_boxes = []
        for idx, stride in enumerate(STRIDES):
            scores = np.asarray(outs[idx]).reshape(-1)
            dists = np.asarray(outs[idx + fmc]).reshape(-1, 4) * stride
            anchors = self._anchors(size, stride)
            if anchors.shape[0] != scores.shape[0]:
                raise ValueError("SCRFD anchor/score size mismatch — unexpected model export")
            pos = np.where(scores >= threshold)[0]
            if pos.size == 0:
                continue
            c = anchors[pos]
            d = dists[pos]
            boxes = np.stack(
                [c[:, 0] - d[:, 0], c[:, 1] - d[:, 1], c[:, 0] + d[:, 2], c[:, 1] + d[:, 3]], axis=1
            )
            all_boxes.append(np.concatenate([boxes / scale, scores[pos, None]], axis=1))
        if not all_boxes:
            return np.zeros((0, 5), dtype=np.float32)
        dets = np.concatenate(all_boxes, axis=0).astype(np.float32)
        return nms(dets, self.nms_threshold)

    # ------------------------------------------------------------------ public

    def detect(self, rgb: np.ndarray, score_threshold: float | None = None) -> list[Face]:
        """Detect faces on an upright RGB uint8 image (H, W, 3). Boxes are clamped to the image."""
        thr = self.score_threshold if score_threshold is None else float(score_threshold)
        h, w = rgb.shape[:2]
        parts = [self._detect_square(rgb, thr)]
        if self.tiling and max(h, w) > self.tiling_min_side:
            for x0, y0, x1, y1 in tile_windows(w, h):
                d = self._detect_square(rgb[y0:y1, x0:x1], thr)
                if d.size:
                    d[:, [0, 2]] += x0
                    d[:, [1, 3]] += y0
                parts.append(d)
        dets = nms(np.concatenate(parts, axis=0), self.nms_threshold)
        min_side = max(16.0, max(h, w) / 150.0)
        faces: list[Face] = []
        for x1, y1, x2, y2, s in dets:
            x1, y1 = max(0.0, float(x1)), max(0.0, float(y1))
            x2, y2 = min(float(w), float(x2)), min(float(h), float(y2))
            if x2 - x1 < min_side or y2 - y1 < min_side:
                continue
            faces.append(Face(x1, y1, x2, y2, float(s)))
        return faces
