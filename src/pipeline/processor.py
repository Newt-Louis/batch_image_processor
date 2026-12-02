"""The ONLY place that chains the pipeline stages, in the mandatory order (docs/SPEC.md §2).

    0 Read (EXIF first) -> 1 Orient -> 2 Faces -> 3 Timestamp -> 4 Compress

Detection in stage 2 runs on the upright view produced by stage 1a (before the uniform-portrait
turn) because detectors miss faces lying sideways; boxes are mapped into the rotated frame and
blurring happens on the rotated image (DECISIONS D1).
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from . import orient
from .compress import compress_and_save
from .config import PipelineConfig
from .faces.blur import blur_faces
from .io_utils import read_exif, resolve_capture_datetime
from .timestamp import build_lines, draw_stamp

REVIEW_SCORE_MARGIN = 0.10


@dataclass
class ImageResult:
    file: str
    status: str = "ok"  # ok | needs_review | error | skipped
    exif_orientation: int | None = None
    rotated_deg: int = 0
    faces_found: int = 0
    min_face_score: float | None = None
    datetime_source: str = ""
    datetime: str = ""
    out_file: str = ""
    out_bytes: int = 0
    elapsed_ms: int = 0
    warnings: list[str] = field(default_factory=list)
    error: str = ""
    # Face boxes in OUTPUT pixel coordinates (for the QA contact sheet).
    boxes_out: list[tuple[int, int, int, int]] = field(default_factory=list)
    timings_ms: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class _Timer:
    def __init__(self) -> None:
        self.timings: dict[str, int] = {}
        self._t = time.perf_counter()

    def lap(self, name: str) -> None:
        now = time.perf_counter()
        self.timings[name] = self.timings.get(name, 0) + int((now - self._t) * 1000)
        self._t = now


def scan_one(src: Path) -> ImageResult:
    """Dry-run: read EXIF only, no pixel decoding, nothing written."""
    res = ImageResult(file=src.name)
    t0 = time.perf_counter()
    try:
        with Image.open(src) as im:
            info = read_exif(im)
        res.exif_orientation = info.orientation
        dt, source = resolve_capture_datetime(info, src)
        res.datetime_source = source
        res.datetime = dt.isoformat(sep=" ") if dt else ""
        _exif_warnings(res, info.orientation, source)
        res.status = "needs_review" if res.warnings else "ok"
    except Exception as exc:  # corrupt / not an image
        res.status = "error"
        res.error = f"{type(exc).__name__}: {exc}"
    res.elapsed_ms = int((time.perf_counter() - t0) * 1000)
    return res


def _exif_warnings(
    res: ImageResult, orientation: int | None, dt_source: str, check_date: bool = True
) -> None:
    if orientation is None:
        res.warnings.append("no_exif_orientation")
    if check_date and dt_source != "exif_original":
        res.warnings.append(f"date_fallback:{dt_source}")


def process_one(src: Path, dst: Path, cfg: PipelineConfig, detector=None) -> ImageResult:
    """Process a single image end to end. Never raises: failures become status='error'."""
    res = ImageResult(file=src.name)
    timer = _Timer()
    t0 = time.perf_counter()
    try:
        # ---- Stage 0: read. EXIF date/orientation BEFORE exif_transpose strips them.
        with Image.open(src) as im:
            im.load()
            info = read_exif(im)
            icc = im.info.get("icc_profile")
            # ---- Stage 1a: EXIF normalization -> upright RGB copy (file handle released after).
            upright = orient.normalize_upright(im)
        timer.lap("read_orient")
        res.exif_orientation = info.orientation
        capture, dt_source = resolve_capture_datetime(info, src)
        res.datetime_source = dt_source
        res.datetime = capture.isoformat(sep=" ") if capture else ""
        uses_exif_date = cfg.stamp.enabled and cfg.stamp.source == "auto"
        _exif_warnings(res, info.orientation, dt_source, check_date=uses_exif_date)

        # ---- Stage 1b: uniform portrait.
        uw, uh = upright.size
        oriented, rotated = orient.force_portrait(upright, cfg.rotation)
        res.rotated_deg = rotated

        # ---- Stage 2: faces (detect on upright view, blur on oriented image).
        boxes: list[tuple[float, float, float, float]] = []
        if cfg.faces.enabled:
            if detector is None:
                raise RuntimeError("Face detection enabled but no detector loaded")
            rgb = np.asarray(upright)  # SCRFD consumes RGB directly (see faces/detector.py)
            faces = detector.detect(rgb, cfg.faces.score_threshold)
            del rgb
            timer.lap("detect")
            boxes = [orient.map_box_to_rotated(f.box, rotated, uw, uh) for f in faces]
            res.faces_found = len(faces)
            if faces:
                res.min_face_score = round(min(f.score for f in faces), 4)
                if res.min_face_score < cfg.faces.score_threshold + REVIEW_SCORE_MARGIN:
                    res.warnings.append("borderline_face_score")
        del upright
        if boxes:
            arr = np.array(oriented)  # writable copy
            del oriented
            blur_faces(arr, boxes, cfg.blur)
            oriented = Image.fromarray(arr)
            del arr
            timer.lap("blur")

        # ---- Stage 3: timestamp on the final (rotated + blurred) frame.
        if cfg.stamp.enabled:
            lines = build_lines(cfg.stamp, capture)
            if lines:
                draw_stamp(oriented, lines, cfg.stamp)
            else:
                res.warnings.append("no_date_to_stamp")
            timer.lap("stamp")

        # ---- Stage 4: resize + single encode, no EXIF/GPS/thumbnail.
        size, scale, _ = compress_and_save(oriented, dst, cfg.output, icc)
        timer.lap("encode")
        res.out_file = dst.name
        res.out_bytes = size
        res.boxes_out = [
            (int(x1 * scale), int(y1 * scale), int(round(x2 * scale)), int(round(y2 * scale)))
            for x1, y1, x2, y2 in boxes
        ]
        res.status = "needs_review" if res.warnings else "ok"
    except Exception as exc:
        res.status = "error"
        res.error = f"{type(exc).__name__}: {exc}"
    res.timings_ms = timer.timings
    res.elapsed_ms = int((time.perf_counter() - t0) * 1000)
    return res
