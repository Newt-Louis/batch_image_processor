"""Batch runner shared by the Gradio UI and the CLI (docs/SPEC.md §3.6).

- Generator API: yields a ProgressEvent after every image.
- One ONNX session per worker process (loaded once in the initializer).
- Sliding window of in-flight jobs (= workers) keeps RAM bounded; workers get paths, return small dicts.
- A failing image never stops the batch.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import os
import threading
import time
from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from pathlib import Path

from .config import PipelineConfig
from .io_utils import (
    check_dirs,
    default_output_dir,
    list_images,
    mark_output_dir,
    plan_output_paths,
)
from .processor import ImageResult, process_one, scan_one
from .report import build_contact_sheets, write_report_csv

log = logging.getLogger(__name__)


@dataclass
class BatchSummary:
    input_dir: str = ""
    output_dir: str = ""
    total: int = 0
    done: int = 0
    ok: int = 0
    needs_review: int = 0
    errors: int = 0
    faces: int = 0
    stopped: bool = False
    dry_run: bool = False
    elapsed_s: float = 0.0
    providers: list[str] = field(default_factory=list)
    stage_ms_avg: dict[str, float] = field(default_factory=dict)
    report_csv: str = ""
    contact_sheets: list[str] = field(default_factory=list)

    @property
    def sec_per_image(self) -> float:
        return self.elapsed_s / self.done if self.done else 0.0

    def add(self, r: ImageResult) -> None:
        self.done += 1
        self.faces += r.faces_found
        if r.status == "error":
            self.errors += 1
        elif r.status == "needs_review":
            self.needs_review += 1
        else:
            self.ok += 1


@dataclass
class ProgressEvent:
    index: int
    total: int
    result: ImageResult | None
    summary: BatchSummary
    finished: bool = False
    message: str = ""


# --------------------------------------------------------------------------- worker side

_WORKER_DETECTOR = None


def _make_detector(cfg: PipelineConfig, intra_threads: int):
    from .faces.detector import ScrfdDetector

    f = cfg.faces
    return ScrfdDetector(
        f.model_path,
        det_size=f.det_size,
        score_threshold=f.score_threshold,
        nms_threshold=f.nms_threshold,
        tiling=f.tiling,
        tiling_min_side=f.tiling_min_side,
        intra_op_threads=intra_threads,
    )


def _init_worker(cfg: PipelineConfig, intra_threads: int) -> None:
    global _WORKER_DETECTOR
    import cv2

    cv2.setNumThreads(1)
    _WORKER_DETECTOR = _make_detector(cfg, intra_threads) if cfg.faces.enabled else None


def _worker_process(src: str, dst: str, cfg: PipelineConfig) -> ImageResult:
    return process_one(Path(src), Path(dst), cfg, _WORKER_DETECTOR)


# --------------------------------------------------------------------------- orchestration


def _setup_file_log(output_dir: Path) -> logging.Handler:
    output_dir.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(output_dir / "process.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.getLogger("pipeline").addHandler(handler)
    logging.getLogger("pipeline").setLevel(logging.INFO)
    return handler


def _log_result(r: ImageResult) -> None:
    # Names, numbers and timings only — never pixel data.
    log.info(
        "%s status=%s faces=%d rot=%d ms=%d timings=%s warn=%s err=%s",
        r.file, r.status, r.faces_found, r.rotated_deg, r.elapsed_ms,
        r.timings_ms, ",".join(r.warnings), r.error,
    )


def run_batch(
    input_dir: Path,
    cfg: PipelineConfig,
    *,
    dry_run: bool = False,
    stop_event: threading.Event | None = None,
    pause_event: threading.Event | None = None,
) -> Iterator[ProgressEvent]:
    cfg.validate()
    input_dir = Path(input_dir)
    output_dir = Path(cfg.output.output_dir) if cfg.output.output_dir else default_output_dir(input_dir)
    check_dirs(input_dir, output_dir)
    stop_event = stop_event or threading.Event()
    pause_event = pause_event or threading.Event()

    files = list_images(input_dir)
    summary = BatchSummary(
        input_dir=str(input_dir), output_dir=str(output_dir), total=len(files), dry_run=dry_run
    )
    t0 = time.perf_counter()
    results: list[ImageResult] = []

    if dry_run:
        for i, f in enumerate(files, 1):
            while pause_event.is_set() and not stop_event.is_set():
                time.sleep(0.1)
            if stop_event.is_set():
                summary.stopped = True
                break
            r = scan_one(f)
            results.append(r)
            summary.add(r)
            summary.elapsed_s = time.perf_counter() - t0
            yield ProgressEvent(i, len(files), r, summary)
        yield ProgressEvent(summary.done, len(files), None, summary, finished=True,
                            message="Quét thử xong (không ghi ảnh).")
        return

    if not files:
        yield ProgressEvent(0, 0, None, summary, finished=True, message="Không có ảnh nào để xử lý.")
        return

    # Fail fast (before spawning workers) if the model is missing.
    if cfg.faces.enabled and not Path(cfg.faces.model_path).is_file():
        from .faces.detector import ModelMissingError

        raise ModelMissingError(
            f"Thiếu model: {cfg.faces.model_path}. Chạy: python scripts/download_models.py"
        )

    workers = min(cfg.effective_workers, len(files))
    intra = max(1, (os.cpu_count() or 2) // workers)
    detector = None
    if cfg.faces.enabled:
        # Load once here: validates a corrupt model before any worker is spawned, and is reused
        # directly when running single-process. Raises a clear error otherwise.
        try:
            detector = _make_detector(cfg, intra)
        except Exception as exc:
            from .faces.detector import ModelMissingError

            if isinstance(exc, ModelMissingError):
                raise
            raise ValueError(
                f"Không nạp được model {cfg.faces.model_path.name} ({exc}). "
                "Chạy lại: python scripts/download_models.py"
            ) from exc
        summary.providers = detector.providers_used
        if workers > 1:
            detector = None  # workers load their own session

    outs, notes = plan_output_paths(files, output_dir, cfg.output.format)
    mark_output_dir(output_dir)
    handler = _setup_file_log(output_dir)
    log.info("Batch start: %d images, workers=%d, intra_threads=%d, cfg=%s", len(files), workers, intra, cfg)

    def finish(r: ImageResult, note: str) -> ImageResult:
        if note:
            r.warnings.append(note)
            if r.status == "ok":
                r.status = "needs_review"
        results.append(r)
        summary.add(r)
        summary.elapsed_s = time.perf_counter() - t0
        _log_result(r)
        return r

    try:
        if workers <= 1:
            for i, (src, dst, note) in enumerate(zip(files, outs, notes, strict=True), 1):
                while pause_event.is_set() and not stop_event.is_set():
                    time.sleep(0.1)
                if stop_event.is_set():
                    summary.stopped = True
                    break
                r = finish(process_one(src, dst, cfg, detector), note)
                yield ProgressEvent(i, len(files), r, summary)
        else:
            ctx = mp.get_context("spawn")  # same behaviour on Windows and macOS
            with ProcessPoolExecutor(
                max_workers=workers, mp_context=ctx, initializer=_init_worker, initargs=(cfg, intra)
            ) as pool:
                pending: dict[Future, tuple[str, str]] = {}
                queue = list(zip(files, outs, notes, strict=True))
                pos = 0
                broken = False
                while pos < len(queue) or pending:
                    while (
                        not broken
                        and pos < len(queue)
                        and len(pending) < workers
                        and not stop_event.is_set()
                        and not pause_event.is_set()
                    ):
                        src, dst, note = queue[pos]
                        try:
                            fut = pool.submit(_worker_process, str(src), str(dst), cfg)
                        except BrokenProcessPool:
                            broken = True
                            break
                        pending[fut] = (src.name, note)
                        pos += 1
                    if pending:
                        done, _ = wait(list(pending), timeout=0.2, return_when=FIRST_COMPLETED)
                        for fut in done:
                            name, note = pending.pop(fut)
                            try:
                                r = fut.result()
                            except BrokenProcessPool as exc:
                                broken = True
                                r = ImageResult(file=name, status="error", error=f"Worker crashed: {exc}")
                            except Exception as exc:
                                r = ImageResult(file=name, status="error", error=f"{type(exc).__name__}: {exc}")
                            r = finish(r, note)
                            yield ProgressEvent(summary.done, len(files), r, summary)
                    if pending:
                        continue
                    if broken:
                        # A worker died (out of memory, native crash...). Report every remaining
                        # image as an error instead of aborting the whole batch silently.
                        for src, _dst, note in queue[pos:]:
                            r = finish(
                                ImageResult(file=src.name, status="error", error="Worker process crashed"),
                                note,
                            )
                            yield ProgressEvent(summary.done, len(files), r, summary)
                        pos = len(queue)
                        break
                    if stop_event.is_set():
                        summary.stopped = pos < len(queue)
                        break
                    if pos < len(queue):
                        time.sleep(0.1)  # paused
    finally:
        summary.elapsed_s = time.perf_counter() - t0
        try:
            summary.report_csv = str(write_report_csv(results, output_dir / "report.csv"))
            summary.contact_sheets = [str(p) for p in build_contact_sheets(output_dir, results)]
        except Exception as exc:
            log.error("Report generation failed: %s", exc)
        stage_tot: dict[str, int] = {}
        for r in results:
            for k, v in r.timings_ms.items():
                stage_tot[k] = stage_tot.get(k, 0) + v
        n = max(1, len(results))
        summary.stage_ms_avg = {k: round(v / n, 1) for k, v in stage_tot.items()}
        log.info(
            "Batch end: done=%d ok=%d review=%d errors=%d faces=%d %.2fs/img stages=%s stopped=%s",
            summary.done, summary.ok, summary.needs_review, summary.errors, summary.faces,
            summary.sec_per_image, summary.stage_ms_avg, summary.stopped,
        )
        logging.getLogger("pipeline").removeHandler(handler)
        handler.close()

    msg = "Đã dừng theo yêu cầu." if summary.stopped else "Hoàn tất."
    yield ProgressEvent(summary.done, len(files), None, summary, finished=True, message=msg)
