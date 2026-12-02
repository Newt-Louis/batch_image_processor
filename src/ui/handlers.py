"""Gradio callbacks. UI-agnostic logic lives in `pipeline`; this module only adapts it."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from collections import deque
from pathlib import Path

from PIL import Image

from pipeline.batch import BatchSummary, run_batch
from pipeline.config import (
    BlurConfig,
    FaceConfig,
    OutputConfig,
    PipelineConfig,
    StampConfig,
)
from pipeline.faces.detector import ModelMissingError
from pipeline.io_utils import default_output_dir, normalize_user_path

from .folder_picker import pick_folder

COLORS = {"Vàng": "#FFD400", "Trắng": "#FFFFFF"}
MAX_GALLERY = 60
LOG_LINES = 400


class RunState:
    """Single local user -> one shared run state is enough."""

    def __init__(self) -> None:
        self.stop = threading.Event()
        self.pause = threading.Event()
        self.running = False
        self.last_output: Path | None = None


STATE = RunState()


# ----------------------------------------------------------------------------- small callbacks


def browse_input(current: str) -> tuple[str, str]:
    cur = normalize_user_path(current)
    chosen = pick_folder(str(cur) if cur and cur.is_dir() else None)
    if not chosen:
        return current, suggest_output(current)
    return chosen, suggest_output(chosen)


def browse_output(current: str) -> str:
    cur = normalize_user_path(current)
    chosen = pick_folder(str(cur.parent) if cur else None, prompt="Chọn thư mục lưu kết quả")
    return chosen or current


def suggest_output(input_text: str) -> str:
    p = normalize_user_path(input_text)
    return str(default_output_dir(p)) if p else ""


def toggle(enabled: bool):
    """Return an interactive update for each child control."""
    import gradio as gr

    return gr.update(interactive=bool(enabled))


def pause_resume():
    import gradio as gr

    if not STATE.running:
        return gr.update(value="Tạm dừng")
    if STATE.pause.is_set():
        STATE.pause.clear()
        return gr.update(value="Tạm dừng")
    STATE.pause.set()
    return gr.update(value="Tiếp tục")


def stop_run() -> str:
    if STATE.running:
        STATE.stop.set()
        STATE.pause.clear()
        return "⏹ Đang dừng sau các ảnh đang xử lý…"
    return "Không có lô nào đang chạy."


def open_output(output_text: str) -> str:
    target = normalize_user_path(output_text) or STATE.last_output
    if not target or not Path(target).is_dir():
        return "Chưa có thư mục kết quả."
    path = str(target)
    try:
        if sys.platform == "win32":
            os.startfile(path)  # noqa: S606 - local user action
        elif sys.platform == "darwin":
            subprocess.run(["open", path], check=False)
        else:
            subprocess.run(["xdg-open", path], check=False)
    except OSError as exc:
        return f"Không mở được thư mục: {exc}"
    return f"Đã mở: {path}"


# ----------------------------------------------------------------------------- run


def build_config(
    output_text: str,
    rotation: str,
    faces_on: bool,
    threshold: float,
    det_size: int,
    tiling: bool,
    blur_mode: str,
    stamp_on: bool,
    stamp_source: str,
    custom_date: str,
    include_time: bool,
    extra_text: str,
    color_name: str,
    max_dim: int,
    out_format: str,
    quality: int,
    workers: int,
) -> PipelineConfig:
    return PipelineConfig(
        rotation=rotation,
        faces=FaceConfig(
            enabled=bool(faces_on),
            score_threshold=round(float(threshold), 2),
            det_size=int(det_size),
            tiling=bool(tiling),
        ),
        blur=BlurConfig(mode=blur_mode),
        stamp=StampConfig(
            enabled=bool(stamp_on),
            source=stamp_source,
            custom_date=(custom_date or "").strip(),
            include_time=bool(include_time),
            extra_text=(extra_text or "").strip(),
            color=COLORS.get(color_name, "#FFD400"),
        ),
        output=OutputConfig(
            max_dimension=int(max_dim),
            format=out_format,
            quality=int(quality),
            output_dir=normalize_user_path(output_text),
        ),
        workers=int(workers),
    )


def _status_md(s: BatchSummary, headline: str) -> str:
    lines = [
        f"### {headline}",
        f"**{s.done}/{s.total}** ảnh · ✅ {s.ok} ổn · ⚠️ {s.needs_review} cần soát · "
        f"❌ {s.errors} lỗi · 🙂 {s.faces} mặt đã che",
    ]
    if s.done:
        lines.append(f"Tốc độ: {s.sec_per_image:.2f} giây/ảnh · Thời gian: {s.elapsed_s:.0f} giây")
    if s.output_dir and not s.dry_run:
        lines.append(f"Thư mục kết quả: `{s.output_dir}`")
    return "\n\n".join(lines)


def _gallery(s: BatchSummary, review_files: list[str]) -> list[tuple[Image.Image, str]]:
    """Thumbnails of the OUTPUT images (already anonymized) for quick visual QA."""
    items: list[tuple[Image.Image, str]] = []
    paths = [(Path(p), Path(p).name) for p in s.contact_sheets]
    paths += [(Path(s.output_dir) / f, f) for f in review_files]
    for path, caption in paths[:MAX_GALLERY]:
        try:
            with Image.open(path) as im:
                im.load()
                im.thumbnail((1600, 1600) if caption.startswith("contact_sheet") else (720, 720))
                items.append((im.convert("RGB"), caption))
        except Exception:
            continue
    return items


def run_pipeline(input_text: str, dry_run: bool, *settings, progress=None):
    """Generator for Gradio: yields (status_markdown, log_text, gallery, pause_button_label)."""
    import gradio as gr

    log: deque[str] = deque(maxlen=LOG_LINES)
    input_dir = normalize_user_path(input_text)
    if STATE.running:
        yield "Đang có một lô chạy. Hãy chờ hoặc bấm Dừng.", "", gr.skip(), gr.skip()
        return
    if input_dir is None:
        yield "### ⚠️ Chưa chọn thư mục ảnh", "", [], "Tạm dừng"
        return
    try:
        cfg = build_config(*settings)
        cfg.validate()
    except (ValueError, TypeError) as exc:
        yield f"### ⚠️ Cấu hình chưa hợp lệ\n\n{exc}", "", [], "Tạm dừng"
        return

    STATE.running = True
    STATE.stop.clear()
    STATE.pause.clear()
    review_files: list[str] = []
    summary: BatchSummary | None = None
    try:
        for ev in run_batch(input_dir, cfg, dry_run=dry_run, stop_event=STATE.stop, pause_event=STATE.pause):
            summary = ev.summary
            r = ev.result
            if r is not None:
                icon = {"ok": "✅", "needs_review": "⚠️", "error": "❌"}.get(r.status, "•")
                detail = f" — {r.error}" if r.error else (f" — {', '.join(r.warnings)}" if r.warnings else "")
                log.append(f"{icon} [{ev.index}/{ev.total}] {r.file}: {r.faces_found} mặt, {r.elapsed_ms} ms{detail}")
                if r.status == "needs_review" and r.out_file:
                    review_files.append(r.out_file)
            if progress is not None and ev.total:
                progress(ev.index / ev.total, desc=f"{ev.index}/{ev.total}")
            if ev.finished:
                break
            headline = "⏸ Tạm dừng" if STATE.pause.is_set() else "⏳ Đang xử lý…"
            yield _status_md(summary, headline), "\n".join(log), gr.skip(), gr.skip()
    except ModelMissingError as exc:
        STATE.running = False
        yield f"### ❌ Thiếu model nhận diện khuôn mặt\n\n{exc}", "\n".join(log), [], "Tạm dừng"
        return
    except ValueError as exc:
        STATE.running = False
        yield f"### ⚠️ {exc}", "\n".join(log), [], "Tạm dừng"
        return
    except Exception as exc:  # never leave the UI stuck on an unexpected failure
        STATE.running = False
        yield f"### ❌ Lỗi không mong muốn\n\n{type(exc).__name__}: {exc}", "\n".join(log), [], "Tạm dừng"
        return
    finally:
        STATE.running = False
        STATE.pause.clear()

    if summary is None:
        yield "Không có ảnh nào.", "", [], "Tạm dừng"
        return
    if not summary.dry_run:
        STATE.last_output = Path(summary.output_dir)
    headline = ev.message or "Hoàn tất"
    tail = []
    if summary.report_csv:
        tail.append(f"Báo cáo: {summary.report_csv}")
    if summary.stage_ms_avg:
        tail.append(f"Trung bình từng bước (ms): {summary.stage_ms_avg}")
    log.extend(tail)
    yield (
        _status_md(summary, f"✔ {headline}"),
        "\n".join(log),
        [] if summary.dry_run else _gallery(summary, review_files),
        "Tạm dừng",
    )
