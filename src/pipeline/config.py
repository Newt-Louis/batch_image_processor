"""Pipeline configuration shared by the Gradio UI and the CLI (docs/SPEC.md §4)."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from .paths import DEFAULT_FONT_PATH, DEFAULT_MODEL_PATH

Rotation = Literal["ccw", "cw", "keep"]
BlurMode = Literal["gaussian", "pixelate"]
StampSource = Literal["auto", "custom"]
OutputFormat = Literal["jpeg", "webp"]

DET_SIZES = (640, 1024, 1280)
CUSTOM_DATE_RE = re.compile(r"^(\d{2})/(\d{2})/(\d{4})$")


def default_workers() -> int:
    cpu = os.cpu_count() or 2
    return min(2, max(1, cpu // 2))


@dataclass(frozen=True)
class FaceConfig:
    enabled: bool = True
    score_threshold: float = 0.35
    det_size: int = 1024
    tiling: bool = True
    tiling_min_side: int = 2000
    nms_threshold: float = 0.4
    model_path: Path = DEFAULT_MODEL_PATH


@dataclass(frozen=True)
class BlurConfig:
    mode: BlurMode = "gaussian"
    # Asymmetric padding validated in the previous AutoPhoto project (KNOWLEDGE_BASE §3.4, DECISIONS Q1).
    pad_x: float = 0.45
    pad_top: float = 0.52
    pad_bottom: float = 0.42
    strength: int = 100


@dataclass(frozen=True)
class StampConfig:
    enabled: bool = True
    source: StampSource = "auto"
    custom_date: str = ""  # DD/MM/YYYY
    include_time: bool = False
    extra_text: str = ""  # optional second line, e.g. factory name
    font_ratio: float = 0.030  # of output width
    color: str = "#FFD400"
    font_path: Path = DEFAULT_FONT_PATH


@dataclass(frozen=True)
class OutputConfig:
    max_dimension: int = 1920
    format: OutputFormat = "jpeg"
    quality: int = 80
    output_dir: Path | None = None  # None -> <input>_processed


@dataclass(frozen=True)
class PipelineConfig:
    rotation: Rotation = "ccw"
    faces: FaceConfig = field(default_factory=FaceConfig)
    blur: BlurConfig = field(default_factory=BlurConfig)
    stamp: StampConfig = field(default_factory=StampConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    workers: int = 0  # 0 -> auto

    @property
    def effective_workers(self) -> int:
        return self.workers if self.workers > 0 else default_workers()

    def validate(self) -> None:
        """Raise ValueError with a user-readable (Vietnamese) message on invalid settings."""
        errors: list[str] = []
        if self.rotation not in ("ccw", "cw", "keep"):
            errors.append(f"Hướng xoay không hợp lệ: {self.rotation}")
        f = self.faces
        if not 0.20 <= f.score_threshold <= 0.60:
            errors.append("Ngưỡng tin cậy phải trong khoảng 0.20–0.60")
        if f.det_size not in DET_SIZES:
            errors.append(f"det_size phải là một trong {DET_SIZES}")
        b = self.blur
        if b.mode not in ("gaussian", "pixelate"):
            errors.append(f"Kiểu làm mờ không hợp lệ: {b.mode}")
        for name in ("pad_x", "pad_top", "pad_bottom"):
            if not 0.0 <= getattr(b, name) <= 0.8:
                errors.append(f"{name} phải trong khoảng 0.0–0.8")
        if not 1 <= b.strength <= 100:
            errors.append("Độ mạnh làm mờ phải trong khoảng 1–100")
        s = self.stamp
        if s.source not in ("auto", "custom"):
            errors.append(f"Nguồn ngày không hợp lệ: {s.source}")
        if s.enabled and s.source == "custom" and parse_custom_date(s.custom_date) is None:
            errors.append("Ngày tuỳ chỉnh phải có dạng DD/MM/YYYY và là ngày hợp lệ")
        if not 0.025 <= s.font_ratio <= 0.035:
            errors.append("Cỡ chữ phải trong khoảng 2.5%–3.5% chiều rộng ảnh")
        o = self.output
        if not 640 <= o.max_dimension <= 8000:
            errors.append("Cạnh dài tối đa phải trong khoảng 640–8000 px")
        if o.format not in ("jpeg", "webp"):
            errors.append(f"Định dạng xuất không hợp lệ: {o.format}")
        if not 40 <= o.quality <= 95:
            errors.append("Chất lượng phải trong khoảng 40–95")
        if not 0 <= self.workers <= 4:
            errors.append("Số worker phải trong khoảng 0 (tự động) đến 4")
        if errors:
            raise ValueError("; ".join(errors))


def parse_custom_date(text: str):
    """Return a datetime.date for 'DD/MM/YYYY' or None if invalid."""
    from datetime import date

    m = CUSTOM_DATE_RE.match((text or "").strip())
    if not m:
        return None
    day, month, year = (int(g) for g in m.groups())
    try:
        return date(year, month, day)
    except ValueError:
        return None
