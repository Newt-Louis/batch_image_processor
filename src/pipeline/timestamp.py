"""Stage 3 — bottom-right date watermark with the bundled font (docs/SPEC.md §3.3)."""

from __future__ import annotations

from datetime import date, datetime
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageColor, ImageDraw, ImageFont

from .config import StampConfig, parse_custom_date

MIN_FONT_PX = 14
MARGIN_RATIO = 0.03


@lru_cache(maxsize=32)
def load_font(font_path: str, size: int) -> ImageFont.FreeTypeFont:
    path = Path(font_path)
    if not path.is_file():
        raise FileNotFoundError(f"Thiếu font đóng gói: {path}")
    return ImageFont.truetype(str(path), size)


def format_stamp_date(value: date | datetime, include_time: bool) -> str:
    if include_time and isinstance(value, datetime):
        return value.strftime("%d/%m/%Y %H:%M")
    return value.strftime("%d/%m/%Y")


def build_lines(cfg: StampConfig, capture: datetime | None) -> list[str]:
    """Text lines to draw (top to bottom). Empty list = nothing to stamp."""
    lines: list[str] = []
    if cfg.extra_text.strip():
        lines.append(cfg.extra_text.strip())
    if cfg.source == "custom":
        d = parse_custom_date(cfg.custom_date)
        if d is not None:
            lines.append(format_stamp_date(d, include_time=False))
    elif capture is not None:
        lines.append(format_stamp_date(capture, cfg.include_time))
    return lines


def draw_stamp(img: Image.Image, lines: list[str], cfg: StampConfig) -> Image.Image:
    """Draw right-aligned lines in the bottom-right corner (3% margins). Modifies img in place."""
    if not lines:
        return img
    font_px = max(MIN_FONT_PX, int(round(img.width * cfg.font_ratio)))
    font = load_font(str(cfg.font_path), font_px)
    stroke = max(1, int(round(font_px * 0.08)))
    fill = ImageColor.getrgb(cfg.color)
    draw = ImageDraw.Draw(img)
    margin_x = int(round(img.width * MARGIN_RATIO))
    margin_y = int(round(img.height * MARGIN_RATIO))
    gap = max(2, int(round(font_px * 0.25)))

    boxes = [draw.textbbox((0, 0), t, font=font, stroke_width=stroke) for t in lines]
    heights = [b[3] - b[1] for b in boxes]
    block_h = sum(heights) + gap * (len(lines) - 1)
    y = img.height - margin_y - block_h
    for text, bbox, hh in zip(lines, boxes, heights, strict=True):
        tw = bbox[2] - bbox[0]
        x = img.width - margin_x - tw
        # Offset by the bbox origin so the *visible* ink sits exactly at (x, y).
        draw.text(
            (x - bbox[0], y - bbox[1]),
            text,
            font=font,
            fill=fill,
            stroke_width=stroke,
            stroke_fill=(0, 0, 0),
        )
        y += hh + gap
    return img
