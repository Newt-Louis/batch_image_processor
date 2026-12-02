"""report.csv + QA contact sheets (docs/SPEC.md §3.5).

Contact sheets are built from the OUTPUT files (faces already blurred). No pixels are ever logged.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Iterable
from pathlib import Path

from PIL import Image, ImageDraw

from .paths import DEFAULT_FONT_PATH
from .processor import ImageResult
from .timestamp import load_font

CSV_FIELDS = [
    "file",
    "status",
    "exif_orientation",
    "rotated_deg",
    "faces_found",
    "min_face_score",
    "datetime_source",
    "datetime",
    "out_file",
    "out_bytes",
    "elapsed_ms",
    "warnings",
    "error",
]


def write_report_csv(results: Iterable[ImageResult], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(results, key=lambda r: r.file.lower())
    # utf-8-sig: Excel on Windows opens Vietnamese text correctly.
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for r in rows:
            d = r.to_dict()
            row = {k: d.get(k, "") for k in CSV_FIELDS}
            row["warnings"] = ";".join(r.warnings)
            row["min_face_score"] = "" if r.min_face_score is None else r.min_face_score
            row["exif_orientation"] = "" if r.exif_orientation is None else r.exif_orientation
            writer.writerow(row)
    return path


def select_for_review(results: Iterable[ImageResult]) -> list[ImageResult]:
    picked = [
        r
        for r in results
        if r.out_file and r.status != "error" and (r.status == "needs_review" or r.faces_found > 0)
    ]
    # needs_review first, then images with faces.
    return sorted(picked, key=lambda r: (r.status != "needs_review", r.file.lower()))


def build_contact_sheets(
    output_dir: Path,
    results: Iterable[ImageResult],
    per_sheet: int = 20,
    cols: int = 4,
    thumb: int = 360,
) -> list[Path]:
    items = select_for_review(results)
    if not items:
        return []
    review_dir = output_dir / "review"
    review_dir.mkdir(parents=True, exist_ok=True)
    label_h = 28
    font = load_font(str(DEFAULT_FONT_PATH), 16)
    sheets: list[Path] = []
    for sheet_idx in range(math.ceil(len(items) / per_sheet)):
        chunk = items[sheet_idx * per_sheet : (sheet_idx + 1) * per_sheet]
        rows = math.ceil(len(chunk) / cols)
        sheet = Image.new("RGB", (cols * thumb, rows * (thumb + label_h)), (245, 245, 245))
        draw = ImageDraw.Draw(sheet)
        for i, r in enumerate(chunk):
            cx, cy = (i % cols) * thumb, (i // cols) * (thumb + label_h)
            try:
                with Image.open(output_dir / r.out_file) as im:
                    im.load()
                    w, h = im.size
                    im.thumbnail((thumb - 8, thumb - 8))
                    tw, th = im.size
                    ox, oy = cx + (thumb - tw) // 2, cy + (thumb - th) // 2
                    sheet.paste(im.convert("RGB"), (ox, oy))
                s = tw / w if w else 1.0
                for x1, y1, x2, y2 in r.boxes_out:
                    draw.rectangle(
                        (ox + x1 * s, oy + y1 * s, ox + x2 * s, oy + y2 * s),
                        outline=(255, 0, 0),
                        width=2,
                    )
            except Exception:
                draw.rectangle((cx + 4, cy + 4, cx + thumb - 4, cy + thumb - 4), outline=(200, 0, 0))
            color = (180, 60, 0) if r.status == "needs_review" else (20, 20, 20)
            label = f"{r.file}  [{r.faces_found} mặt]"
            if r.status == "needs_review":
                label = "! " + label
            draw.text((cx + 6, cy + thumb + 4), label[:48], font=font, fill=color)
        out = review_dir / f"contact_sheet_{sheet_idx + 1:02d}.jpg"
        sheet.save(out, format="JPEG", quality=85)
        sheets.append(out)
    return sheets

