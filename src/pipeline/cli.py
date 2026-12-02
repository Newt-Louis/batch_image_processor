"""Command line entry point (docs/SPEC.md §6).

    python -m pipeline run --input <folder> [options]

Exit codes: 0 = no errors, 1 = some images failed, 2 = bad arguments / missing model.
"""

from __future__ import annotations

import argparse
import contextlib
import sys
from dataclasses import replace
from pathlib import Path

from .config import DET_SIZES, BlurConfig, FaceConfig, OutputConfig, PipelineConfig, StampConfig
from .io_utils import normalize_user_path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m pipeline", description="Field Photo Processor (offline)")
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="Xử lý một thư mục ảnh")
    r.add_argument("--input", required=True, help="Thư mục ảnh gốc")
    r.add_argument("--output", help="Thư mục kết quả (mặc định <input>_processed)")
    r.add_argument("--rotation", choices=["ccw", "cw", "keep"], default="ccw")
    r.add_argument("--no-blur", action="store_true", help="Tắt che mặt")
    r.add_argument("--threshold", type=float, default=0.35, help="Ngưỡng tin cậy 0.20-0.60")
    r.add_argument("--det-size", type=int, choices=DET_SIZES, default=1024)
    r.add_argument("--no-tiling", action="store_true")
    r.add_argument("--blur-mode", choices=["gaussian", "pixelate"], default="gaussian")
    r.add_argument("--no-stamp", action="store_true", help="Tắt đóng dấu ngày")
    r.add_argument("--date", help="Ngày tuỳ chỉnh DD/MM/YYYY cho cả lô")
    r.add_argument("--with-time", action="store_true", help="Thêm giờ:phút (chỉ với ngày EXIF)")
    r.add_argument("--text", default="", help="Dòng chữ thêm phía trên ngày (vd tên nhà máy)")
    r.add_argument("--max-dim", type=int, default=1920)
    r.add_argument("--format", choices=["jpeg", "webp"], default="jpeg")
    r.add_argument("--quality", type=int, default=80)
    r.add_argument("--workers", type=int, default=0, help="0 = tự động")
    r.add_argument("--dry-run", action="store_true", help="Chỉ quét EXIF, không ghi ảnh")
    return p


def config_from_args(a: argparse.Namespace) -> PipelineConfig:
    out = normalize_user_path(a.output) if a.output else None
    return PipelineConfig(
        rotation=a.rotation,
        faces=FaceConfig(
            enabled=not a.no_blur,
            score_threshold=a.threshold,
            det_size=a.det_size,
            tiling=not a.no_tiling,
        ),
        blur=replace(BlurConfig(), mode=a.blur_mode),
        stamp=StampConfig(
            enabled=not a.no_stamp,
            source="custom" if a.date else "auto",
            custom_date=a.date or "",
            include_time=a.with_time,
            extra_text=a.text,
        ),
        output=OutputConfig(max_dimension=a.max_dim, format=a.format, quality=a.quality, output_dir=out),
        workers=a.workers,
    )


def _utf8_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(AttributeError, ValueError):
            stream.reconfigure(encoding="utf-8", errors="replace")


def main(argv: list[str] | None = None) -> int:
    _utf8_console()
    args = build_parser().parse_args(argv)
    from .batch import run_batch
    from .faces.detector import ModelMissingError

    input_dir = normalize_user_path(args.input)
    if input_dir is None:
        print("Thiếu --input", file=sys.stderr)
        return 2
    try:
        cfg = config_from_args(args)
        cfg.validate()
        last = None
        for ev in run_batch(Path(input_dir), cfg, dry_run=args.dry_run):
            last = ev
            r = ev.result
            if r is not None:
                extra = f" lỗi={r.error}" if r.error else ""
                warn = f" cảnh_báo={','.join(r.warnings)}" if r.warnings else ""
                print(
                    f"[{ev.index}/{ev.total}] {r.file} {r.status} mặt={r.faces_found} "
                    f"{r.elapsed_ms}ms{warn}{extra}",
                    flush=True,
                )
    except (ValueError, ModelMissingError) as exc:
        print(f"Lỗi: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Đã huỷ.", file=sys.stderr)
        return 1

    s = last.summary
    print("-" * 60)
    print(last.message)
    print(
        f"Tổng {s.total} | xong {s.done} | ok {s.ok} | cần soát {s.needs_review} | "
        f"lỗi {s.errors} | mặt {s.faces} | {s.sec_per_image:.2f} s/ảnh"
    )
    if not s.dry_run:
        print(f"Kết quả: {s.output_dir}")
        if s.stage_ms_avg:
            print(f"Trung bình từng bước (ms): {s.stage_ms_avg}")
        if s.report_csv:
            print(f"Báo cáo: {s.report_csv}")
        for sheet in s.contact_sheets:
            print(f"Contact sheet: {sheet}")
    return 1 if s.errors else 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
