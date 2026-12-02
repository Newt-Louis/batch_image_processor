"""Image discovery, EXIF reading, safe paths and atomic saving.

All image reads go through Pillow (one decoding path; Unicode paths are safe on Windows).
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from urllib.parse import unquote, urlparse

from PIL import ExifTags, Image
from pillow_heif import register_heif_opener

register_heif_opener()

IMAGE_EXTS = frozenset({".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp"})
OUTPUT_EXT = {"jpeg": ".jpg", "webp": ".webp"}

TAG_ORIENTATION = 0x0112
TAG_DATETIME = 0x0132  # IFD0 DateTime (306)
TAG_DATETIME_ORIGINAL = 0x9003  # Exif sub-IFD DateTimeOriginal (36867)


@dataclass(frozen=True)
class ExifInfo:
    orientation: int | None
    datetime_original: datetime | None
    datetime_ifd0: datetime | None


# --------------------------------------------------------------------------- paths


def normalize_user_path(text: str | None) -> Path | None:
    """Clean a path typed/pasted by the user: quotes, whitespace, file:// URLs, ~."""
    if text is None:
        return None
    s = text.strip().strip("\u200e\u200f").strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "\"'":
        s = s[1:-1].strip()
    if not s:
        return None
    if s.lower().startswith("file:"):
        parsed = urlparse(s)
        s = unquote(parsed.path)
        if parsed.netloc and parsed.netloc.lower() != "localhost":
            s = f"//{parsed.netloc}{s}"  # UNC share
        # file:///C:/x -> /C:/x : drop the leading slash before a drive letter.
        if len(s) >= 3 and s[0] == "/" and s[2] == ":" and s[1].isalpha():
            s = s[1:]
    return Path(s).expanduser()


def default_output_dir(input_dir: Path) -> Path:
    return input_dir.parent / f"{input_dir.name}_processed"


OUTPUT_MARKER = ".field_photo_processor_output"
CASE_INSENSITIVE_FS = sys.platform in ("win32", "darwin")


def _same_dir(a: Path, b: Path) -> bool:
    """True if a and b are the same directory (handles case-insensitive APFS/NTFS, links)."""
    if a.exists() and b.exists():
        try:
            return a.samefile(b)
        except OSError:
            pass
    sa, sb = os.path.normcase(str(a)), os.path.normcase(str(b))
    if CASE_INSENSITIVE_FS:
        sa, sb = sa.casefold(), sb.casefold()
    return sa == sb


def _is_inside(child: Path, parent: Path) -> bool:
    return any(_same_dir(anc, parent) for anc in (child, *child.parents))


def check_dirs(input_dir: Path, output_dir: Path) -> None:
    """Refuse configurations that could overwrite or mix with the originals."""
    if not input_dir.is_dir():
        raise ValueError(f"Không tìm thấy thư mục ảnh: {input_dir}")
    src = input_dir.resolve()
    dst = output_dir.resolve()
    if _same_dir(src, dst):
        raise ValueError("Thư mục kết quả không được trùng thư mục ảnh gốc")
    if _is_inside(dst, src):
        raise ValueError("Thư mục kết quả không được nằm bên trong thư mục ảnh gốc")
    if _is_inside(src, dst):
        raise ValueError("Thư mục ảnh gốc không được nằm bên trong thư mục kết quả")
    # Never write into a foreign folder that already holds images (e.g. another batch of originals).
    if dst.is_dir() and not (dst / OUTPUT_MARKER).exists() and any(
        p.is_file() and p.suffix.lower() in IMAGE_EXTS for p in dst.iterdir()
    ):
        raise ValueError(
            "Thư mục kết quả đã có ảnh không do công cụ này tạo. Hãy chọn thư mục trống hoặc thư mục khác."
        )


def mark_output_dir(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / OUTPUT_MARKER).write_text("created by field-photo-processor\n", encoding="utf-8")


def rgb_icc_profile(icc: bytes | None) -> bytes | None:
    """Keep an ICC profile only if it describes RGB data (CMYK/Gray profiles would corrupt colours)."""
    if icc and len(icc) >= 20 and icc[16:20] == b"RGB ":
        return icc
    return None


def list_images(input_dir: Path) -> list[Path]:
    """Images directly inside input_dir (non-recursive), sorted by name, hidden files skipped."""
    files = [
        p
        for p in input_dir.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in IMAGE_EXTS
    ]
    return sorted(files, key=lambda p: p.name.lower())


def plan_output_paths(files: list[Path], output_dir: Path, fmt: str) -> tuple[list[Path], list[str]]:
    """Keep original stems; resolve collisions (IMG_1.heic + IMG_1.jpg) with _1, _2 suffixes."""
    ext = OUTPUT_EXT[fmt]
    used: set[str] = set()
    outs: list[Path] = []
    notes: list[str] = []
    for f in files:
        name = f"{f.stem}{ext}"
        n = 0
        while name.lower() in used:
            n += 1
            name = f"{f.stem}_{n}{ext}"
        if n:
            notes.append(f"name_collision:{f.name}->{name}")
        else:
            notes.append("")
        used.add(name.lower())
        outs.append(output_dir / name)
    return outs, notes


# --------------------------------------------------------------------------- EXIF


def parse_exif_datetime(value) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, bytes):
        value = value.decode("ascii", "ignore")
    s = str(value).strip().strip("\x00").strip()
    if not s or s.startswith("0000"):
        return None
    candidates = (
        (s[:19], "%Y:%m:%d %H:%M:%S"),
        (s[:19], "%Y-%m-%d %H:%M:%S"),
        (s[:19], "%Y-%m-%dT%H:%M:%S"),
        (s[:16], "%Y:%m:%d %H:%M"),
    )
    for text, fmt in candidates:
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


def read_exif(img: Image.Image) -> ExifInfo:
    """Read orientation + capture dates. MUST be called before ImageOps.exif_transpose."""
    try:
        exif = img.getexif()
    except Exception:
        return ExifInfo(None, None, None)
    orientation = img.info.get("original_orientation")  # pillow-heif keeps the real one here
    if orientation is None:
        orientation = exif.get(TAG_ORIENTATION)
    try:
        sub = exif.get_ifd(ExifTags.IFD.Exif)
    except Exception:
        sub = {}
    return ExifInfo(
        orientation=int(orientation) if orientation else None,
        datetime_original=parse_exif_datetime(sub.get(TAG_DATETIME_ORIGINAL)),
        datetime_ifd0=parse_exif_datetime(exif.get(TAG_DATETIME)),
    )


def resolve_capture_datetime(info: ExifInfo, path: Path) -> tuple[datetime | None, str]:
    """DateTimeOriginal -> IFD0 DateTime -> file mtime (SPEC §3.0, DECISIONS D11)."""
    if info.datetime_original is not None:
        return info.datetime_original, "exif_original"
    if info.datetime_ifd0 is not None:
        return info.datetime_ifd0, "exif_datetime"
    try:
        return datetime.fromtimestamp(path.stat().st_mtime), "file_mtime"
    except OSError:
        return None, "none"


# --------------------------------------------------------------------------- saving


def save_image(img: Image.Image, out_path: Path, fmt: str, quality: int, icc_profile: bytes | None) -> int:
    """Encode exactly once, without EXIF (no GPS / orientation / old thumbnail). Atomic replace.

    Returns the written size in bytes.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f".{out_path.name}.{os.getpid()}.part")
    # Drop every carried-over metadata entry (JPEG comment, XMP, exif, dpi...) — encoders read im.info.
    img.info.clear()
    params: dict = {"quality": int(quality)}
    icc_profile = rgb_icc_profile(icc_profile)
    if icc_profile:
        params["icc_profile"] = icc_profile
    if fmt == "jpeg":
        params.update(optimize=True, progressive=True, subsampling="4:2:0")
        pil_format = "JPEG"
    elif fmt == "webp":
        params.update(method=4)
        pil_format = "WEBP"
    else:
        raise ValueError(f"Unsupported output format: {fmt}")
    try:
        img.save(tmp, format=pil_format, **params)
        tmp.replace(out_path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return out_path.stat().st_size
