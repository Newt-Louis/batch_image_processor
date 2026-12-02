"""Download and verify the SCRFD face detector (det_10g.onnx) into models/.

Standard library only (+ certifi if present, for macOS python.org builds without system certs).

    python scripts/download_models.py               # download buffalo_l.zip, extract det_10g.onnx
    python scripts/download_models.py --zip <file>  # offline: use a zip you already have
    python scripts/download_models.py --check       # only verify the installed model
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import shutil
import ssl
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"

ZIP_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
ZIP_SHA256 = "80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f"
MODEL_NAME = "det_10g.onnx"
MODEL_SHA256 = "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ssl_context() -> ssl.SSLContext:
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def download(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "field-photo-processor"})
    with urllib.request.urlopen(req, context=ssl_context(), timeout=60) as resp, dest.open("wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if total:
                pct = done * 100 // total
                print(f"\r  Đang tải: {done >> 20} / {total >> 20} MB ({pct}%)", end="", flush=True)
    print()


def extract_model(zip_path: Path, target: Path) -> None:
    with zipfile.ZipFile(zip_path) as zf:
        member = next((n for n in zf.namelist() if Path(n).name == MODEL_NAME), None)
        if member is None:
            raise SystemExit(f"Không tìm thấy {MODEL_NAME} trong {zip_path}")
        tmp = target.with_suffix(".part")
        with zf.open(member) as src, tmp.open("wb") as dst:
            shutil.copyfileobj(src, dst)
    if sha256_of(tmp) != MODEL_SHA256:
        tmp.unlink(missing_ok=True)
        raise SystemExit(f"SHA256 của {MODEL_NAME} không khớp — file có thể bị hỏng.")
    tmp.replace(target)


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(AttributeError, ValueError):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", type=Path, help="Đường dẫn buffalo_l.zip có sẵn (dùng offline)")
    ap.add_argument("--check", action="store_true", help="Chỉ kiểm tra model đã cài")
    args = ap.parse_args(argv)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    target = MODELS_DIR / MODEL_NAME
    if target.is_file() and sha256_of(target) == MODEL_SHA256:
        print(f"OK: {target} đã có và đúng SHA256.")
        return 0
    if args.check:
        print(f"THIẾU hoặc SAI: {target}. Chạy: python scripts/download_models.py")
        return 1

    if args.zip:
        zip_path = args.zip.expanduser()
        if not zip_path.is_file():
            print(f"Không tìm thấy {zip_path}", file=sys.stderr)
            return 1
        extract_model(zip_path, target)
    else:
        print(f"Tải {ZIP_URL} (~289 MB, chỉ giữ lại {MODEL_NAME} ~17 MB)...")
        with tempfile.TemporaryDirectory() as td:
            zip_path = Path(td) / "buffalo_l.zip"
            try:
                download(ZIP_URL, zip_path)
            except Exception as exc:
                print(f"Tải thất bại: {exc}", file=sys.stderr)
                print("Có thể tải thủ công file zip rồi chạy lại với --zip <đường_dẫn>.", file=sys.stderr)
                return 1
            if sha256_of(zip_path) != ZIP_SHA256:
                print("SHA256 của file zip không khớp — huỷ.", file=sys.stderr)
                return 1
            extract_model(zip_path, target)
    print(f"Đã cài {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
