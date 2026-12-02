#!/bin/bash
# Double-click to start. First time only: chmod +x Run_macOS.command
# If macOS blocks it (downloaded folder): right-click -> Open, or
#   xattr -dr com.apple.quarantine "<project folder>"
cd "$(dirname "$0")" || exit 1

fail() {
  echo
  echo "Có lỗi xảy ra. Chụp màn hình cửa sổ này để được hỗ trợ."
  read -r -p "Nhấn Enter để đóng..."
  exit 1
}

# ------------------------------------------------------------------ 1. Python environment
# Marker is written only after a successful install, so a broken/partial install is repaired.
if [ ! -f ".venv/.fpp_installed" ]; then
  echo "[1/3] Đang cài đặt môi trường Python (.venv) - chỉ lần đầu..."
  if command -v uv >/dev/null 2>&1; then
    uv sync --no-dev || fail
  else
    if [ ! -x ".venv/bin/python" ]; then
      PY="$(command -v python3.13 || command -v python3.12 || command -v python3.11 || command -v python3)"
      [ -n "$PY" ] || { echo "Không tìm thấy Python 3.11+. Cài từ https://www.python.org/downloads/ hoặc cài uv."; fail; }
      "$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' \
        || { echo "Cần Python 3.11 trở lên (đang có: $("$PY" --version))."; fail; }
      "$PY" -m venv .venv || fail
    fi
    .venv/bin/python -m pip install --upgrade pip || fail
    .venv/bin/python -m pip install -r requirements.txt || fail
  fi
  echo ok > .venv/.fpp_installed
fi
# shellcheck disable=SC1091
source .venv/bin/activate || fail

# ------------------------------------------------------------------ 2. Face model
if ! python scripts/download_models.py --check >/dev/null 2>&1; then
  echo "[2/3] Đang tải model che mặt (chỉ lần đầu, cần mạng)..."
  python scripts/download_models.py || echo "Chưa tải được model. Ứng dụng vẫn mở, nhưng che mặt sẽ báo lỗi."
fi

# ------------------------------------------------------------------ 3. Launch
echo "[3/3] Đang mở ứng dụng trong trình duyệt... (đóng cửa sổ này để tắt)"
python app.py || fail
