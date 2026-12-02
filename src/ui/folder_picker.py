"""Native folder picker that is safe to call from a Gradio callback thread on Windows and macOS.

- macOS: `osascript` (never tkinter from a non-main thread -> NSWindow crash).
- Windows: tkinter in a *separate* Python process (hidden, topmost root window).
- Other OS / any failure: return "" so the user can paste a path instead.
"""

from __future__ import annotations

import subprocess
import sys

TIMEOUT_S = 600

_TK_SCRIPT = r"""
import sys
import tkinter as tk
from tkinter import filedialog
root = tk.Tk()
root.withdraw()
root.attributes("-topmost", True)
initial = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] else None
path = filedialog.askdirectory(title="Chọn thư mục ảnh", initialdir=initial, mustexist=True)
root.destroy()
sys.stdout.buffer.write((path or "").encode("utf-8"))
"""


def _run(cmd: list[str], **kw) -> str:
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=TIMEOUT_S, check=False, **kw)
    except (OSError, subprocess.SubprocessError):
        return ""
    if proc.returncode != 0:
        return ""  # cancelled, or tkinter not installed
    return proc.stdout.decode("utf-8", "replace").strip()


def _pick_macos(prompt: str) -> str:
    script = f'POSIX path of (choose folder with prompt "{prompt}")'
    path = _run(["osascript", "-e", script])
    return path.rstrip("/") if len(path) > 1 else path


def _pick_windows(initial: str | None) -> str:
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    path = _run([sys.executable, "-c", _TK_SCRIPT, initial or ""], creationflags=flags)
    return path.replace("/", "\\") if path else ""


def pick_folder(initial: str | None = None, prompt: str = "Chọn thư mục ảnh") -> str:
    """Return the chosen folder path, or "" if cancelled/unsupported."""
    if sys.platform == "darwin":
        return _pick_macos(prompt)
    if sys.platform == "win32":
        return _pick_windows(initial)
    return ""
