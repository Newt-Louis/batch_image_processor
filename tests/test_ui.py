import subprocess

import pytest

from ui import folder_picker, handlers


class Done:
    def __init__(self, out: bytes, code: int = 0):
        self.stdout, self.returncode = out, code


def test_picker_macos_uses_osascript(monkeypatch):
    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"] = cmd
        return Done("/Users/a/Ảnh/Lô 1/\n".encode())

    monkeypatch.setattr(folder_picker.sys, "platform", "darwin")
    monkeypatch.setattr(subprocess, "run", fake_run)
    assert folder_picker.pick_folder() == "/Users/a/Ảnh/Lô 1"
    assert seen["cmd"][0] == "osascript"


def test_picker_windows_runs_tkinter_in_subprocess(monkeypatch):
    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"] = cmd
        return Done("D:/Ảnh/Lô 1".encode())

    monkeypatch.setattr(folder_picker.sys, "platform", "win32")
    monkeypatch.setattr(subprocess, "run", fake_run)
    assert folder_picker.pick_folder() == "D:\\Ảnh\\Lô 1"
    assert seen["cmd"][1] == "-c" and "tkinter" in seen["cmd"][2]


def test_picker_cancel_and_unsupported(monkeypatch):
    monkeypatch.setattr(folder_picker.sys, "platform", "darwin")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: Done(b"", 1))
    assert folder_picker.pick_folder() == ""
    monkeypatch.setattr(folder_picker.sys, "platform", "linux")
    assert folder_picker.pick_folder() == ""


def test_no_tkinter_import_in_gradio_process():
    import sys

    import ui.app  # noqa: F401

    assert "tkinter" not in sys.modules


def test_suggest_output():
    assert handlers.suggest_output('"/data/Lô 1"').endswith("Lô 1_processed")
    assert handlers.suggest_output("") == ""


def test_run_pipeline_generator_end_to_end(photo_dir):
    settings = [
        "", "ccw", False, 0.35, 1024, True, "gaussian",
        True, "auto", "", False, "", "Vàng",
        1920, "jpeg", 80, 1,
    ]
    outs = list(handlers.run_pipeline(str(photo_dir), False, *settings))
    status, log, gallery, _ = outs[-1]
    assert "4/4" in status and "Hoàn tất" in status
    assert log.count("✅") == 4
    assert gallery == []  # nothing to review


def test_run_pipeline_reports_bad_config(photo_dir):
    settings = [
        "", "ccw", False, 0.35, 1024, True, "gaussian",
        True, "custom", "99/99/2026", False, "", "Vàng",
        1920, "jpeg", 80, 1,
    ]
    status = list(handlers.run_pipeline(str(photo_dir), False, *settings))[-1][0]
    assert "chưa hợp lệ" in status


@pytest.mark.parametrize("path", ["", "   "])
def test_run_pipeline_requires_input(path):
    status = list(handlers.run_pipeline(path, False, *([""] * 17)))[-1][0]
    assert "Chưa chọn" in status
