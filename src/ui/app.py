"""Local, offline Gradio app (docs/SPEC.md §5).

Privacy lock: 127.0.0.1 only, share=False, analytics disabled before gradio is imported.
"""

from __future__ import annotations

import os

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import gradio as gr  # noqa: E402

from pipeline.paths import DEFAULT_MODEL_PATH  # noqa: E402

from . import handlers  # noqa: E402

TITLE = "Xử lý ảnh kiểm toán nhà máy"

CSS = """
.gradio-container {max-width: 1200px !important; margin: auto;}
#status-box {min-height: 110px;}
"""


def build_demo() -> gr.Blocks:
    # Gallery thumbnails are cached by Gradio in the OS temp folder: purge files older than 30 min
    # every 10 min and on shutdown, so anonymized previews do not linger.
    with gr.Blocks(title=TITLE, delete_cache=(600, 1800)) as demo:
        gr.Markdown(
            f"## {TITLE}\n"
            "Xoay chuẩn hướng → Che mặt → Đóng dấu ngày → Nén. "
            "Chạy hoàn toàn trên máy này, ảnh không rời khỏi máy."
        )
        if not DEFAULT_MODEL_PATH.is_file():
            gr.Markdown(
                "> ⚠️ **Chưa có model che mặt** (`models/det_10g.onnx`). "
                "Chạy `python scripts/download_models.py` một lần khi có mạng."
            )

        with gr.Row(equal_height=True):
            input_dir = gr.Textbox(
                label="Thư mục ảnh gốc",
                placeholder="Bấm 'Chọn…' hoặc dán đường dẫn thư mục vào đây",
                scale=5,
            )
            browse_in = gr.Button("Chọn…", scale=1, min_width=90)
        with gr.Row(equal_height=True):
            output_dir = gr.Textbox(
                label="Thư mục kết quả (tự gợi ý <tên thư mục>_processed)", scale=5
            )
            browse_out = gr.Button("Chọn…", scale=1, min_width=90)

        with gr.Tabs():
            with gr.Tab("1 · Xoay ảnh"):
                rotation = gr.Radio(
                    [("Ảnh ngang → dọc, xoay trái 90°", "ccw"),
                     ("Ảnh ngang → dọc, xoay phải 90°", "cw"),
                     ("Giữ nguyên hướng (chỉ sửa theo EXIF)", "keep")],
                    value="ccw",
                    label="Hướng xoay cho mọi ảnh ngang",
                )
            with gr.Tab("2 · Che mặt"):
                faces_on = gr.Checkbox(value=True, label="Bật che khuôn mặt")
                threshold = gr.Slider(
                    0.20, 0.60, value=0.35, step=0.01,
                    label="Ngưỡng tin cậy (thấp hơn = bắt được nhiều mặt hơn, dễ che nhầm hơn)",
                )
                with gr.Row():
                    det_size = gr.Dropdown(
                        [("Nhanh (640)", 640), ("Cân bằng (1024)", 1024), ("Kỹ (1280)", 1280)],
                        value=1024, label="Độ phân giải dò mặt",
                    )
                    tiling = gr.Checkbox(
                        value=True, label="Quét thêm 4 vùng ảnh lớn (bắt mặt nhỏ ở xa, chậm hơn)"
                    )
                    blur_mode = gr.Radio(
                        [("Làm mờ", "gaussian"), ("Ô vuông (pixel)", "pixelate")],
                        value="gaussian", label="Kiểu che",
                    )
            with gr.Tab("3 · Đóng dấu ngày"):
                stamp_on = gr.Checkbox(value=True, label="Bật đóng dấu ngày (góc dưới bên phải)")
                stamp_source = gr.Radio(
                    [("Ngày chụp trong ảnh (EXIF)", "auto"), ("Ngày tự nhập cho cả lô", "custom")],
                    value="auto", label="Nguồn ngày",
                )
                with gr.Row():
                    custom_date = gr.Textbox(label="Ngày tự nhập (DD/MM/YYYY)", placeholder="02/12/2026")
                    include_time = gr.Checkbox(value=False, label="Thêm giờ:phút (với ngày EXIF)")
                with gr.Row():
                    extra_text = gr.Textbox(label="Dòng chữ thêm phía trên ngày (tuỳ chọn)", placeholder="Nhà máy …")
                    color = gr.Radio(["Vàng", "Trắng"], value="Vàng", label="Màu chữ")
            with gr.Tab("4 · Nén & xuất"):
                with gr.Row():
                    max_dim = gr.Slider(1080, 4000, value=1920, step=10, label="Cạnh dài tối đa (px)")
                    quality = gr.Slider(40, 95, value=80, step=1, label="Chất lượng")
                with gr.Row():
                    out_format = gr.Radio([("JPEG", "jpeg"), ("WebP", "webp")], value="jpeg", label="Định dạng")
                    workers = gr.Slider(0, 4, value=0, step=1, label="Số luồng xử lý (0 = tự động)")

        with gr.Row():
            start = gr.Button("▶ Bắt đầu", variant="primary", scale=2)
            dry = gr.Button("🔍 Quét thử (không ghi ảnh)", scale=1)
            pause = gr.Button("Tạm dừng", scale=1)
            stop = gr.Button("⏹ Dừng", variant="stop", scale=1)
            open_btn = gr.Button("📂 Mở thư mục kết quả", scale=1)

        status = gr.Markdown("Chọn thư mục ảnh rồi bấm **Bắt đầu**.", elem_id="status-box")
        with gr.Accordion("Nhật ký xử lý", open=False):
            log_box = gr.Textbox(lines=14, max_lines=14, show_label=False, autoscroll=True)
        gallery = gr.Gallery(
            label="Ảnh cần soát lại (đã che mặt) — contact sheet hiển thị trước",
            columns=4, height=560, object_fit="contain",
        )

        settings = [
            output_dir, rotation, faces_on, threshold, det_size, tiling, blur_mode,
            stamp_on, stamp_source, custom_date, include_time, extra_text, color,
            max_dim, out_format, quality, workers,
        ]

        def _run(inp, *vals, progress=gr.Progress()):  # noqa: B008 - Gradio injection pattern
            yield from handlers.run_pipeline(inp, False, *vals, progress=progress)

        def _dry(inp, *vals, progress=gr.Progress()):  # noqa: B008 - Gradio injection pattern
            yield from handlers.run_pipeline(inp, True, *vals, progress=progress)

        outputs = [status, log_box, gallery, pause]
        start.click(_run, [input_dir, *settings], outputs, concurrency_limit=1, concurrency_id="run")
        dry.click(_dry, [input_dir, *settings], outputs, concurrency_limit=1, concurrency_id="run")
        pause.click(handlers.pause_resume, None, pause, queue=False)
        stop.click(handlers.stop_run, None, status, queue=False)
        open_btn.click(handlers.open_output, output_dir, status, queue=False)

        browse_in.click(handlers.browse_input, input_dir, [input_dir, output_dir])
        browse_out.click(handlers.browse_output, output_dir, output_dir)
        input_dir.blur(handlers.suggest_output, input_dir, output_dir, queue=False)
        input_dir.submit(handlers.suggest_output, input_dir, output_dir, queue=False)

        for parent, children in (
            (faces_on, [threshold, det_size, tiling, blur_mode]),
            (stamp_on, [stamp_source, custom_date, include_time, extra_text, color]),
        ):
            for child in children:
                parent.change(handlers.toggle, parent, child, queue=False)
    return demo


def main() -> None:
    demo = build_demo()
    theme = gr.themes.Soft(primary_hue="teal", secondary_hue="teal")
    demo.queue(default_concurrency_limit=1).launch(
        server_name="127.0.0.1",
        inbrowser=True,
        share=False,
        theme=theme,
        css=CSS,
        footer_links=[],
    )


if __name__ == "__main__":  # pragma: no cover
    main()
