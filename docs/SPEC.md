# SPEC — Field Photo Processor (bản hợp nhất v2)

> Tài liệu kỹ thuật **có hiệu lực** của dự án. Hợp nhất từ `docs/SPEC.md` (v1), `CLAUDE.md`, hai skill trong `.claude/skills/`, agent `qa_auditor` và toàn bộ `handoff/` (kinh nghiệm dự án cũ AutoPhoto C++/Qt).
> Kinh nghiệm, con số đã kiểm chứng và các bẫy: xem `docs/KNOWLEDGE_BASE.md`.
> Các quyết định đã chốt và câu hỏi còn mở: xem `docs/DECISIONS.md`.
> Khi hai tài liệu mâu thuẫn: **DECISIONS.md > SPEC.md > KNOWLEDGE_BASE.md > handoff/**.

---

## 1. Mục tiêu

- Xử lý hàng loạt **200–300 ảnh** (có thể tới 500) chụp bằng điện thoại khi kiểm toán nhà xưởng. Ảnh 12–48MP, **JPEG hoặc HEIC**.
- Chạy **100% offline** sau khi cài đặt. Ảnh thuộc NDA: không upload, không log base64, không commit.
- Đầu vào: một thư mục ảnh. Đầu ra: thư mục mới `<input>_processed/` + `report.csv` + contact sheet để soát.
- Hai cửa vào cùng gọi **một lõi xử lý duy nhất**:
  1. Giao diện Gradio cục bộ (đánh giá viên click đúp launcher).
  2. CLI `python -m pipeline run ...` (dev, AI agent, chạy tự động).
- Môi trường: dev/test chính trên Windows; chạy được trên Windows & macOS. Không đóng gói app native.

### Phần cứng mục tiêu (từ dự án cũ)
Intel i5 Gen 11, 16 GB RAM, **không GPU rời**, ổ HDD. Mục tiêu: **≤ 1.5 s/ảnh**, **RAM ≤ 500 MB mỗi worker** (DECISIONS D17), máy không bị đơ khi chạy.
Số đo hiện có: DECISIONS mục D (1.47 s/ảnh, 495 MB/worker trên VM 2 nhân).
macOS: chỉ hỗ trợ **Apple Silicon, macOS 14+** (giới hạn wheel `onnxruntime`, DECISIONS D16).

---

## 2. Pipeline — THỨ TỰ BẮT BUỘC

```
0. Read      Pillow mở ảnh (JPEG/HEIC). Đọc EXIF gốc: Orientation, DateTimeOriginal  ← TRƯỚC mọi biến đổi
1. Orient    1a. ImageOps.exif_transpose → ảnh thẳng (trần trên, sàn dưới)
             1b. Ép dọc đồng nhất (CCW mặc định / CW / Keep Original) — ghi lại góc đã xoay
2. Faces     2a. Phát hiện mặt trên "góc nhìn thẳng" (xoay ngược bản tạm nếu 1b đã xoay)
             2b. Đổi toạ độ box sang ảnh đã xoay dọc
             2c. Làm mờ trên ảnh full-res đã xoay dọc
3. Timestamp Vẽ ngày (giờ) ở góc dưới-phải của ẢNH ĐẦU RA (sau xoay, sau blur)
4. Compress  Resize cạnh dài ≤ max_dimension, encode MỘT LẦN, không EXIF/GPS/thumbnail
5. Report    Ghi 1 dòng report.csv; đánh dấu needs_review nếu cần
```

- `src/pipeline/processor.py::process_one()` là **nơi duy nhất** gọi các giai đoạn theo thứ tự trên. Không module nào khác được tự gọi chéo giai đoạn.
- **Lý do của bước 2a** (đã được người dùng duyệt): SCRFD/YuNet bắt kém mặt nằm nghiêng 90°. Nếu ảnh ngang bị ép dọc trước khi detect, người trong ảnh nằm nghiêng → sót mặt. Vì vậy detect trên góc nhìn thẳng, nhưng làm mờ và mọi bước sau vẫn diễn ra trên ảnh đã xoay — thứ tự 4 giai đoạn ở đầu ra không đổi.
- Mỗi giai đoạn 2/3/4 có công tắc bật/tắt trong UI/CLI (bài học UI dự án cũ). Tắt một giai đoạn không đổi thứ tự các giai đoạn còn lại.

---

## 3. Chi tiết từng giai đoạn

### 3.0 Đọc ảnh & EXIF (`io_utils.py`)
- Đăng ký HEIC: `pillow_heif.register_heif_opener()` một lần khi import.
- Luôn mở bằng `with Image.open(path) as im:` rồi `im.load()`; không giữ file handle.
- **Không bao giờ dùng `cv2.imread`** (hỏng với đường dẫn Unicode tiếng Việt trên Windows, và hành vi EXIF khác Pillow). Một đường đọc duy nhất: Pillow.
- Đọc EXIF trước `exif_transpose`:
  - `Orientation` = tag `0x0112` (IFD0). `None` → cảnh báo `no_exif_orientation`.
  - `DateTimeOriginal` = tag `36867` (`0x9003`) trong Exif sub-IFD: `exif.get_ifd(ExifTags.IFD.Exif)`. Định dạng `"YYYY:MM:DD HH:MM:SS"`.
  - Fallback ngày khi thiếu `DateTimeOriginal` (theo thứ tự): `DateTime` IFD0 tag `306` → `mtime` của file. Mỗi lần fallback ghi `warnings` và gắn `needs_review` (ngày file bị đổi khi copy qua USB/Zalo/AirDrop — không đáng tin).
- Liệt kê ảnh: phần mở rộng `.jpg .jpeg .png .heic .heif .webp` (không phân biệt hoa thường), sắp xếp theo tên, bỏ file ẩn (`.`/`._*` của macOS). Không đệ quy thư mục con (mặc định).

### 3.1 Giai đoạn 1 — Orient (`orient.py`)
1. `img = ImageOps.exif_transpose(img)` → nung hướng vào pixel. Tin EXIF theo chuẩn; **không** port heuristic "bỏ qua EXIF khi pixel đã ngang" của app cũ.
2. `img = img.convert("RGB")` (bỏ alpha/palette; HEIC/PNG có thể là RGBA).
3. Ép dọc đồng nhất: nếu `rotation != "keep"` và `img.width > img.height`:
   - `ccw` (mặc định): `img.transpose(Image.Transpose.ROTATE_90)` — đỉnh cảnh nằm ở mép trái.
   - `cw`: `img.transpose(Image.Transpose.ROTATE_270)`.
   - Dùng `transpose` (không nội suy, nhanh, tương đương `rotate(90, expand=True)`).
4. Trả về `OrientResult(image, exif_orientation, rotated: Literal[0, 90, -90])`.

### 3.2 Giai đoạn 2 — Faces (`faces/detector.py`, `faces/blur.py`)

**Model:** SCRFD `det_10g.onnx` (InsightFace `buffalo_l`), chạy bằng `onnxruntime`, **tự giải mã output** — không dùng gói pip `insightface`.

| Thuộc tính | Giá trị đã kiểm tra trên file thật |
|---|---|
| Nguồn | `https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip` (288 621 354 byte) |
| SHA256 zip | `80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f` |
| File cần | `det_10g.onnx` (16 923 827 byte) |
| SHA256 | `5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91` |
| Input | `input.1`, `[1, 3, ?, ?]` float32 NCHW (kích thước động, bội số 32) |
| Output | 9 tensor: score ×3 (stride 8/16/32), bbox ×3, kps ×3; 2 anchor/vị trí |
| Giấy phép | Model pretrained InsightFace: **phi thương mại** — xem DECISIONS.md |

**Providers** (lọc theo `ort.get_available_providers()`, giữ thứ tự):
`["CUDAExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider"]`. Ghi log provider thực sự dùng.

**Tiền xử lý** (tương đương InsightFace):
- Ảnh vào detector là **RGB** lấy thẳng từ Pillow (`np.asarray(img)`). Mạng SCRFD cần RGB; InsightFace nhận BGR rồi đổi lại trong `blobFromImage(swapRB=True)` — ở đây không đổi kênh lần nào (DECISIONS D15).
- Letterbox: resize giữ tỉ lệ vào `det_size` (mặc định `(1024, 1024)`, cho chọn 640/1024/1280), pad phải-dưới bằng 0.
- Chuẩn hoá `(x − 127.5) / 128`, NCHW float32. `SessionOptions.enable_cpu_mem_arena = False`.

**Giải mã:** với mỗi stride s ∈ {8,16,32}: lưới tâm anchor `(x·s, y·s)` lặp 2 lần; `bbox = distance × s` → `x1 = cx − l, y1 = cy − t, x2 = cx + r, y2 = cy + b`; lọc `score ≥ threshold`; chia lại cho hệ số letterbox; NMS `0.4`. (Phải viết unit test so với kết quả tham chiếu khi triển khai.)

**Chiến lược bắt mặt nhỏ / nghiêng / đeo khẩu trang:**
- `score_threshold` mặc định **0.35**, slider **0.20–0.60**. Tên hiển thị rõ: "Ngưỡng tin cậy (thấp hơn = bắt nhiều mặt hơn)" — tránh lỗi đặt tên ngược nghĩa "sensitivity" của app cũ.
- Ảnh cạnh dài > 2000 px: chạy thêm **tiling** — lưới 2×2 ô chồng lấn 20%, mỗi ô detect ở `det_size`, gộp với lượt toàn ảnh bằng NMS. Có công tắc tắt để tăng tốc.
- Bỏ box quá nhỏ: cạnh < `max(16, longest_side / 150)` px (ảnh gốc). Ngưỡng nới hơn app cũ (`/120`, 24) vì ưu tiên recall.
- **Không** dùng Haar cascade, MTCNN, bộ lọc màu da (xem KNOWLEDGE_BASE §3.3).

**Ánh xạ box từ góc nhìn thẳng sang ảnh đã xoay** (ảnh thẳng kích thước W×H):
- CCW (`ROTATE_90`): điểm `(x, y) → (y, W − x)`.
- CW (`ROTATE_270`): điểm `(x, y) → (H − y, x)`.
- Biến đổi 2 góc của box, lấy min/max, kẹp vào biên ảnh.

**Làm mờ (`blur.py`)** — cấu hình mặc định xem DECISIONS.md (câu hỏi Q1, Q2):
- Nới box theo tham số `pad_x / pad_top / pad_bottom` (kẹp trong ảnh).
- Mặt nạ **elip** (bán trục 0.48 × vùng), viền làm mềm bằng Gaussian `max(9, (min_side // 8) | 1)` → không lộ khung chữ nhật.
- Gaussian **2 lần**, kernel lẻ tính theo kích thước vùng; trộn thêm **màu trung bình phẳng** để không thể khôi phục.
- Chế độ `pixelate` tuỳ chọn.
- Kernel luôn là số **lẻ**; xử lý trên ROI, không copy cả ảnh.

### 3.3 Giai đoạn 3 — Timestamp (`timestamp.py`)
- Nguồn ngày (UI/CLI): `auto` (EXIF, fallback như §3.0) | `custom` (chuỗi người dùng nhập, áp cho cả lô, kiểm tra hợp lệ `DD/MM/YYYY`).
- Định dạng mặc định `DD/MM/YYYY` (nội dung dòng thời gian: xem DECISIONS.md Q3).
- Font: `assets/fonts/Roboto-Bold.ttf` qua `paths.FONTS_DIR` (pathlib, tương đối gốc dự án). Không bao giờ dùng font hệ thống. Font phải có đủ glyph tiếng Việt (đã kiểm tra Roboto-Bold v2.138: đủ).
- Cỡ chữ: **3.0% chiều rộng ảnh đầu ra** (cho chỉnh 2.5–3.5%), tối thiểu 14 px.
- Vị trí: góc **dưới-phải**, lề **3%** cạnh tương ứng. Toạ độ tính bằng `textbbox` (có cả `stroke_width`).
- Màu chữ vàng `#FFD400` (tuỳ chọn trắng), viền đen `stroke_width = max(1, round(font_px × 0.08))`.
- Vẽ trên ảnh **đã xoay + đã blur** → chữ luôn nằm ngang theo khung ảnh đầu ra.
- Lưu ý: vẽ trước khi resize ở Giai đoạn 4 → cỡ tính theo % nên vẫn đúng tỉ lệ sau resize.

### 3.4 Giai đoạn 4 — Compress & Output (`compress.py`)
- Resize nếu cạnh dài > `max_dimension` (mặc định **1920**), giữ tỉ lệ, `Image.Resampling.LANCZOS`.
- Định dạng: **JPEG** (mặc định, `quality=80`, `optimize=True`, `progressive=True`) hoặc **WebP** (`quality=80`, `method=4`).
- **Encode đúng một lần** (app cũ ghi JPG tạm rồi nén lại = mất dữ liệu 2 lần).
- Metadata đầu ra: **không truyền `exif=`** → không Orientation, không GPS, không thumbnail EXIF cũ (thumbnail cũ còn chứa mặt chưa che!). Giữ `icc_profile` để màu đúng (không chứa thông tin riêng tư). Tuỳ chọn giữ `DateTimeOriginal`: xem DECISIONS.md Q4.
- Tên file: giữ nguyên `stem`, đổi đuôi theo định dạng xuất (`IMG_1.HEIC → IMG_1.jpg`). Trùng tên (vd `IMG_1.heic` và `IMG_1.jpg`) → thêm hậu tố `_1`, `_2` và ghi cảnh báo.
- Thư mục xuất mặc định: `<input_parent>/<input_name>_processed/`. **Từ chối** nếu thư mục xuất trùng hoặc nằm trong thư mục đầu vào. Không bao giờ ghi đè/xoá ảnh gốc.
- Ghi ra file tạm cùng thư mục rồi `Path.replace()` → không để lại file hỏng khi dừng giữa chừng.

### 3.5 Báo cáo & QA (`report.py`)
`<output>/report.csv` (UTF-8 có BOM để Excel trên Windows đọc đúng tiếng Việt), mỗi ảnh một dòng:

`file, status, exif_orientation, rotated_deg, faces_found, min_face_score, datetime_source, datetime, out_file, out_bytes, elapsed_ms, warnings`

- `status`: `ok` | `needs_review` | `error` | `skipped`.
- Gắn `needs_review` khi: thiếu EXIF Orientation / DateTimeOriginal; có box score trong khoảng `[threshold, threshold + 0.10]`; lỗi phụ (fallback ngày, trùng tên).
- `<output>/review/contact_sheet_XX.jpg`: lưới thumbnail (vd 4×5) các ảnh `needs_review` và ảnh có mặt, **vẽ trên ảnh đầu ra** (đã che mặt), khung box để soát nhanh. Gradio hiển thị trong gallery.
- Log text `<output>/process.log`: chỉ tên file, thông số, thời gian; **không bao giờ** ghi pixel/base64.

### 3.6 Xử lý lô (`batch.py`)
- `run_batch(input_dir, cfg, stop_event, pause_event)` là **generator** trả về `ProgressEvent` sau mỗi ảnh (dùng chung cho Gradio và CLI).
- `ProcessPoolExecutor(max_workers=N, initializer=_init_worker)`: mỗi process nạp ONNX session **một lần**; `cv2.setNumThreads(1)`; `SessionOptions.intra_op_num_threads = max(1, cpu_count // N)`.
- `N` mặc định `min(2, max(1, cpu_count // 2))`, cho chỉnh 1–4. Chỉ nộp tối đa `N` việc đang chạy (cửa sổ trượt) → RAM không phình. Mỗi worker nhận **đường dẫn**, tự đọc/ghi, trả về dict kết quả nhỏ (không trả ảnh qua IPC).
- Ảnh hỏng / không phải ảnh / lỗi bất kỳ trong một ảnh → bắt exception trong worker, ghi `status=error` + thông điệp, **lô vẫn chạy tiếp**.
- Pause/Stop: `Event`; Stop huỷ việc chưa chạy, chờ việc đang chạy xong rồi ghi report.
- Đo thời gian từng bước (read / orient / detect / blur / stamp / encode) vào log để tìm nút thắt.
- `--dry-run`: chỉ quét, đọc EXIF, báo cáo số ảnh / orientation / ngày chụp; không ghi ảnh.

---

## 4. Cấu hình (`config.py`)

Dataclass `PipelineConfig` (đông lạnh, có kiểm tra phạm vi). Gradio và CLI đều dựng ra cùng một đối tượng này.

| Nhóm | Trường | Mặc định | Phạm vi |
|---|---|---|---|
| orient | `rotation` | `ccw` | `ccw` / `cw` / `keep` |
| faces | `enabled` | `True` | |
| | `score_threshold` | `0.35` | 0.20–0.60 |
| | `det_size` | `1024` | 640 / 1024 / 1280 |
| | `tiling` | `True` | |
| | `nms_threshold` | `0.4` | |
| blur | `mode` | `gaussian` | `gaussian` / `pixelate` |
| | `pad_x`, `pad_top`, `pad_bottom` | xem DECISIONS Q1 | 0.0–0.8 |
| stamp | `enabled` | `True` | |
| | `source` | `auto` | `auto` / `custom` |
| | `custom_date` | `""` | `DD/MM/YYYY` |
| | `font_ratio` | `0.030` | 0.025–0.035 |
| | `color` | `#FFD400` | |
| output | `max_dimension` | `1920` | 640–8000 |
| | `format` | `jpeg` | `jpeg` / `webp` |
| | `quality` | `80` | 40–95 |
| | `output_dir` | `None` → `<input>_processed` | |
| perf | `workers` | auto | 1–4 |

---

## 5. Giao diện Gradio (`src/ui/`)

- Khởi động: `os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"` **trước** khi import gradio; `demo.queue().launch(server_name="127.0.0.1", inbrowser=True, share=False)`.
- Chọn thư mục: **ô nhập đường dẫn** + nút "Chọn thư mục". Không dùng `gr.File` upload (copy cả lô 300 ảnh vào temp, rất chậm).
  - `darwin`: `osascript -e 'POSIX path of (choose folder with prompt "Chọn thư mục ảnh")'` qua `subprocess.run`.
  - `win32`: chạy `tkinter.filedialog.askdirectory` **trong subprocess Python riêng** (root ẩn, `-topmost`) → không đụng luồng Gradio.
  - Hệ điều hành khác / lỗi: trả về rỗng, người dùng dán đường dẫn.
  - Chuẩn hoá đường dẫn dán vào: bỏ nháy `"..."`/`'...'`, bỏ khoảng trắng, bỏ tiền tố `file:///` (bug cũ `/C:/...`), `Path(...).expanduser()`.
- Bố cục (bài học: không dồn một cột dài): `gr.Tab`/`gr.Accordion` cho 4 nhóm Xoay · Che mặt · Đóng dấu · Nén; mỗi nhóm có công tắc, tắt thì vô hiệu hoá điều khiển con.
- Ô thư mục xuất tự gợi ý `<input>_processed` khi chọn input.
- Nút **Bắt đầu / Tạm dừng / Dừng** đặt một chỗ. Tiến độ qua generator `yield` + `gr.Progress()`; đếm thành công / cần soát / lỗi / tổng số mặt.
- Kết quả: log tóm tắt, `gr.Gallery` (contact sheet + ảnh cần soát, ảnh **đã xử lý**), nút "Mở thư mục kết quả" (`os.startfile` / `open`).
- Không thêm nút xoay tay 0/90/180/270 (người dùng cũ đã yêu cầu bỏ).
- Giao diện sáng, chữ tối, accent teal; nhãn tiếng Việt có dấu.

---

## 6. CLI (`src/pipeline/__main__.py`)

```
python -m pipeline run --input <thư_mục> [--output <thư_mục>]
       [--rotation ccw|cw|keep]
       [--no-blur] [--threshold 0.35] [--det-size 1024] [--no-tiling] [--blur-mode gaussian|pixelate]
       [--no-stamp] [--date DD/MM/YYYY]
       [--max-dim 1920] [--format jpeg|webp] [--quality 80]
       [--workers N] [--dry-run]
```

- In tiến độ một dòng/ảnh (không pixel), tóm tắt cuối: tổng / ok / cần soát / lỗi / số mặt / s/ảnh.
- Mã thoát: `0` nếu không lỗi, `1` nếu có ảnh lỗi, `2` nếu tham số sai / thiếu model.

---

## 7. Cấu trúc thư mục

```
image_handled/
├── app.py                       # thêm src/ vào sys.path nếu chưa cài, gọi ui.app:main()
├── pyproject.toml / uv.lock / requirements.txt
├── Run_Windows.bat / Run_macOS.command
├── assets/fonts/Roboto-Bold.ttf + LICENSE (Apache-2.0, commit vào repo)
├── models/.gitkeep              # det_10g.onnx tải bằng script, không commit
├── docs/ SPEC.md, KNOWLEDGE_BASE.md, DECISIONS.md
├── scripts/download_models.py
├── src/pipeline/ __init__, __main__, config, paths, io_utils, orient, processor, batch, report, timestamp, compress
├── src/pipeline/faces/ detector.py, blur.py
├── src/ui/ app.py, folder_picker.py, handlers.py
└── tests/ (fixtures tổng hợp trong tmp_path; tests/fixtures/ chỉ chứa ảnh được phép chia sẻ)
```

`data_example/` (ảnh thật NDA, đã gitignore) chỉ dùng để **đo hiệu năng bằng CLI**; AI agent không mở/đọc nội dung ảnh trong đó.

---

## 8. Cài đặt & khởi chạy

- `pyproject.toml`: Python `>=3.11`; deps `gradio>=6,<7`, `pillow`, `pillow-heif`, `numpy`, `opencv-python-headless<5.1`, `onnxruntime`; extra `gpu = onnxruntime-gpu` (không cài chung với `onnxruntime`); dev `pytest`, `ruff`. `requirements.txt` sinh bằng `uv export --no-hashes --no-dev` (có dòng `-e .`).
- `scripts/download_models.py`: tải zip theo stream (có tiến độ), kiểm SHA256 zip, chỉ giải nén `det_10g.onnx` vào `models/`, kiểm SHA256 file, xoá zip tạm; chạy lại thì bỏ qua nếu đã đúng hash. Chạy offline mà thiếu model → thông báo rõ cách tải/copy.
- Launcher (chạy được khi click đúp):
  - `Run_Windows.bat`: `cd /d "%~dp0"`; nếu chưa có `.venv` → `uv sync` (nếu có uv) hoặc `py -3 -m venv .venv` + `pip install -r requirements.txt`; nếu thiếu model → chạy script tải; `call .venv\Scripts\activate` → `python app.py`.
  - `Run_macOS.command`: `cd "$(dirname "$0")"`; tương tự với `.venv/bin/activate`; cần `chmod +x`. Lần đầu tải qua mạng: `xattr -dr com.apple.quarantine <thư_mục>` hoặc chuột phải → Open.
  - File `.bat` lưu CRLF, `.command` lưu LF (cấu hình `.gitattributes`).

---

## 9. Kiểm thử & tiêu chí hoàn thành

- `pytest -q` + `ruff check .` sạch.
- Orientation: ảnh tổng hợp EXIF 1/3/6/8 → đều ra thẳng; ép dọc → mọi ảnh ngang cùng một chiều; `keep` → không xoay.
- EXIF: ngày đọc trước khi bị xoá; fallback đúng thứ tự; đầu ra không còn EXIF/GPS, đọc lại không bị xoay đôi.
- Ánh xạ box CCW/CW: kiểm tra bằng toán (điểm/box đã biết).
- Blur: vùng mặt thay đổi mạnh, ngoài vùng không đổi; kernel lẻ; box sát mép ảnh không lỗi.
- Timestamp: nằm trong góc dưới-phải, chữ tiếng Việt không bị ô vuông.
- Batch: thư mục có file hỏng/không phải ảnh → lô chạy hết, report ghi `error`.
- Detector: tự bỏ qua nếu thiếu model; ảnh trống → 0 mặt; recall trên ảnh mặt người cần fixtures được phép (DECISIONS Q7).
- Folder picker: monkeypatch `sys.platform` kiểm tra đúng nhánh, chuẩn hoá đường dẫn.
- Benchmark trên `data_example/` bằng CLI: ghi s/ảnh, RAM peak, số mặt, số ảnh cần soát vào `docs/DECISIONS.md` (mục nhật ký đo).
- Chạy `qa-auditor` trước khi chốt mỗi tính năng.

---

## 10. Lộ trình

1. **Lõi + CLI + pytest** (Giai đoạn 0–5, report, batch, download_models).
2. **Gradio + launcher Windows**.
3. **macOS**: `.command`, CoreML EP, osascript — kiểm thử trên máy Mac thật.
4. **Lớp AI agent** (bản nháp ở `agent_layer/`, người dùng tự chép vào `.claude/`): skill `process-audit-photos` (dry-run → run → đọc report → tóm tắt; cấm sửa code khi chạy lô), hook `PreToolUse` chặn `Read` trên file ảnh ngoài `tests/fixtures/public/`.
