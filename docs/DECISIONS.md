# DECISIONS — Quyết định đã chốt & câu hỏi còn mở

> Ưu tiên cao nhất khi có mâu thuẫn giữa các tài liệu. Cập nhật mỗi khi người dùng chốt thêm.

## A. Đã chốt (02/12/2026)

| # | Quyết định | Nguồn |
|---|---|---|
| D1 | Thứ tự đầu ra giữ đúng 4 giai đoạn `Orient → Faces → Timestamp → Compress`. Riêng bước **phát hiện** mặt chạy trên góc nhìn thẳng (xoay ngược bản tạm), rồi đổi toạ độ sang ảnh đã ép dọc; làm mờ trên ảnh đã ép dọc. | Người dùng duyệt |
| D2 | Bản cài mặc định dùng `onnxruntime` (CPU; macOS có CoreML). GPU NVIDIA là extra tuỳ chọn `onnxruntime-gpu`. | Người dùng duyệt |
| D3 | Có CLI `python -m pipeline run ...` và `report.csv` (+ contact sheet, `needs_review`) như trong handoff. | Người dùng duyệt |
| D4 | Hỗ trợ đọc **HEIC/HEIF** qua `pillow-heif` (dependency bắt buộc). Đầu ra luôn JPEG/WebP. | Người dùng duyệt |
| D5 | `.gitignore` được mở rộng theo đề xuất (xem mục C). | Người dùng duyệt |
| D6 | Python `>=3.11` (CLAUDE.md ghi 3.11+, mô tả Project ghi 3.12+; lấy mức thấp hơn để tương thích). | Đề xuất, chưa phản đối |
| D7 | Detector SCRFD `det_10g.onnx` tự giải mã bằng `onnxruntime`, không dùng gói pip `insightface`. SHA256 đã ghim trong SPEC §3.2. | SPEC + kiểm tra file thật |
| D8 | Font `assets/fonts/Roboto-Bold.ttf` (Roboto v2.138, Apache-2.0) commit vào repo. Thư mục `windows&macos/assets/fonts/` (đang trống) bỏ đi. | Quy tắc CLAUDE.md |
| D9 | Thư mục, launcher, tên file theo skill hiện tại: `src/pipeline`, `src/ui`, `Run_Windows.bat`, `Run_macOS.command` (không dùng tên `Chay_Tool`/`src/autophoto` của handoff). | CLAUDE.md + skill |
| D10 | Đầu ra giữ nguyên tên file gốc (đổi đuôi theo định dạng), không đổi tên theo mẫu `{index}_{stem}` của handoff. | SPEC v1 |
| D11 | Ngày đóng dấu: `DateTimeOriginal` → `DateTime` (IFD0) → mtime file; mỗi lần fallback ghi cảnh báo + `needs_review`. Có chế độ ngày tuỳ chỉnh cho cả lô. | SPEC v1 + handoff |
| D12 | Không dùng Haar, MTCNN, lọc màu da. Ưu tiên recall + soát tay. | KB §3.3 |
| D13 | AI agent không đọc/xem ảnh trong `data_example/`, `input/`, `output/`, `*_processed/`; chỉ chạy script và đọc report/log. | CLAUDE.md luật 5 + handoff |

## B. Đã chốt thêm (02/12/2026, người dùng: "tất cả đề xuất đều tốt")

| # | Quyết định |
|---|---|
| Q1 | Vùng che nới bất đối xứng của dự án cũ: ngang +45%, trên +52%, dưới +42% (cấu hình được). |
| Q2 | Làm mờ kiểu dự án cũ: mặt nạ oval viền mềm, Gaussian 2 lần kernel `clamp((min_side//3)\|1, 51, 301)`, trộn màu phẳng; có chế độ pixelate. |
| Q3 | Mặc định chỉ ngày `DD/MM/YYYY`; tuỳ chọn thêm giờ:phút và một dòng chữ phía trên. |
| Q4 | Ảnh đầu ra không chứa EXIF (chỉ giữ ICC profile màu). |
| Q5 | Dự án dùng cho cá nhân, phi thương mại → giấy phép InsightFace phù hợp. |
| Q6 | `CLAUDE.md`, `.claude/`, `handoff/`, `agent_layer/` đều nằm trong `.gitignore` (dự án cá nhân, không chia sẻ). |
| Q7 | Chưa có ảnh mặt người không-NDA trong repo. Bộ test dùng ảnh tổng hợp; detector được kiểm tra trên ảnh mẫu công khai của InsightFace (`t1.jpg`, 6/6 mặt) ngoài repo và trên `data_example/` bằng CLI (không mở ảnh). |
| Q8 | Chỉ che mặt người ở giai đoạn này (không che logo/màn hình). |
| Q9 | Chữ ngày nằm ngang theo khung ảnh đầu ra. |
| D14 | Mặc định dò mặt: `det_size=1024` + chia ô 2×2 cho ảnh > 2000 px (bắt nhiều mặt nhất trong benchmark mục D, vẫn ≈1.5 s/ảnh trên VM 2 nhân). |
| D15 | Detector nhận **RGB** trực tiếp (mạng SCRFD cần RGB; InsightFace đổi BGR→RGB bên trong) → không đổi kênh lần nào. Tắt `enable_cpu_mem_arena` của ONNX Runtime. |
| D16 | Ràng buộc phiên bản: `gradio>=6,<7`; `opencv-python-headless<5.1` (5.1 chỉ có wheel macOS 15+). `onnxruntime` 1.32 chỉ có wheel macOS **Apple Silicon, macOS 14+** → máy Mac Intel không được hỗ trợ. |
| D17 | Mục tiêu RAM điều chỉnh: **≤ 500 MB mỗi worker** (mặc định 2 worker ≈ 1.1 GB tổng). Mục tiêu cũ "< 500 MB cả ứng dụng" không khả thi với SCRFD 1024; nếu cần, đặt `workers=1` hoặc `det_size=640`. |
| D18 | `requirements.txt` có dòng `-e .` (cài chính dự án) để `python -m pipeline` chạy được cả khi cài bằng pip. |

## C. `.gitignore` đề xuất (áp dụng khi dựng khung dự án)

```
# Python / môi trường
.venv/
__pycache__/
*.py[cod]
.pytest_cache/
.ruff_cache/
*.egg-info/
build/
dist/

# IDE / hệ điều hành
.idea/
.vscode/
.DS_Store
._*
Thumbs.db
desktop.ini

# Model (tải bằng scripts/download_models.py)
models/*.onnx
models/*.zip

# Ảnh NDA — tuyệt đối không commit
input/
output/
samples/
data_example/
Outputs/
*_processed/
review/
tests/fixtures/private/

# Ảnh lạc ở bất kỳ đâu (ngoại lệ: fixtures được phép)
*.jpg
*.jpeg
*.JPG
*.JPEG
*.heic
*.HEIC
*.heif
*.png
*.webp
!tests/fixtures/public/**

# Tài liệu bàn giao nội bộ
handoff/

# Log & báo cáo chạy lô
*.log
report.csv
```

(Bản đang dùng: xem file `.gitignore` ở gốc dự án.)

## D. Nhật ký đo hiệu năng

Máy đo: VM Linux 2 nhân / 4 GB trên máy người dùng (không phải i5 Gen 11 mục tiêu — cần đo lại trên Windows thật).
Tập đo: 31 ảnh (mỗi ảnh thứ 8) của `data_example/Kon-Tum-Garment-Origin` (4080×3060), 2 worker. `s/ảnh` = thời gian thực chia số ảnh.

| Ngày | Cấu hình | s/ảnh | Mặt tìm được | Cần soát | Detect TB (ms/ảnh/worker) |
|---|---|---|---|---|---|
| 02/12/2026 | 640, không chia ô | 0.26 | 31 | 5 | 265 |
| 02/12/2026 | 1024, không chia ô | 0.40 | 33 | 2 | 553 |
| 02/12/2026 | 1280, không chia ô | 0.54 | 34 | 3 | 824 |
| 02/12/2026 | 640 + chia ô | 0.69 | 42 | 8 | 1077 |
| 02/12/2026 | **1024 + chia ô (mặc định)** | **1.47** | **46** | 4 | 2633 |

- RAM đỉnh mỗi worker (1024 + chia ô): 616 MB → **495 MB** sau tối ưu (D15); tiến trình chính 86 MB.
- Quét thử 248 ảnh: 248 có `DateTimeOriginal`; Orientation 1: 196, 6: 22, 8: 28, 3: 2; 0 lỗi.
- Mặt bắt thêm khi chia ô chủ yếu ở ảnh đông người, điểm 0.35–0.6 → người dùng cần soát contact sheet để xác nhận không che nhầm/sót.
- Bản kết quả mẫu 31 ảnh: `data_example/Kon-Tum-Garment-Origin_processed_mau31/` (đã gitignore).

## E. Kiểm tra QA (qa-auditor, 02/12/2026)

Đạt: thứ tự pipeline, đọc EXIF trước `exif_transpose`, ánh xạ box CCW/CW (khớp pixel), không đổi kênh màu, đầu ra không EXIF/XMP/GPS, không đường dẫn riêng hệ điều hành, tkinter chỉ trong subprocess trên Windows, osascript trên macOS, 127.0.0.1 + `share=False` + tắt analytics, file hỏng không làm dừng lô, spawn có guard.

Lỗi đã sửa (có test hồi quy `tests/test_qa_regressions.py`):
1. Comment JPEG (`im.info["comment"]`) lọt sang ảnh đầu ra → xoá `img.info` trước khi lưu.
2. ICC profile CMYK/Gray gắn vào ảnh RGB → chỉ giữ profile RGB.
3. PNG xám 16-bit ra trắng toàn bộ → tự scale về 8-bit.
4. Một worker sập làm hỏng cả lô → nạp thử model trước khi tạo worker; worker sập thì các ảnh còn lại ghi `error`, lô vẫn kết thúc và có report.
5. macOS/Windows không phân biệt hoa thường: `…/photos` và `…/Photos` có thể ghi đè ảnh gốc → so sánh bằng `samefile` + casefold trên mọi thư mục cha.
6. Thêm: từ chối ghi vào thư mục đã có ảnh mà không phải do công cụ tạo (file đánh dấu `.field_photo_processor_output`); nút Tạm dừng hoạt động cả khi quét thử; Gradio tự xoá ảnh xem trước trong thư mục tạm (`delete_cache`); launcher chỉ coi là đã cài khi có `.venv/.fpp_installed` (tự sửa lần cài dở); `.python-version` = 3.12.

Còn mở (cần máy thật):
- `Run_macOS.command` cần quyền thực thi: trên Mac chạy `chmod +x Run_macOS.command`; khi commit git: `git add --chmod=+x Run_macOS.command`.
- CoreML với kích thước đầu vào thay đổi chưa được thử trên Mac thật; nếu lỗi/chậm có thể cần ép CPU.
- Tốc độ/RAM trên i5 Gen 11 Windows chưa đo (chỉ đo trên VM 2 nhân: 1.48 s/ảnh, 474 MB/worker).
