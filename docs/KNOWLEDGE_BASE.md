# KNOWLEDGE BASE — Kinh nghiệm & bài học

> Rút gọn và hợp nhất từ `handoff/01_KNOWLEDGE_BASE.md`, `handoff/02_TECH_SPEC.md`, `handoff/CLAUDE.md` (dự án cũ **AutoPhoto**, C++/Qt/OpenCV, 06–07/2026, cùng nghiệp vụ) và các skill hiện tại.
> Mỗi mục ghi rõ: **[Kiểm chứng]** = số liệu đã chạy ổn ở dự án cũ; **[Bẫy]** = lỗi đã gặp, không lặp lại; **[Áp dụng]** = cách làm ở dự án này.

---

## 0. Nghiệp vụ

- Đánh giá viên chụp toàn bộ buổi kiểm toán nhà xưởng bằng điện thoại: 200–300 ảnh/lô (có lúc 500), 12MP+ (~4032×3024), JPEG hoặc HEIC (iPhone).
- Việc cần làm cố định: xoay chuẩn hướng → che mặt → đóng dấu ngày → nén → xuất thư mục mới.
- Ảnh thuộc NDA: xử lý offline 100%. **Với bài toán riêng tư, sót mặt (false negative) nguy hiểm hơn che nhầm (false positive).**
- Máy mục tiêu: i5 Gen 11, 16 GB RAM, không GPU, HDD. Yêu cầu: < 1.5 s/ảnh, RAM < 500 MB, máy không đơ.

## 1. Vì sao bỏ app native (C++/Qt)

[Bẫy] ~25/60 commit của dự án cũ chỉ để sửa build/đóng gói, cuối cùng bỏ hẳn:
- GitHub Actions 3 nền tảng (318 dòng workflow) không bao giờ ổn định.
- Windows: vcpkg build OpenCV rất lâu, lỗi Ninja + MSVC, thiếu DLL khi chạy.
- macOS: `macdeployqt`/`dylibbundler` sai thứ tự; không ký/notarize được nếu không có Apple Developer ($99/năm) → Gatekeeper chặn.
- Từng commit nhầm binary build lên git → máy khác pull về hỏng file.

[Áp dụng] Python + venv/uv + Gradio localhost + launcher 1-click. **Không commit** `.venv/`, thư mục build, model lớn, ảnh khách hàng. Mọi chi phí trước đây nằm ở toolchain, không ở thuật toán.

## 2. Xoay ảnh (Orientation) — kiến thức quan trọng nhất

### 2.1 Sự thật về EXIF Orientation trên điện thoại
Cảm biến luôn ghi pixel theo chiều ngang (vd 4032×3024); hướng thật nằm ở tag `Orientation` (0x0112) theo gia tốc kế:

| Cách cầm máy | EXIF | Để thẳng cần |
|---|---|---|
| Dọc bình thường | 6 | xoay 90° CW |
| Ngang, xoay máy ngược chiều kim đồng hồ | 1 | không làm gì |
| Ngang, xoay máy theo chiều kim đồng hồ | 3 | xoay 180° |
| Dọc lộn ngược (hiếm) | 8 | xoay 90° CCW |

Người dùng cầm ngang trái/phải ngẫu nhiên → EXIF 1 hoặc 3. Sau `exif_transpose`, **cả hai đều thành ảnh ngang thuận** (trần trên, sàn dưới). Không cần AI đoán góc.

### 2.2 Kịch bản đã chốt từ dự án cũ
- Ảnh từ điện thoại **luôn có EXIF**. Ảnh không EXIF (vd đã qua Zalo/Messenger) → chỉ cảnh báo `needs_review`, **không** xây thuật toán đoán hướng.

### 2.3 Bẫy
- [Bẫy] Heuristic cũ `shouldIgnoreExifRotation()` ("EXIF đòi xoay 90° mà pixel đã ngang thì bỏ qua EXIF") **sai với ảnh dọc chuẩn** (pixel luôn ngang + EXIF 6) → ảnh dọc nằm nghiêng. [Áp dụng] Tin EXIF theo chuẩn.
- [Bẫy] Lưu file mà vẫn giữ EXIF Orientation = 6 sau khi đã xoay pixel → trình xem ảnh xoay thêm lần nữa. [Áp dụng] Xuất không kèm EXIF.
- [Bẫy] OpenCV `imread` áp EXIF tuỳ cờ (`IMREAD_COLOR` có, `IMREAD_UNCHANGED`/`IGNORE_ORIENTATION` không) → preview và xuất file lệch nhau. [Áp dụng] **Một đường đọc duy nhất**: Pillow + `exif_transpose`.
- [Bẫy] Chụp chĩa thẳng xuống sàn / lên trần: gia tốc kế không phân định → EXIF ngẫu nhiên. Chấp nhận, để người soát.
- [Bẫy] **Ép xoay dọc trước khi detect** → người trong ảnh nằm nghiêng 90° → detector sót mặt. [Áp dụng] Detect trên góc nhìn thẳng, đổi toạ độ sang ảnh đã xoay (SPEC §2, đã được duyệt).
- Quy ước UI cũ: ảnh lớn = kết quả đã xử lý, thumbnail = ảnh gốc để so sánh.

## 3. Nhận diện & che khuôn mặt

### 3.1 Model đã dùng ở dự án cũ
- **YuNet** `face_detection_yunet_2023mar.onnx` (232 KB) qua `cv2.FaceDetectorYN` (cần OpenCV ≥ 4.8): nhanh, nhẹ, CPU tốt; **yếu** với mặt nghiêng/nhỏ/đeo khẩu trang/đội mũ bảo hộ.
- Haar frontal + profile (+ bản lật gương): tăng recall nhưng **rất nhiều false positive** (máy móc, hoa văn, thùng hàng).
- [Áp dụng] Dự án này dùng **SCRFD 10g** (mạnh hơn hẳn với mặt nhỏ/nghiêng/che một phần). YuNet chỉ là phương án dự phòng nhẹ nếu SCRFD quá chậm trên máy mục tiêu (chưa triển khai). Không dùng Haar/MTCNN.
- ⚠️ Model pretrained InsightFace có **giấy phép phi thương mại**.
- Phương án dự phòng tương lai cho mặt đeo khẩu trang/mũ: detector người/đầu rồi che vùng đầu.

### 3.2 Thông số detection đã kiểm chứng (YuNet)
- [Kiểm chứng] Downscale cạnh dài 1200 → **640 px** giảm inference từ ~2.5–3 s xuống ~0.6–0.8 s/ảnh; map box về ảnh gốc; **blur luôn trên full-res**.
- `nms = 0.35`, `top_k = 5000`; bỏ box cạnh < `max(24, longest/120)`.
- Gộp box giữa các detector: `IoU > 0.25` hoặc `giao / diện tích box nhỏ > 0.45`.
- [Bẫy] Slider "Detection Sensitivity" 0–100% thực chất là **score threshold** → sensitivity cao lại bắt **ít** mặt hơn. [Áp dụng] Đặt tên rõ "Ngưỡng tin cậy".
- [Áp dụng] SCRFD: threshold 0.35 (0.20–0.60), `det_size` 1024 + tiling cho ảnh > 2000 px. Đánh đổi tốc độ ↔ recall phải **đo trên lô thật** trước khi chốt.

### 3.3 Bộ lọc false positive của dự án cũ — và vì sao KHÔNG mang sang
Dự án cũ sửa được ảnh `back.jpg` (2–5 FP → 0) bằng: lọc kích thước (`area/ảnh ∈ [0.001, 0.60]`, `w/h ∈ [0.3, 3.0]`), cross-check Haar với YuNet (`IoU > 0.15`), lọc màu da HSV (ROI nới 30%, `H∈[0,50]∪[170,180]`, `S∈[40,170]`, `V∈[80,255]`, giữ nếu ≥ 0.15; bỏ hết nếu trung bình < 0.20).

[Bẫy] Với bài toán riêng tư, luật "bỏ hết nếu trung bình da < 20%" có thể **xoá luôn mặt thật**. Lọc màu da hỏng với khẩu trang, mũ bảo hộ, kính, đèn vàng/sodium trong xưởng, ảnh thiếu sáng, da tối.
[Áp dụng] Không dùng lọc màu da / Haar. Chỉ lọc kích thước tối thiểu (nới hơn) + **luôn có bước soát tay** (contact sheet, `needs_review`).

### 3.4 Thuật toán che mặt đã tinh chỉnh (privacy mask "rất mạnh", strength 100)
[Kiểm chứng]
- Nới vùng che: trái/phải **+45%** chiều rộng box, trên **+52%** (tóc/trán), dưới **+42%** (cằm/cổ).
- Mặt nạ **oval** bán trục 0.48 × vùng; viền mềm bằng Gaussian `max(9, (min_side // 8) | 1)`.
- Gaussian: kernel `clamp((min_side // 3) | 1, 51, 301)`, **blur 2 lần**, rồi trộn với **màu trung bình phẳng** của vùng, trọng số `clamp(0.45 + strength/220, 0.45, 0.88)` → không thể khôi phục.
- Pixelate: `divisor = clamp(strength/3, 8, 40)`, thu INTER_LINEAR, phóng INTER_NEAREST.
- Trộn vào ảnh theo alpha của mặt nạ oval → không lộ khung chữ nhật.
- So với SPEC v1 (nới 15%, kernel `max(15, (min(w,h)//3)|1)`): công thức cũ mạnh hơn rõ rệt → xem DECISIONS Q1/Q2.

## 4. Đóng dấu ngày giờ

[Kiểm chứng] Dự án cũ: text tuỳ chỉnh + dòng thời gian, chọn màu/font/cỡ/4 góc hoặc X/Y; scale `max(1, height/1000)`, lề `20·scale`, giãn dòng `10·scale`, viền đen dày `max(1, 2·scale)`; mặc định `dd/MM/yyyy` + `HH:mm:ss`.

[Bẫy]
1. Lấy ngày từ ngày tạo/sửa file là **sai** (copy USB/Zalo/AirDrop đổi ngày). Phải đọc **EXIF `DateTimeOriginal` (0x9003)**, fallback có cảnh báo.
2. Font hệ thống (`Arial`) không di động và nhiều font thiếu dấu tiếng Việt → font `.ttf` đóng gói trong `assets/fonts/`.
3. Đóng dấu phải **sau** xoay cuối cùng và **sau** blur.

[Áp dụng] Theo SPEC: cỡ chữ theo % chiều rộng (2.5–3.5%), lề 3%, góc dưới-phải, vàng + viền đen. Font `Roboto-Bold.ttf` v2.138 (Apache-2.0, đã kiểm đủ glyph tiếng Việt: Đ đ ệ ữ ơ Ư ă â ê ô ấ ầ ẩ ẫ ậ). Nguồn: `github.com/googlefonts/roboto/releases/download/v2.138/roboto-unhinted.zip`, SHA256 `2ca2b3bfc2c2d43fa8f2b7227982d735fd537ecf113a4c56cc2d292bcc3106c8`. (Bản Roboto mới trên Google Fonts là variable font, không còn file static `Roboto-Bold.ttf`.)

## 5. Nén & định dạng

[Kiểm chứng] Bảng map slider nén 0–100 → (quality, tỉ lệ resize) của dự án cũ, đạt giảm ≥ 50% dung lượng ở mức 50:

| Mức L | quality | resize |
|---|---|---|
| 0 | 95 | 1.00 |
| 1–25 | `95 − 0.4·L` | 1.00 |
| 26–50 | `85 − 0.6·(L−25)` | `1.0 − 0.006·(L−25)` |
| 51–75 | `70 − 0.8·(L−50)` | `0.85 − 0.006·(L−50)` |
| 76–100 | `50 − 1.2·(L−75)` | `0.70 − 0.008·(L−75)` |

Kẹp quality ∈ [20, 95], resize ∈ [0.30, 1.0]. [Áp dụng] Dự án này theo SPEC đơn giản hơn: cạnh dài ≤ 1920 + quality 80 (dễ hiểu cho người dùng). Bảng trên giữ làm tham khảo.

[Bẫy] Ghi JPG tạm rồi đọc lại để nén → mất dữ liệu 2 lần + tốn I/O. [Áp dụng] Encode một lần.
[Bẫy] Truyền EXIF gốc khi lưu → còn Orientation, **GPS** (lộ vị trí nhà xưởng) và **thumbnail EXIF chưa che mặt**. [Áp dụng] Không truyền EXIF.

## 6. Hiệu năng

[Kiểm chứng] Ban đầu 4–5 s/ảnh (500 ảnh = 37 phút), CPU 80–100%, RAM vài GB. Đã sửa:

| Nguyên nhân | Cách sửa |
|---|---|
| Detect trên ảnh 4000×3000 | Downscale để detect, map box về gốc |
| Nạp lại model mỗi lần | Nạp **một lần** mỗi worker (Python: `initializer` của `ProcessPoolExecutor`) |
| Đọc nhiều ảnh cùng lúc → RAM vọt | Pipeline có giới hạn (queue capacity 1), giải phóng ngay sau khi ghi. Peak ≈ 68 MB (một ảnh 12MP giải nén ≈ 34–37 MB) |
| OpenCV chiếm hết core | Giới hạn luồng (`setNumThreads`), nghỉ ngắn giữa ảnh → máy không đơ, thân thiện HDD |
| Detect lại cùng ảnh khi xem qua lại | Cache theo `(path, threshold)` (chỉ cần nếu có preview tương tác) |
| `net.forward()` dùng chung ngoài mutex | Không an toàn đa luồng → Python: **mỗi process một session**, không chia sẻ |

[Áp dụng] SPEC §3.6: process pool 1–4 worker, cửa sổ trượt, worker nhận đường dẫn và trả dict nhỏ, `cv2.setNumThreads(1)`, chia `intra_op_num_threads`, đo thời gian từng bước. Ước tính RAM: ảnh 48MP RGB ≈ 144 MB → 2 worker vẫn dưới 500 MB, 4 worker có thể vượt với ảnh 48MP.

## 7. Bài học UI (Gradio)

- Công cụ xử lý hàng loạt, không phải landing page: nền sáng, chữ tối, accent teal.
- Mỗi tính năng có công tắc bật/tắt riêng; tắt thì vô hiệu hoá cấu hình con.
- Start / Pause / Stop một chỗ + tiến độ + đếm thành công/lỗi.
- [Bẫy] Progress bar không cập nhật do cập nhật UI từ worker thread sai → dùng generator `yield` / `gr.Progress`.
- [Bẫy] Đường dẫn `/C:/...` do chuyển `file:///` sai → `pathlib.Path` + chuẩn hoá đầu vào.
- [Bẫy] Panel cấu hình dài, scrollbar đè nội dung → chia `gr.Tab`/`gr.Accordion`.
- Không thêm nút xoay tay (người dùng đã yêu cầu bỏ).
- [Bẫy] Upload 300 ảnh qua `gr.File` copy cả lô vào temp → dùng ô đường dẫn + nút chọn thư mục theo OS.
- [Bẫy] `tkinter` trong callback Gradio trên macOS → crash `NSWindow` (luồng chính). Windows: chạy tkinter trong subprocess; macOS: `osascript`.

## 8. Đa nền tảng

- Luôn `pathlib.Path`; không hardcode `C:\`, `/Users/`; không font/đường dẫn hệ thống.
- Tên file Unicode tiếng Việt: đọc bằng Pillow; nếu buộc dùng OpenCV thì `np.fromfile` + `cv2.imdecode` (không `cv2.imread` trên Windows).
- macOS: file `.command` cần `chmod +x`; tải qua mạng bị quarantine → `xattr -dr com.apple.quarantine` hoặc chuột phải → Open.
- Ký tự xuống dòng: `.bat` CRLF, `.command`/`.sh` LF.
- ONNX Runtime: CoreML EP có sẵn trong bản `onnxruntime` cho macOS; CUDA cần `onnxruntime-gpu` (không cài chung với `onnxruntime`).
- Không dùng gói pip `insightface` (cần MSVC Build Tools trên Windows).

## 9. Quy tắc làm việc với AI agent (đã chứng minh hiệu quả)

- Duy trì bộ nhớ dự án (CLAUDE.md) + PLAN.md dạng nhiệm vụ đánh số + checkbox, cập nhật sau mỗi nhiệm vụ.
- Không tuyên bố "xong" khi chưa: `pytest`, chạy CLI trên bộ ảnh test, ghi số liệu (s/ảnh, RAM peak).
- File test tạm ghi vào thư mục temp hệ thống, không xả vào thư mục dữ liệu (từng có rác `orientfix*`).
- Bộ ảnh regression cố định: ảnh lớn, ảnh **không có mặt nhưng dễ FP** (`back.jpg`), ảnh có mặt — chỉ ảnh được phép chia sẻ, đặt ở `tests/fixtures/`.
- **AI không dùng công cụ Read/xem ảnh** trong input/output của người dùng — chỉ chạy script và đọc `report.csv`/log chữ.
- Khi chạy lô thật: không sửa code giữa chừng; lỗi → báo cáo, đề xuất, chờ đồng ý.
