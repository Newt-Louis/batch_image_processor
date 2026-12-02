# Technical Specification: Field Photo Processor

## 1. Objective
Process batches of 200-300 raw smartphone photos captured during factory audits completely offline.

## 2. Processing Pipeline (Strict Execution Order)

### Stage 1: Orientation Normalization & Uniform Portrait
1. **EXIF Normalization:** Apply `PIL.ImageOps.exif_transpose(img)` to bake camera sensor orientation into pixel data and strip orientation EXIF tags. This guarantees all landscape shots (whether phone was tilted left or right) have the ceiling at the top and floor at the bottom.
2. **Uniform Landscape-to-Portrait Rotation:**
   - Check `if img.width > img.height:`
   - Rotate uniformly by a configurable direction (default: `90° CCW` via `img.rotate(90, expand=True)` so top of scene sits on the left edge; allow toggle to `90° CW`).

### Stage 2: Robust Face Detection & Anonymization
- **Target faces:** Distant/small faces, 1/3 side-profile faces, partially occluded faces, and **masked faces**.
- **Model:** SCRFD (`det_10g.onnx` from InsightFace `buffalo_l` or standalone ONNX) running on `onnxruntime`.
- **Hardware Providers (Priority Order):**
  `["CUDAExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider"]`
- **Detection Strategy:**
  - Use a lower confidence threshold (default `0.35`, user-adjustable `0.20 - 0.60`) to minimize missed distant/masked faces.
  - Optional tiling or multi-scale inference for high-resolution images (>2000px) so small background faces are caught.
- **Blurring:**
  - Expand bounding box by 15% padding on all sides (clamped to image bounds) to cover chin/forehead/hairline.
  - Apply strong Gaussian Blur (kernel size proportional to face box size) or elliptical blur mask for cleaner edges.

### Stage 3: Bottom-Right Timestamp Watermark
- **Source Date:** Configurable in UI:
  1. Auto-extract `DateTimeOriginal` from original EXIF (must read BEFORE Stage 1 strips EXIF).
  2. Manual override date string (e.g., `DD/MM/YYYY`) applied to the entire batch.
- **Rendering:**
  - Font: Load bundled `assets/fonts/Roboto-Bold.ttf` via relative `pathlib.Path`.
  - Dynamic font scaling: ~2.5% to 3.5% of image width.
  - Position: Bottom-right corner with 3% margin.
  - Readability: Yellow/White text with dark stroke/outline (`stroke_width`) so it remains legible on bright or dark backgrounds.

### Stage 4: Compression & Output
- Resize if longest edge exceeds `max_dimension` (default `1920px`, preserve aspect ratio).
- Save as JPEG (`quality=80`, `optimize=True`) or WebP into output directory, preserving original filenames (e.g., `<input_dir>_processed/`).
- Strip all remaining EXIF/GPS metadata from final output for factory privacy.

## 3. User Interface (Gradio Local Web App)
- Launch locally (`127.0.0.1`, `inbrowser=True`, `share=False` strictly enforced).
- Controls:
  - Input folder path + native "Browse Folder" button.
  - Output folder path (auto-suggested).
  - Rotation direction (`90° CCW` / `90° CW` / `Keep Original`).
  - Timestamp mode (`Auto EXIF Date` / `Custom Date`) + date text input.
  - Face detection sensitivity slider + Max output dimension + JPEG quality.
- Feedback:
  - Real-time `gr.Progress()` bar across 200-300 images.
  - Summary log (processed count, total faces blurred, skipped/error files).
  - `gr.Gallery` preview of processed images for fast visual QA.