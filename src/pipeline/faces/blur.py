"""Stage 2c — irreversible face anonymization (KNOWLEDGE_BASE §3.4, DECISIONS Q1/Q2).

Expanded asymmetric region -> soft elliptical mask -> double Gaussian blur blended with the flat
mean colour (or pixelate). Works in place on an RGB/BGR uint8 array; channel order is irrelevant.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..config import BlurConfig


def odd(n: int) -> int:
    n = int(n)
    return n if n % 2 == 1 else n + 1


def expand_box(
    box: tuple[float, float, float, float], width: int, height: int, cfg: BlurConfig
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    ex1 = max(0, int(np.floor(x1 - bw * cfg.pad_x)))
    ey1 = max(0, int(np.floor(y1 - bh * cfg.pad_top)))
    ex2 = min(width, int(np.ceil(x2 + bw * cfg.pad_x)))
    ey2 = min(height, int(np.ceil(y2 + bh * cfg.pad_bottom)))
    return ex1, ey1, ex2, ey2


def blur_region(arr: np.ndarray, box: tuple[float, float, float, float], cfg: BlurConfig) -> None:
    """Anonymize one face region of `arr` in place."""
    height, width = arr.shape[:2]
    x0, y0, x1, y1 = expand_box(box, width, height, cfg)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return
    roi = arr[y0:y1, x0:x1]
    rh, rw = roi.shape[:2]
    min_side = max(1, min(rw, rh))
    strength = int(np.clip(cfg.strength, 1, 100))

    mask = np.zeros((rh, rw), np.uint8)
    cv2.ellipse(
        mask,
        (rw // 2, rh // 2),
        (max(1, int(rw * 0.48)), max(1, int(rh * 0.48))),
        0, 0, 360, 255, -1, cv2.LINE_AA,
    )
    k_mask = odd(max(9, min_side // 8))
    alpha = (cv2.GaussianBlur(mask, (k_mask, k_mask), 0).astype(np.float32) / 255.0)[..., None]

    if cfg.mode == "pixelate":
        d = int(np.clip(strength // 3, 8, 40))
        small = cv2.resize(roi, (max(1, rw // d), max(1, rh // d)), interpolation=cv2.INTER_LINEAR)
        anon = cv2.resize(small, (rw, rh), interpolation=cv2.INTER_NEAREST)
    else:
        k = odd(int(np.clip(odd(min_side // 3), 51, 301)))
        anon = cv2.GaussianBlur(cv2.GaussianBlur(roi, (k, k), 0), (k, k), 0)
        mean = cv2.mean(roi, mask)[:3]
        flat = np.empty_like(roi)
        flat[:] = np.array(mean, dtype=np.float32).round().astype(np.uint8)
        fw = float(np.clip(0.45 + strength / 220.0, 0.45, 0.88))
        anon = cv2.addWeighted(anon, 1.0 - fw, flat, fw, 0)

    blended = anon.astype(np.float32) * alpha + roi.astype(np.float32) * (1.0 - alpha)
    arr[y0:y1, x0:x1] = np.clip(blended + 0.5, 0, 255).astype(np.uint8)


def blur_faces(arr: np.ndarray, boxes: list[tuple[float, float, float, float]], cfg: BlurConfig) -> None:
    for box in boxes:
        blur_region(arr, box, cfg)
