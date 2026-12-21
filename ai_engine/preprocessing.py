"""OpenCV preprocessing pipeline for hand-drawn floor plan photos and digital sketches.

Handles:
  1. Optional paper quadrilateral detection + homography deskew (camera photos).
  2. Illumination / shadow normalization (division by smooth background + CLAHE).
  3. Aspect-ratio-preserving letterbox resize to a canonical square canvas.
  4. Reversible coordinate mapping between canonical and original image spaces.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from ai_engine.schemas import PreprocessConfig, PreprocessResult


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 corner points as (top-left, top-right, bottom-right, bottom-left)."""
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1).reshape(-1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def detect_paper_quad(image_bgr: np.ndarray, min_area_ratio: float = 0.25) -> Optional[np.ndarray]:
    """Detect the dominant 4-corner sheet contour in a photographed sketch, if present."""
    h, w = image_bgr.shape[:2]
    img_area = float(h * w)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    edges = cv2.dilate(edges, kernel, iterations=1)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    for cnt in contours[:5]:
        area = cv2.contourArea(cnt)
        # Skip contours that cover nearly the entire frame (already flat digital plan)
        # or are too small to be a paper sheet.
        if area < min_area_ratio * img_area or area > 0.96 * img_area:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            # Guard against mistaking a black outer wall on a flat white digital plan
            # for a photographed paper sheet: a real sheet on a tabletop/surface must be
            # noticeably brighter inside the quad than the surrounding background.
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillConvexPoly(mask, approx, 255)
            inside_pixels = gray[mask == 255]
            outside_pixels = gray[mask == 0]
            if inside_pixels.size == 0 or outside_pixels.size == 0:
                continue
            mean_inside = float(inside_pixels.mean())
            mean_outside = float(outside_pixels.mean())
            if (mean_inside - mean_outside) < 25.0:
                continue
            return _order_quad_points(approx.reshape(4, 2).astype(np.float32))
    return None


def warp_paper_perspective(image_bgr: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Apply homography transform to rectify a tilted 4-corner paper region."""
    tl, tr, br, bl = quad
    width_top = np.linalg.norm(tr - tl)
    width_bottom = np.linalg.norm(br - bl)
    max_w = max(int(round(max(width_top, width_bottom))), 64)

    height_right = np.linalg.norm(tr - br)
    height_left = np.linalg.norm(tl - bl)
    max_h = max(int(round(max(height_right, height_left))), 64)

    dst = np.array(
        [[0, 0], [max_w - 1, 0], [max_w - 1, max_h - 1], [0, max_h - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(quad, dst)
    return cv2.warpPerspective(
        image_bgr,
        matrix,
        (max_w, max_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )


def normalize_sketch_illumination(
    image_bgr: np.ndarray,
    clip_limit: float = 2.0,
    grid_size: int = 8,
) -> np.ndarray:
    """Suppress uneven lighting/shadows on photographed paper while preserving line strokes."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    # Estimate smooth paper illumination background via large morphological closing + blur.
    bg_kernel_size = max(15, (min(gray.shape[:2]) // 20) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bg_kernel_size, bg_kernel_size))
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    background = cv2.GaussianBlur(background, (bg_kernel_size, bg_kernel_size), 0)

    # Divide foreground by estimated background to flatten shadows.
    normalized = cv2.divide(gray, np.maximum(background, 1), scale=255)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid_size, grid_size))
    enhanced = clahe.apply(normalized)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)


def letterbox_square(
    image_bgr: np.ndarray,
    target_size: int = 512,
    pad_value: int = 255,
) -> Tuple[np.ndarray, float, int, int]:
    """Resize preserving aspect ratio and center-pad onto a target_size x target_size canvas."""
    h, w = image_bgr.shape[:2]
    scale = float(target_size) / float(max(h, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=interp)

    pad_left = (target_size - new_w) // 2
    pad_right = target_size - new_w - pad_left
    pad_top = (target_size - new_h) // 2
    pad_bottom = target_size - new_h - pad_top

    canvas = cv2.copyMakeBorder(
        resized,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        borderType=cv2.BORDER_CONSTANT,
        value=(pad_value, pad_value, pad_value),
    )
    return canvas, scale, pad_left, pad_top


def preprocess_floorplan_array(
    image_bgr: np.ndarray,
    config: Optional[PreprocessConfig] = None,
    input_path: Optional[str] = None,
) -> Tuple[np.ndarray, PreprocessResult]:
    """Run full OpenCV preprocessing on an in-memory BGR image array."""
    cfg = config or PreprocessConfig()
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Input image is empty.")
    if image_bgr.ndim == 2:
        image_bgr = cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR)

    t0 = time.perf_counter()
    orig_h, orig_w = image_bgr.shape[:2]

    working = image_bgr
    perspective_corrected = False
    if cfg.auto_deskew:
        quad = detect_paper_quad(working, min_area_ratio=cfg.min_paper_area_ratio)
        if quad is not None:
            working = warp_paper_perspective(working, quad)
            perspective_corrected = True

    illumination_normalized = False
    if cfg.normalize_illumination:
        working = normalize_sketch_illumination(
            working,
            clip_limit=cfg.clahe_clip_limit,
            grid_size=cfg.clahe_grid_size,
        )
        illumination_normalized = True

    canonical_bgr, scale, pad_left, pad_top = letterbox_square(
        working,
        target_size=cfg.target_size,
        pad_value=cfg.pad_value,
    )
    elapsed = time.perf_counter() - t0

    meta = PreprocessResult(
        input_path=input_path,
        original_width=orig_w,
        original_height=orig_h,
        target_size=cfg.target_size,
        scale=scale,
        pad_left=pad_left,
        pad_top=pad_top,
        perspective_corrected=perspective_corrected,
        illumination_normalized=illumination_normalized,
        elapsed_sec=round(elapsed, 4),
    )
    return canonical_bgr, meta


def preprocess_floorplan_image(
    image_path: str | Path,
    config: Optional[PreprocessConfig] = None,
) -> Tuple[np.ndarray, PreprocessResult]:
    """Load a floor plan image from disk and run OpenCV preprocessing."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")
    # Support Unicode paths on Windows via np.fromfile + cv2.imdecode.
    raw = np.fromfile(str(path), dtype=np.uint8)
    image_bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError(f"Failed to decode image: {path}")
    return preprocess_floorplan_array(image_bgr, config=config, input_path=str(path))
