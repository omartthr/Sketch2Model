"""Pure-Python CubiCasa5K SVG (`model.svg`) parser producing semantic masks,
junction heatmaps, and ground-truth PlanGraphs.

Semantic class indices:
  0: background
  1: wall
  2: door
  3: window
  4: room_interior
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ai_engine.schemas import PlanGraph
from ai_engine.vectorizer import VectorizeConfig, vectorize_masks


CLASS_NAMES: Dict[int, str] = {
    0: "background",
    1: "wall",
    2: "door",
    3: "window",
    4: "room",
}


@dataclass
class CubiCasaSample:
    """Parsed ground-truth targets for a single CubiCasa5K floor plan."""

    image_id: str
    width: int
    height: int
    semantic_mask: np.ndarray  # (H, W) uint8 in {0, 1, 2, 3, 4}
    junction_heatmap: np.ndarray  # (H, W) float32 in [0, 1]
    plan_graph: Optional[PlanGraph]


def _strip_ns(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def _parse_points_attr(points_str: str) -> List[Tuple[float, float]]:
    """Parse SVG polygon/polyline `points` attribute into (x, y) tuples."""
    nums = [float(v) for v in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", points_str)]
    return [(nums[i], nums[i + 1]) for i in range(0, len(nums) - 1, 2)]


def parse_svg_dimensions(root: ET.Element) -> Tuple[int, int]:
    """Read (width, height) from SVG viewBox or width/height attributes."""
    viewbox = root.attrib.get("viewBox") or root.attrib.get("viewbox")
    if viewbox:
        parts = [float(x) for x in re.split(r"[\s,]+", viewbox.strip()) if x]
        if len(parts) == 4 and parts[2] > 0 and parts[3] > 0:
            return int(round(parts[2])), int(round(parts[3]))
    w_str = re.sub(r"[^0-9.]", "", root.attrib.get("width", "512"))
    h_str = re.sub(r"[^0-9.]", "", root.attrib.get("height", "512"))
    return int(round(float(w_str or 512))), int(round(float(h_str or 512)))


def _direct_and_safe_polygons(
    elem: ET.Element,
    skip_classes: Sequence[str] = (),
) -> List[List[Tuple[float, float]]]:
    """Collect polygons under `elem`, skipping sub-groups whose class matches `skip_classes`."""
    polys: List[List[Tuple[float, float]]] = []
    skip_set = set(skip_classes)

    def _walk(node: ET.Element) -> None:
        for child in list(node):
            tag = _strip_ns(child.tag).lower()
            if tag == "g":
                tokens = set(child.attrib.get("class", "").split())
                if skip_set.intersection(tokens):
                    continue
                _walk(child)
            elif tag in ("polygon", "polyline"):
                pts = _parse_points_attr(child.attrib.get("points", ""))
                if len(pts) >= 3:
                    polys.append(pts)
            elif tag == "rect":
                x = float(child.attrib.get("x", 0.0))
                y = float(child.attrib.get("y", 0.0))
                rw = float(child.attrib.get("width", 0.0))
                rh = float(child.attrib.get("height", 0.0))
                if rw > 0 and rh > 0:
                    polys.append([(x, y), (x + rw, y), (x + rw, y + rh), (x, y + rh)])

    _walk(elem)
    return polys


def _collect_opening_polygons(elem: ET.Element) -> List[List[Tuple[float, float]]]:
    """Collect opening footprint polygons (preferring Threshold/Panel boxes over swing arcs)."""
    threshold_polys: List[List[Tuple[float, float]]] = []
    for child in elem.iter():
        if _strip_ns(child.tag).lower() == "g":
            tokens = set(child.attrib.get("class", "").split())
            if "Threshold" in tokens:
                threshold_polys.extend(_direct_and_safe_polygons(child))
    if threshold_polys:
        return threshold_polys
    # Fallback: collect polygons while ignoring Swing arc groups if present
    return _direct_and_safe_polygons(elem, skip_classes=("Swing",))


def _draw_polygons(mask: np.ndarray, polygons: Sequence[Sequence[Tuple[float, float]]], value: int) -> None:
    for poly in polygons:
        pts = np.round(np.asarray(poly, dtype=np.float32)).astype(np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(mask, [pts], color=value)


def render_points_heatmap(
    points: Sequence[Tuple[float, float]],
    width: int,
    height: int,
    sigma_px: float = 4.0,
) -> np.ndarray:
    """Render a [0, 1] Gaussian heatmap centered at given 2D (x, y) keypoints."""
    heatmap = np.zeros((height, width), dtype=np.float32)
    if not points:
        return heatmap
    radius = int(math.ceil(3.0 * sigma_px))
    yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    gaussian = np.exp(-(xx * xx + yy * yy) / (2.0 * sigma_px * sigma_px)).astype(np.float32)

    for px, py in points:
        cx, cy = int(round(px)), int(round(py))
        x0, x1 = max(0, cx - radius), min(width, cx + radius + 1)
        y0, y1 = max(0, cy - radius), min(height, cy + radius + 1)
        if x0 >= x1 or y0 >= y1:
            continue
        gx0, gy0 = x0 - (cx - radius), y0 - (cy - radius)
        gx1, gy1 = gx0 + (x1 - x0), gy0 + (y1 - y0)
        heatmap[y0:y1, x0:x1] = np.maximum(heatmap[y0:y1, x0:x1], gaussian[gy0:gy1, gx0:gx1])
    return heatmap


def render_junction_heatmap(
    plan: PlanGraph,
    sigma_px: float = 4.0,
) -> np.ndarray:
    """Render a [0, 1] Gaussian heatmap centered at all JunctionNodes."""
    pts = [(n.x, n.y) for n in plan.nodes]
    return render_points_heatmap(pts, width=plan.width, height=plan.height, sigma_px=sigma_px)


def find_matching_cubicasa_image(svg_path: str | Path) -> Optional[Path]:
    """Select the raster PNG (`F1_scaled.png` or `F1_original.png`) best matching `model.svg` size."""
    svg_p = Path(svg_path)
    candidates = [svg_p.parent / "F1_scaled.png", svg_p.parent / "F1_original.png"]
    existing = [p for p in candidates if p.is_file()]
    if not existing:
        return None
    if len(existing) == 1:
        return existing[0]

    try:
        root = ET.parse(svg_p).getroot()
        svg_w, svg_h = parse_svg_dimensions(root)
    except Exception:
        return existing[0]

    best_path = existing[0]
    best_diff = float("inf")
    for p in existing:
        raw = np.fromfile(str(p), dtype=np.uint8)
        img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if img is None:
            continue
        ih, iw = img.shape[:2]
        diff = abs(iw - svg_w) + abs(ih - svg_h)
        if diff < best_diff:
            best_diff = diff
            best_path = p
    return best_path


def parse_cubicasa_svg(
    svg_path: str | Path,
    target_size: Optional[int] = 512,
    image_id: Optional[str] = None,
    vectorize_cfg: Optional[VectorizeConfig] = None,
    extract_graph: bool = True,
    reference_image_size: Optional[Tuple[int, int]] = None,
) -> CubiCasaSample:
    """Parse a CubiCasa5K `model.svg` file into masks, junction heatmap, and optional PlanGraph.

    Args:
        svg_path: Path to `model.svg`.
        target_size: Canonical square output resolution (letterbox-aligned).
        image_id: Optional identifier for the PlanGraph.
        vectorize_cfg: Optional configuration for mask-to-graph vectorization.
        extract_graph: If False, skips skeletonization/polygonization for fast training caching
            and derives the junction heatmap directly from wall polygon corners.
        reference_image_size: Optional (img_w, img_h) of the paired raster PNG; if provided
            and differing from SVG dimensions, SVG coordinates are aligned to the PNG first.
    """
    path = Path(svg_path)
    if not path.is_file():
        raise FileNotFoundError(f"SVG file not found: {path}")

    tree = ET.parse(path)
    root = tree.getroot()
    svg_w, svg_h = parse_svg_dimensions(root)

    # Align SVG coordinates to paired PNG dimensions if they differ slightly
    if reference_image_size is not None:
        ref_w, ref_h = reference_image_size
        sx_ref = float(ref_w) / float(max(1, svg_w))
        sy_ref = float(ref_h) / float(max(1, svg_h))
        orig_w, orig_h = ref_w, ref_h
    else:
        sx_ref, sy_ref = 1.0, 1.0
        orig_w, orig_h = svg_w, svg_h

    room_polys: List[List[Tuple[float, float]]] = []
    wall_polys: List[List[Tuple[float, float]]] = []
    door_polys: List[List[Tuple[float, float]]] = []
    window_polys: List[List[Tuple[float, float]]] = []

    for elem in root.iter():
        if _strip_ns(elem.tag).lower() != "g":
            continue
        tokens = set(elem.attrib.get("class", "").split())
        if "Space" in tokens:
            room_polys.extend(_direct_and_safe_polygons(elem))
        elif "Wall" in tokens:
            # Skip nested Door/Window groups when collecting Wall polygons
            wall_polys.extend(_direct_and_safe_polygons(elem, skip_classes=("Door", "Window")))
        elif "Door" in tokens:
            door_polys.extend(_collect_opening_polygons(elem))
        elif "Window" in tokens:
            window_polys.extend(_collect_opening_polygons(elem))

    # Determine output canvas scaling (exact same letterbox math as preprocessing.letterbox_square)
    if target_size is not None:
        scale = float(target_size) / float(max(orig_w, orig_h))
        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))
        pad_x = (target_size - new_w) // 2
        pad_y = (target_size - new_h) // 2
        out_w, out_h = target_size, target_size
    else:
        scale, pad_x, pad_y = 1.0, 0, 0
        out_w, out_h = orig_w, orig_h

    def _transform(polys: List[List[Tuple[float, float]]]) -> List[List[Tuple[float, float]]]:
        return [
            [(x * sx_ref * scale + pad_x, y * sy_ref * scale + pad_y) for x, y in poly]
            for poly in polys
        ]

    t_rooms = _transform(room_polys)
    t_walls = _transform(wall_polys)
    t_doors = _transform(door_polys)
    t_windows = _transform(window_polys)

    room_mask = np.zeros((out_h, out_w), dtype=np.uint8)
    wall_mask = np.zeros((out_h, out_w), dtype=np.uint8)
    door_mask = np.zeros((out_h, out_w), dtype=np.uint8)
    window_mask = np.zeros((out_h, out_w), dtype=np.uint8)

    _draw_polygons(room_mask, t_rooms, 1)
    _draw_polygons(wall_mask, t_walls, 1)
    _draw_polygons(door_mask, t_doors, 1)
    _draw_polygons(window_mask, t_windows, 1)

    # Compose hierarchical semantic mask (openings > walls > rooms > background)
    semantic = np.zeros((out_h, out_w), dtype=np.uint8)
    semantic[room_mask > 0] = 4
    semantic[wall_mask > 0] = 1
    semantic[door_mask > 0] = 2
    semantic[window_mask > 0] = 3

    sample_id = image_id or path.parent.name
    if extract_graph:
        structural_wall = np.clip(wall_mask + door_mask + window_mask, 0, 1).astype(np.uint8)
        plan_graph: Optional[PlanGraph] = vectorize_masks(
            wall_mask=structural_wall,
            door_mask=door_mask,
            window_mask=window_mask,
            image_id=sample_id,
            config=vectorize_cfg,
        )
        heatmap = render_junction_heatmap(plan_graph)
    else:
        plan_graph = None
        corner_pts = [pt for poly in t_walls for pt in poly]
        heatmap = render_points_heatmap(corner_pts, width=out_w, height=out_h)

    return CubiCasaSample(
        image_id=sample_id,
        width=out_w,
        height=out_h,
        semantic_mask=semantic,
        junction_heatmap=heatmap,
        plan_graph=plan_graph,
    )
