"""Pure-Python CVC-FP (UAB Barcelona, de las Heras et al. IJDAR 2015) SVG parser.

Maps the 122 real-world scanned/drafted architectural floor plans and their SVG
ground truths directly into Sketch2Model's unified 5-class semantic schema:
  0: background
  1: wall   (Wall, Wall-*)
  2: door   (Door, Door-*)
  3: window (Window, Window-*)
  4: room   (Room, Parking)
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from ai_engine.data.cubicasa_parser import (
    CubiCasaSample,
    _draw_polygons,
    _parse_points_attr,
    _strip_ns,
    render_junction_heatmap,
    render_points_heatmap,
)
from ai_engine.schemas import PlanGraph
from ai_engine.vectorizer import VectorizeConfig, vectorize_masks


def _cvcfp_style_group(stem: str) -> str:
    """Group CVC-FP filenames into their real-world graphic collection prefixes."""
    if stem.isdigit():
        return "cvcfp_set_numeric"
    if stem.startswith("image"):
        return "cvcfp_set_image"
    if stem.startswith("p") and stem[1:].isdigit():
        return "cvcfp_set_p"
    return f"cvcfp_set_{stem.split('_')[0]}"


def find_cvcfp_pairs(root: str | Path) -> List[Tuple[Path, Path, str]]:
    """Find all paired `(image_path, svg_path, style_group)` tuples in an extracted CVC-FP folder."""
    base = Path(root)
    pairs: List[Tuple[Path, Path, str]] = []
    for svg_p in sorted(base.rglob("*.svg")):
        stem = svg_p.stem.split("_gt_")[0]
        img_p = None
        for ext in (".png", ".jpg", ".jpeg", ".tif", ".tiff"):
            cand = svg_p.parent / f"{stem}{ext}"
            if cand.is_file():
                img_p = cand
                break
        if img_p is not None:
            pairs.append((img_p, svg_p, _cvcfp_style_group(stem)))
    return pairs


def _parse_cvcfp_dimensions(root: ET.Element) -> Tuple[int, int]:
    """CVC-FP stores canvas size in `<width>` and `<height>` child tags."""
    w_val: Optional[int] = None
    h_val: Optional[int] = None
    for child in list(root):
        tag = _strip_ns(child.tag).lower()
        if tag == "width" and child.text:
            w_val = int(round(float(child.text.strip())))
        elif tag == "height" and child.text:
            h_val = int(round(float(child.text.strip())))
    if w_val and h_val:
        return w_val, h_val
    return 1000, 1000


def parse_cvcfp_svg(
    svg_path: str | Path,
    target_size: Optional[int] = 512,
    image_id: Optional[str] = None,
    vectorize_cfg: Optional[VectorizeConfig] = None,
    extract_graph: bool = True,
    reference_image_size: Optional[Tuple[int, int]] = None,
) -> CubiCasaSample:
    """Parse a CVC-FP `*_gt_*.svg` file into Sketch2Model masks, junction heatmap, and PlanGraph."""
    path = Path(svg_path)
    if not path.is_file():
        raise FileNotFoundError(f"CVC-FP SVG not found: {path}")

    tree = ET.parse(path)
    root = tree.getroot()
    svg_w, svg_h = _parse_cvcfp_dimensions(root)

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
        tag = _strip_ns(elem.tag).lower()
        if tag not in ("polygon", "polyline"):
            continue
        cls_raw = elem.attrib.get("class", "").strip()
        if not cls_raw:
            continue
        pts = _parse_points_attr(elem.attrib.get("points", ""))
        if len(pts) < 3:
            continue
        cls_lower = cls_raw.lower()
        if cls_lower.startswith("wall"):
            wall_polys.append(pts)
        elif cls_lower.startswith("door"):
            door_polys.append(pts)
        elif cls_lower.startswith("window"):
            window_polys.append(pts)
        elif cls_lower in ("room", "parking"):
            room_polys.append(pts)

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

    semantic = np.zeros((out_h, out_w), dtype=np.uint8)
    semantic[room_mask > 0] = 4
    semantic[wall_mask > 0] = 1
    semantic[door_mask > 0] = 2
    semantic[window_mask > 0] = 3

    sample_id = image_id or path.stem.split("_gt_")[0]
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
