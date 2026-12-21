"""Vectorize semantic floor plan masks into an editable 2D PlanGraph.

Converts binary wall/door/window masks (and optional room label map) into:
  1. Snapped JunctionNodes (endpoints, corners, T/X junctions).
  2. Simplified WallEdge segments.
  3. OpeningElements (doors & windows) attached to host walls.
  4. Enclosed RoomPolygons via planar face extraction.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np
from skimage.morphology import skeletonize

from ai_engine.schemas import (
    JunctionKind,
    JunctionNode,
    OpeningElement,
    OpeningKind,
    PlanGraph,
    RoomPolygon,
    WallEdge,
)
from ai_engine.topology import assign_openings_to_walls, extract_rooms_from_walls


@dataclass
class VectorizeConfig:
    """Hyperparameters controlling mask-to-graph vectorization."""

    wall_close_kernel: int = 3
    junction_merge_radius_px: float = 8.0
    rdp_epsilon_px: float = 3.5
    min_wall_length_px: float = 8.0
    min_opening_area_px: float = 20.0
    opening_host_tol_px: float = 18.0
    min_room_area_px: float = 400.0
    close_small_wall_gaps_px: float = 0.0  # >0 enables heuristic gap snapping


def _eight_neighbors(y: int, x: int, h: int, w: int) -> List[Tuple[int, int]]:
    out = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w:
                out.append((ny, nx))
    return out


def _cluster_points(points: Sequence[Tuple[float, float]], radius: float) -> List[Tuple[float, float]]:
    """Greedy radius clustering returning centroid of each cluster."""
    if not points:
        return []
    remaining = list(points)
    used = [False] * len(remaining)
    clusters: List[Tuple[float, float]] = []

    for i in range(len(remaining)):
        if used[i]:
            continue
        used[i] = True
        queue = deque([i])
        members = [remaining[i]]
        while queue:
            cur = queue.popleft()
            cx, cy = remaining[cur]
            for j in range(len(remaining)):
                if not used[j]:
                    jx, jy = remaining[j]
                    if math.hypot(cx - jx, cy - jy) <= radius:
                        used[j] = True
                        queue.append(j)
                        members.append(remaining[j])
        mx = float(np.mean([p[0] for p in members]))
        my = float(np.mean([p[1] for p in members]))
        clusters.append((mx, my))
    return clusters


def _rdp_simplify(pts: Sequence[Tuple[float, float]], epsilon: float) -> List[Tuple[float, float]]:
    if len(pts) <= 2:
        return list(pts)
    arr = np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2)
    approx = cv2.approxPolyDP(arr, epsilon=epsilon, closed=False)
    return [(float(p[0][0]), float(p[0][1])) for p in approx]


def _extract_skeleton_polylines(skel: np.ndarray) -> List[List[Tuple[float, float]]]:
    """Trace 1-pixel skeleton into ordered polylines split at branch/endpoint pixels."""
    h, w = skel.shape
    ys, xs = np.nonzero(skel)
    if len(ys) == 0:
        return []

    fg: Set[Tuple[int, int]] = set(zip(ys.tolist(), xs.tolist()))
    neighbors_map: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    keypoints: Set[Tuple[int, int]] = set()

    for p in fg:
        nbs = [q for q in _eight_neighbors(p[0], p[1], h, w) if q in fg]
        neighbors_map[p] = nbs
        if len(nbs) != 2:
            keypoints.add(p)

    visited_edges: Set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()
    polylines: List[List[Tuple[float, float]]] = []

    def _edge_key(a: Tuple[int, int], b: Tuple[int, int]) -> Tuple[Tuple[int, int], Tuple[int, int]]:
        return (a, b) if a <= b else (b, a)

    # Trace paths starting from every keypoint (endpoints and branch pixels)
    for start in sorted(keypoints):
        for nxt in neighbors_map[start]:
            ek = _edge_key(start, nxt)
            if ek in visited_edges:
                continue
            path = [start, nxt]
            visited_edges.add(ek)
            prev, curr = start, nxt
            while curr not in keypoints:
                cands = [q for q in neighbors_map[curr] if q != prev]
                if not cands:
                    break
                step = cands[0]
                ek2 = _edge_key(curr, step)
                if ek2 in visited_edges:
                    break
                visited_edges.add(ek2)
                path.append(step)
                prev, curr = curr, step
            polylines.append([(float(x), float(y)) for y, x in path])

    # Handle pure closed loops with no branch/endpoint pixels (e.g., an isolated rectangular room)
    for p in sorted(fg):
        for nxt in neighbors_map[p]:
            ek = _edge_key(p, nxt)
            if ek in visited_edges:
                continue
            path = [p, nxt]
            visited_edges.add(ek)
            prev, curr = p, nxt
            while True:
                cands = [q for q in neighbors_map[curr] if q != prev]
                if not cands:
                    break
                step = cands[0]
                ek2 = _edge_key(curr, step)
                if ek2 in visited_edges:
                    if step == p:
                        path.append(p)
                    break
                visited_edges.add(ek2)
                path.append(step)
                prev, curr = curr, step
                if curr == p:
                    break
            polylines.append([(float(x), float(y)) for y, x in path])

    return polylines


def _extract_openings(
    mask: np.ndarray,
    kind: OpeningKind,
    min_area_px: float,
    start_idx: int,
) -> List[OpeningElement]:
    binary = (mask > 0).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    elements: List[OpeningElement] = []
    idx = start_idx

    for lbl in range(1, num_labels):
        area = float(stats[lbl, cv2.CC_STAT_AREA])
        if area < min_area_px:
            continue
        ys, xs = np.nonzero(labels == lbl)
        pts = np.stack([xs, ys], axis=1).astype(np.float32)
        (cx, cy), (rw, rh), angle = cv2.minAreaRect(pts)
        width = max(float(rw), float(rh), 2.0)
        height = max(min(float(rw), float(rh)), 2.0)
        if rw < rh:
            angle = angle + 90.0
        elements.append(
            OpeningElement(
                id=f"{kind}_{idx}",
                kind=kind,
                x=round(float(cx), 2),
                y=round(float(cy), 2),
                width=round(width, 2),
                height=round(height, 2),
                angle_deg=round(float(angle % 180.0), 2),
            )
        )
        idx += 1
    return elements


def _classify_junction_kind(degree: int) -> JunctionKind:
    if degree <= 1:
        return "endpoint"
    if degree == 2:
        return "corner"
    if degree == 3:
        return "t_junction"
    return "x_junction"


def vectorize_masks(
    wall_mask: np.ndarray,
    door_mask: Optional[np.ndarray] = None,
    window_mask: Optional[np.ndarray] = None,
    image_id: str = "plan",
    config: Optional[VectorizeConfig] = None,
) -> PlanGraph:
    """Convert binary wall/door/window masks into a topologically structured PlanGraph."""
    cfg = config or VectorizeConfig()
    h, w = wall_mask.shape[:2]

    wall_bin = (wall_mask > 0).astype(np.uint8)
    if cfg.wall_close_kernel > 1:
        k = cv2.getStructuringElement(
            cv2.MORPH_RECT, (cfg.wall_close_kernel, cfg.wall_close_kernel)
        )
        wall_bin = cv2.morphologyEx(wall_bin, cv2.MORPH_CLOSE, k)

    # Estimate wall thickness via distance transform before skeletonization
    dist_map = cv2.distanceTransform(wall_bin, cv2.DIST_L2, 5)
    skel = skeletonize(wall_bin > 0)

    raw_polylines = _extract_skeleton_polylines(skel)

    # Simplify polylines via RDP and gather all candidate vertices
    simplified_segments: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
    candidate_vertices: List[Tuple[float, float]] = []

    for poly in raw_polylines:
        is_closed_loop = len(poly) >= 4 and math.hypot(poly[0][0] - poly[-1][0], poly[0][1] - poly[-1][1]) <= 2.0
        if is_closed_loop:
            arr = np.asarray(poly[:-1], dtype=np.float32).reshape(-1, 1, 2)
            approx = cv2.approxPolyDP(arr, epsilon=cfg.rdp_epsilon_px, closed=True)
            simp = [(float(p[0][0]), float(p[0][1])) for p in approx]
            if len(simp) >= 3:
                simp.append(simp[0])
        else:
            simp = _rdp_simplify(poly, epsilon=cfg.rdp_epsilon_px)

        for a, b in zip(simp[:-1], simp[1:]):
            if math.hypot(b[0] - a[0], b[1] - a[1]) >= cfg.min_wall_length_px:
                simplified_segments.append((a, b))
                candidate_vertices.append(a)
                candidate_vertices.append(b)

    # Snap/merge nearby vertices into canonical JunctionNodes
    merge_radius = max(cfg.junction_merge_radius_px, cfg.close_small_wall_gaps_px)
    clustered = _cluster_points(candidate_vertices, radius=merge_radius)

    def _nearest_cluster_idx(pt: Tuple[float, float]) -> int:
        best_i = 0
        best_d = float("inf")
        for idx, c in enumerate(clustered):
            d = math.hypot(pt[0] - c[0], pt[1] - c[1])
            if d < best_d:
                best_d = d
                best_i = idx
        return best_i

    edge_pairs: Set[Tuple[int, int]] = set()
    walls: List[WallEdge] = []
    node_degree: Dict[int, int] = {i: 0 for i in range(len(clustered))}

    for a, b in simplified_segments:
        ia = _nearest_cluster_idx(a)
        ib = _nearest_cluster_idx(b)
        if ia == ib:
            continue
        key = (ia, ib) if ia < ib else (ib, ia)
        if key in edge_pairs:
            continue
        p1, p2 = clustered[ia], clustered[ib]
        if math.hypot(p2[0] - p1[0], p2[1] - p1[1]) < cfg.min_wall_length_px:
            continue
        edge_pairs.add(key)
        node_degree[ia] += 1
        node_degree[ib] += 1

        # Sample median thickness along the wall centerline
        mx = int(np.clip(round(0.5 * (p1[0] + p2[0])), 0, w - 1))
        my = int(np.clip(round(0.5 * (p1[1] + p2[1])), 0, h - 1))
        thickness = max(2.0, float(dist_map[my, mx] * 2.0))

        walls.append(
            WallEdge(
                id=f"wall_{len(walls)}",
                source=f"node_{ia}",
                target=f"node_{ib}",
                thickness=round(thickness, 2),
            )
        )

    nodes: List[JunctionNode] = []
    for idx, (cx, cy) in enumerate(clustered):
        if node_degree[idx] == 0:
            continue
        nodes.append(
            JunctionNode(
                id=f"node_{idx}",
                x=round(cx, 2),
                y=round(cy, 2),
                kind=_classify_junction_kind(node_degree[idx]),
            )
        )

    openings: List[OpeningElement] = []
    if door_mask is not None:
        openings.extend(
            _extract_openings(door_mask, "door", min_area_px=cfg.min_opening_area_px, start_idx=0)
        )
    if window_mask is not None:
        openings.extend(
            _extract_openings(window_mask, "window", min_area_px=cfg.min_opening_area_px, start_idx=0)
        )

    plan = PlanGraph(
        image_id=image_id,
        width=w,
        height=h,
        nodes=nodes,
        walls=walls,
        openings=openings,
        rooms=[],
    )
    plan = assign_openings_to_walls(plan, max_dist_px=cfg.opening_host_tol_px)
    rooms: List[RoomPolygon] = extract_rooms_from_walls(plan, min_area_px=cfg.min_room_area_px)
    return plan.model_copy(update={"rooms": rooms})
