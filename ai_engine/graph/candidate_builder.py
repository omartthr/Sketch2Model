"""Over-complete candidate graph construction, GT mask supervision, and PlanGraph refinement.

Bridges raw Stage 1 vectorized PlanGraphs to Stage 2 GNN refinement:
  1. Keeps all predicted walls (`is_bridge=0`) and proposes `gap_bridge` candidate
     edges (`is_bridge=1`) connecting dangling wall endpoints (degree == 1) to nearby
     endpoints or junctions within `max_gap_px`.
  2. Extracts scale-invariant node features (8-D) and edge features (10-D), with
     optional concatenation of visual FPN embeddings sampled at node/edge midpoints.
  3. Labels candidate edges against a ground-truth structural wall mask via dense
     line-segment overlap (clean supervision for both gap-closing and false-wall pruning).
  4. Applies predicted edge probabilities & uncertainties back onto a refined PlanGraph.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from ai_engine.schemas import JunctionNode, PlanGraph, WallEdge
from ai_engine.topology import assign_openings_to_walls, extract_rooms_from_walls
from ai_engine.vectorizer import _classify_junction_kind, merge_collinear_walls

NODE_GEO_DIM = 8
EDGE_GEO_DIM = 10


@dataclass
class CandidateEdgeMeta:
    """Metadata describing one undirected candidate edge in the GNN graph."""

    src_idx: int
    dst_idx: int
    src_id: str
    dst_id: str
    is_bridge: bool
    wall_id: Optional[str] = None
    thickness: float = 6.0


@dataclass
class CandidateGraphData:
    """Tensor-ready NumPy representation of a floor plan candidate graph."""

    image_id: str
    width: int
    height: int
    node_ids: List[str]
    node_coords: np.ndarray        # (N, 2) float32 pixel coordinates
    node_features: np.ndarray      # (N, NODE_GEO_DIM [+ vis_dim]) float32
    edge_index: np.ndarray         # (2, 2*E) int64 bidirectional indices for message passing
    edge_features: np.ndarray      # (2*E, EDGE_GEO_DIM [+ vis_dim]) float32
    undirected_edges: List[CandidateEdgeMeta] = field(default_factory=list)
    undirected_edge_features: np.ndarray = field(default_factory=lambda: np.zeros((0, EDGE_GEO_DIM), dtype=np.float32))


def _bilinear_sample_feature_map(
    fmap: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    img_w: int,
    img_h: int,
) -> np.ndarray:
    """Sample (C, Hf, Wf) feature map at (xs, ys) pixel coords -> (K, C) float32."""
    c, hf, wf = fmap.shape
    if len(xs) == 0:
        return np.zeros((0, c), dtype=np.float32)
    fx = np.clip((xs / max(1.0, float(img_w - 1))) * (wf - 1), 0.0, wf - 1)
    fy = np.clip((ys / max(1.0, float(img_h - 1))) * (hf - 1), 0.0, hf - 1)
    ix = np.round(fx).astype(np.int64)
    iy = np.round(fy).astype(np.int64)
    return fmap[:, iy, ix].T.astype(np.float32)


def build_candidate_graph(
    plan: PlanGraph,
    max_gap_px: float = 55.0,
    max_bridges_per_endpoint: int = 3,
    fpn_feature_map: Optional[np.ndarray] = None,
) -> CandidateGraphData:
    """Build an over-complete candidate graph from a PlanGraph for GNN refinement.

    Args:
        plan: Raw vectorized PlanGraph (may contain broken walls & spurious edges).
        max_gap_px: Maximum Euclidean distance to propose a `gap_bridge` edge from a dangling node.
        max_bridges_per_endpoint: Cap on candidate bridges emitted per dangling endpoint.
        fpn_feature_map: Optional `(C, Hf, Wf)` visual feature map from the frozen CNN encoder.
    """
    w = max(1, plan.width)
    h = max(1, plan.height)
    diag = math.hypot(w, h)

    node_ids = [n.id for n in plan.nodes]
    id_to_idx: Dict[str, int] = {nid: i for i, nid in enumerate(node_ids)}
    n_nodes = len(node_ids)

    if n_nodes == 0:
        vis_dim = int(fpn_feature_map.shape[0]) if fpn_feature_map is not None else 0
        return CandidateGraphData(
            image_id=plan.image_id,
            width=plan.width,
            height=plan.height,
            node_ids=[],
            node_coords=np.zeros((0, 2), dtype=np.float32),
            node_features=np.zeros((0, NODE_GEO_DIM + vis_dim), dtype=np.float32),
            edge_index=np.zeros((2, 0), dtype=np.int64),
            edge_features=np.zeros((0, EDGE_GEO_DIM + vis_dim), dtype=np.float32),
            undirected_edges=[],
            undirected_edge_features=np.zeros((0, EDGE_GEO_DIM + vis_dim), dtype=np.float32),
        )

    coords = np.array([[n.x, n.y] for n in plan.nodes], dtype=np.float32)
    degree = np.zeros(n_nodes, dtype=np.int32)
    inc_lengths: List[List[float]] = [[] for _ in range(n_nodes)]

    existing_pairs: Set[Tuple[int, int]] = set()
    undirected_edges: List[CandidateEdgeMeta] = []
    wall_conf_lookup: Dict[Tuple[int, int], float] = {}

    for wall in plan.walls:
        if wall.source not in id_to_idx or wall.target not in id_to_idx:
            continue
        iu, iv = id_to_idx[wall.source], id_to_idx[wall.target]
        if iu == iv:
            continue
        key = (iu, iv) if iu < iv else (iv, iu)
        if key in existing_pairs:
            continue
        existing_pairs.add(key)
        dist = float(math.hypot(coords[iv, 0] - coords[iu, 0], coords[iv, 1] - coords[iu, 1]))
        degree[iu] += 1
        degree[iv] += 1
        inc_lengths[iu].append(dist)
        inc_lengths[iv].append(dist)
        wall_conf_lookup[key] = float(wall.confidence)
        undirected_edges.append(
            CandidateEdgeMeta(
                src_idx=key[0],
                dst_idx=key[1],
                src_id=node_ids[key[0]],
                dst_id=node_ids[key[1]],
                is_bridge=False,
                wall_id=wall.id,
                thickness=float(wall.thickness),
            )
        )

    # Propose gap-bridge candidates originating from dangling endpoints (degree == 1)
    bridge_pairs: Set[Tuple[int, int]] = set()
    dangling_indices = [i for i in range(n_nodes) if degree[i] == 1]

    for i in dangling_indices:
        cands: List[Tuple[float, int]] = []
        for j in range(n_nodes):
            if i == j:
                continue
            key = (i, j) if i < j else (j, i)
            if key in existing_pairs or key in bridge_pairs:
                continue
            dist = float(math.hypot(coords[j, 0] - coords[i, 0], coords[j, 1] - coords[i, 1]))
            if 2.0 <= dist <= max_gap_px:
                # Slightly favor endpoint-to-endpoint or axis-aligned bridges in candidate ranking
                dx = abs(coords[j, 0] - coords[i, 0])
                dy = abs(coords[j, 1] - coords[i, 1])
                axis_bonus = 0.85 if min(dx, dy) / max(dist, 1e-6) < 0.2 else 1.0
                dangling_bonus = 0.85 if degree[j] == 1 else 1.0
                cands.append((dist * axis_bonus * dangling_bonus, j))
        cands.sort(key=lambda item: item[0])
        for _, j in cands[:max_bridges_per_endpoint]:
            key = (i, j) if i < j else (j, i)
            if key in existing_pairs or key in bridge_pairs:
                continue
            bridge_pairs.add(key)
            undirected_edges.append(
                CandidateEdgeMeta(
                    src_idx=key[0],
                    dst_idx=key[1],
                    src_id=node_ids[key[0]],
                    dst_id=node_ids[key[1]],
                    is_bridge=True,
                    wall_id=None,
                    thickness=6.0,
                )
            )

    # Node geometric features: (N, 8)
    node_feats = np.zeros((n_nodes, NODE_GEO_DIM), dtype=np.float32)
    for i, node in enumerate(plan.nodes):
        deg = int(degree[i])
        mean_len = float(np.mean(inc_lengths[i])) / diag if inc_lengths[i] else 0.0
        node_feats[i] = [
            float(node.x) / w,
            float(node.y) / h,
            min(deg, 4) / 4.0,
            1.0 if deg == 1 else 0.0,
            1.0 if deg == 2 else 0.0,
            1.0 if deg >= 3 else 0.0,
            mean_len,
            float(node.confidence),
        ]

    if fpn_feature_map is not None:
        vis_nodes = _bilinear_sample_feature_map(fpn_feature_map, coords[:, 0], coords[:, 1], w, h)
        node_feats = np.concatenate([node_feats, vis_nodes], axis=1)

    # Undirected edge features: (E, 10 [+ C])
    n_undir = len(undirected_edges)
    undir_feats = np.zeros((n_undir, EDGE_GEO_DIM), dtype=np.float32)
    mid_xs = np.zeros(n_undir, dtype=np.float32)
    mid_ys = np.zeros(n_undir, dtype=np.float32)

    for idx, meta in enumerate(undirected_edges):
        iu, iv = meta.src_idx, meta.dst_idx
        dx = float(coords[iv, 0] - coords[iu, 0])
        dy = float(coords[iv, 1] - coords[iu, 1])
        length = max(math.hypot(dx, dy), 1e-6)
        cos_a = abs(dx) / length
        sin_a = abs(dy) / length
        axis_aligned = 1.0 if min(cos_a, sin_a) < 0.18 else 0.0
        d_src = 1.0 if degree[iu] == 1 else 0.0
        d_dst = 1.0 if degree[iv] == 1 else 0.0
        key = (iu, iv) if iu < iv else (iv, iu)
        w_conf = wall_conf_lookup.get(key, 0.25)

        undir_feats[idx] = [
            min(length / diag, 1.0),
            cos_a,
            sin_a,
            axis_aligned,
            1.0 if meta.is_bridge else 0.0,
            d_src,
            d_dst,
            1.0 if (d_src > 0.5 and d_dst > 0.5) else 0.0,
            min(meta.thickness / 20.0, 1.0),
            w_conf,
        ]
        mid_xs[idx] = 0.5 * (coords[iu, 0] + coords[iv, 0])
        mid_ys[idx] = 0.5 * (coords[iu, 1] + coords[iv, 1])

    if fpn_feature_map is not None:
        vis_edges = _bilinear_sample_feature_map(fpn_feature_map, mid_xs, mid_ys, w, h)
        undir_feats = np.concatenate([undir_feats, vis_edges], axis=1)

    # Expand to bidirectional edges for message passing: [0..E-1] = u->v, [E..2E-1] = v->u
    if n_undir > 0:
        src_list = [e.src_idx for e in undirected_edges] + [e.dst_idx for e in undirected_edges]
        dst_list = [e.dst_idx for e in undirected_edges] + [e.src_idx for e in undirected_edges]
        edge_index = np.array([src_list, dst_list], dtype=np.int64)
        edge_features = np.concatenate([undir_feats, undir_feats], axis=0)
    else:
        feat_dim = undir_feats.shape[1]
        edge_index = np.zeros((2, 0), dtype=np.int64)
        edge_features = np.zeros((0, feat_dim), dtype=np.float32)

    return CandidateGraphData(
        image_id=plan.image_id,
        width=plan.width,
        height=plan.height,
        node_ids=node_ids,
        node_coords=coords,
        node_features=node_feats,
        edge_index=edge_index,
        edge_features=edge_features,
        undirected_edges=undirected_edges,
        undirected_edge_features=undir_feats,
    )


def label_candidate_edges_from_mask(
    cand_graph: CandidateGraphData,
    gt_structural_wall_mask: np.ndarray,
    dilate_px: int = 5,
    overlap_threshold: float = 0.65,
    num_samples: int = 16,
) -> np.ndarray:
    """Generate clean binary ground-truth labels `y_edge` in {0, 1} for every undirected candidate edge.

    An edge (existing wall or gap-bridge) is labeled positive if at least
    `overlap_threshold` of evenly sampled points along the segment fall inside
    the dilated ground-truth structural wall mask (wall + door + window).
    """
    n_edges = len(cand_graph.undirected_edges)
    labels = np.zeros(n_edges, dtype=np.float32)
    if n_edges == 0:
        return labels

    h, w = gt_structural_wall_mask.shape[:2]
    binary = (gt_structural_wall_mask > 0).astype(np.uint8)
    if dilate_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
        binary = cv2.dilate(binary, k, iterations=1)

    ts = np.linspace(0.05, 0.95, num_samples, dtype=np.float32)
    for idx, meta in enumerate(cand_graph.undirected_edges):
        p1 = cand_graph.node_coords[meta.src_idx]
        p2 = cand_graph.node_coords[meta.dst_idx]
        xs = np.clip(np.round(p1[0] + (p2[0] - p1[0]) * ts).astype(np.int32), 0, w - 1)
        ys = np.clip(np.round(p1[1] + (p2[1] - p1[1]) * ts).astype(np.int32), 0, h - 1)
        overlap = float(binary[ys, xs].mean())
        labels[idx] = 1.0 if overlap >= overlap_threshold else 0.0
    return labels


def apply_gnn_edge_predictions(
    plan: PlanGraph,
    cand_graph: CandidateGraphData,
    edge_probs: Sequence[float],
    edge_uncertainties: Optional[Sequence[float]] = None,
    keep_wall_threshold: float = 0.45,
    accept_bridge_threshold: float = 0.55,
    merge_collinear: bool = True,
    opening_host_tol_px: float = 18.0,
) -> PlanGraph:
    """Apply GNN edge predictions (pruning spurious walls + closing gap bridges) onto a PlanGraph."""
    if len(edge_probs) != len(cand_graph.undirected_edges):
        raise ValueError(
            f"Expected {len(cand_graph.undirected_edges)} edge probs, got {len(edge_probs)}"
        )
    uncerts = (
        list(edge_uncertainties)
        if edge_uncertainties is not None
        else [0.0] * len(cand_graph.undirected_edges)
    )

    kept_walls: List[WallEdge] = []
    used_node_ids: Set[str] = set()
    node_degree: Dict[str, int] = {n.id: 0 for n in plan.nodes}

    for meta, prob, unc in zip(cand_graph.undirected_edges, edge_probs, uncerts):
        p = float(np.clip(prob, 0.0, 1.0))
        thresh = accept_bridge_threshold if meta.is_bridge else keep_wall_threshold
        if p < thresh:
            continue
        wid = meta.wall_id or f"bridge_{len(kept_walls)}"
        kept_walls.append(
            WallEdge(
                id=wid,
                source=meta.src_id,
                target=meta.dst_id,
                thickness=round(meta.thickness, 2),
                confidence=round(p, 4),
                uncertainty=round(max(0.0, float(unc)), 4),
            )
        )
        used_node_ids.add(meta.src_id)
        used_node_ids.add(meta.dst_id)
        node_degree[meta.src_id] = node_degree.get(meta.src_id, 0) + 1
        node_degree[meta.dst_id] = node_degree.get(meta.dst_id, 0) + 1

    kept_nodes: List[JunctionNode] = []
    for n in plan.nodes:
        if n.id not in used_node_ids:
            continue
        kept_nodes.append(
            n.model_copy(update={"kind": _classify_junction_kind(node_degree[n.id])})
        )

    if merge_collinear and kept_walls:
        # Preserve per-edge confidence when walls are not merged; collinear merges re-index walls
        kept_nodes, kept_walls = merge_collinear_walls(kept_nodes, kept_walls)

    refined = plan.model_copy(update={"nodes": kept_nodes, "walls": kept_walls, "rooms": []})
    refined = assign_openings_to_walls(refined, max_dist_px=opening_host_tol_px)
    rooms = extract_rooms_from_walls(refined)
    return refined.model_copy(update={"rooms": rooms})
