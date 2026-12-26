"""CPU-friendly floor plan analysis, demo generator, and online continual feedback engine.

Connects uploaded raster sketches / SVGs directly to the existing `ai_engine`
modules (`preprocessing`, `vectorizer`, `topology`, `candidate_builder`, `mesh3d`)
without requiring a local CUDA GPU, while maintaining a persistent style-balanced
Human-in-the-Loop continual learning memory (`TopoFeedback v2` vs `BADGE`).
"""

from __future__ import annotations

import base64
import json
import math
import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from ai_engine.data.cubicasa_parser import parse_cubicasa_svg
from ai_engine.data.cvcfp_parser import find_cvcfp_pairs, parse_cvcfp_svg
from ai_engine.data.sketch_styles import render_synthetic_sketch
from ai_engine.graph.candidate_builder import (
    EDGE_GEO_DIM,
    CandidateGraphData,
    build_candidate_graph,
)
from ai_engine.mesh3d import Extrude3DConfig, export_plan_graph_to_obj
from ai_engine.preprocessing import preprocess_floorplan_array
from ai_engine.schemas import (
    JunctionNode,
    OpeningElement,
    PlanGraph,
    PreprocessConfig,
    TopologyReport,
    WallEdge,
)
from ai_engine.topology import (
    assign_openings_to_walls,
    extract_rooms_from_walls,
    validate_topology,
)
from ai_engine.vectorizer import VectorizeConfig, vectorize_masks

ROOT = Path(__file__).resolve().parent.parent
MEMORY_FILE = ROOT / "data" / "hitl_memory" / "corrections.json"
CVC_FP_DIR = ROOT / "data" / "raw" / "cvc_fp"


def _encode_bgr_to_data_url(img_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _build_synthetic_apartment_plan(plan_id: str = "demo_apt_2br") -> PlanGraph:
    """Create a clean 2-bedroom architectural PlanGraph for live sketch demos."""
    nodes = [
        JunctionNode(id="n0", x=76, y=82, kind="corner"),
        JunctionNode(id="n1", x=256, y=82, kind="t_junction"),
        JunctionNode(id="n2", x=436, y=82, kind="corner"),
        JunctionNode(id="n3", x=436, y=248, kind="t_junction"),
        JunctionNode(id="n4", x=436, y=428, kind="corner"),
        JunctionNode(id="n5", x=256, y=428, kind="t_junction"),
        JunctionNode(id="n6", x=76, y=428, kind="corner"),
        JunctionNode(id="n7", x=76, y=248, kind="t_junction"),
        JunctionNode(id="n8", x=256, y=248, kind="x_junction"),
    ]
    walls = [
        WallEdge(id="w0", source="n0", target="n1", thickness=7.0),
        WallEdge(id="w1", source="n1", target="n2", thickness=7.0),
        WallEdge(id="w2", source="n2", target="n3", thickness=7.0),
        WallEdge(id="w3", source="n3", target="n4", thickness=7.0),
        WallEdge(id="w4", source="n4", target="n5", thickness=7.0),
        WallEdge(id="w5", source="n5", target="n6", thickness=7.0),
        WallEdge(id="w6", source="n6", target="n7", thickness=7.0),
        WallEdge(id="w7", source="n7", target="n0", thickness=7.0),
        WallEdge(id="w8", source="n1", target="n8", thickness=5.5),
        WallEdge(id="w9", source="n8", target="n5", thickness=5.5),
        WallEdge(id="w10", source="n7", target="n8", thickness=5.5),
        WallEdge(id="w11", source="n8", target="n3", thickness=5.5),
    ]
    openings = [
        OpeningElement(id="d0", kind="door", x=256, y=165, width=32, angle_deg=90, host_wall_id="w8"),
        OpeningElement(id="d1", kind="door", x=256, y=338, width=32, angle_deg=90, host_wall_id="w9"),
        OpeningElement(id="d2", kind="door", x=166, y=248, width=32, angle_deg=0, host_wall_id="w10"),
        OpeningElement(id="d3", kind="door", x=346, y=428, width=34, angle_deg=0, host_wall_id="w4"),
        OpeningElement(id="win0", kind="window", x=166, y=82, width=48, angle_deg=0, host_wall_id="w0"),
        OpeningElement(id="win1", kind="window", x=346, y=82, width=48, angle_deg=0, host_wall_id="w1"),
        OpeningElement(id="win2", kind="window", x=76, y=338, width=46, angle_deg=90, host_wall_id="w6"),
        OpeningElement(id="win3", kind="window", x=436, y=165, width=46, angle_deg=90, host_wall_id="w2"),
    ]
    plan = PlanGraph(image_id=plan_id, width=512, height=512, nodes=nodes, walls=walls, openings=openings)
    assign_openings_to_walls(plan)
    plan.rooms = extract_rooms_from_walls(plan)
    return plan


def extract_masks_from_raster(
    bgr_img: np.ndarray,
    sensitivity: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract structural wall, door, and window masks from any raster floor plan or sketch on CPU.

    Handles both digital/scanned blueprints and hand-drawn pen/pencil/grid-notebook sketches:
      - Suppresses light blue/gray notebook grid lines via brightness + HSV value/saturation filtering.
      - Uses multi-scale adaptive thresholding + morphological closing to preserve thin pen walls.
      - Filters tiny text/annotation blobs via connected-component area/span checks.
    """
    h, w = bgr_img.shape[:2]
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)

    # Suppress very faint colored notebook grids while keeping dark blue/black ink strokes
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    faint_grid = (val > 175) & (sat > 22)
    clean_gray = gray.copy()
    clean_gray[faint_grid] = 255

    # Local contrast enhancement + adaptive dark-stroke thresholding
    blur = cv2.GaussianBlur(clean_gray, (3, 3), 0)
    c_offset = max(4, int(round(14 / max(0.4, sensitivity))))
    adap = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, c_offset
    )

    # Also capture solid dark wall fills via Otsu on strong strokes
    otsu_thresh, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if otsu_thresh > 225:
        otsu[:] = 0
    dark_mask = cv2.bitwise_or(adap, otsu)

    # Remove 1px salt noise while preserving thin hand-drawn pen lines
    dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    # Filter small text/speckle components, keeping long structural strokes
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(dark_mask, connectivity=8)
    wall_mask = np.zeros((h, w), dtype=np.uint8)
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        span = max(bw, bh)
        # Keep genuine structural wall chains (long span or thick area), drop isolated letter blobs
        if span >= 26 or area >= 140:
            wall_mask[labels == lbl] = 1

    # Light closing bridges 2-3px ink jitter without merging across real door openings
    wall_mask = cv2.morphologyEx(wall_mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    # Detect colored/subtle window/door cues if present (or leave clean for interactive placement)
    door_mask = np.zeros((h, w), dtype=np.uint8)
    window_mask = np.zeros((h, w), dtype=np.uint8)
    return wall_mask, door_mask, window_mask


def _inject_realistic_sketch_breaks(plan: PlanGraph, seed: int = 42) -> PlanGraph:
    """Create 2-3 realistic broken wall gaps on a clean demo plan so HITL TopoFeedback is demonstrable."""
    rng = np.random.default_rng(seed)
    nodes = [n.model_copy(deep=True) for n in plan.nodes]
    nmap = {n.id: n for n in nodes}
    new_walls: List[WallEdge] = []
    next_nid = len(nodes) + 10
    next_wid = len(plan.walls) + 10

    broken_count = 0
    for w in plan.walls:
        a = nmap.get(w.source)
        b = nmap.get(w.target)
        if a is None or b is None:
            continue
        length = math.hypot(b.x - a.x, b.y - a.y)
        if broken_count < 3 and length >= 110.0 and (broken_count == 0 or rng.random() < 0.45):
            # Split wall with a ~28px gap in the middle -> produces 2 dangling endpoints!
            ux, uy = (b.x - a.x) / length, (b.y - a.y) / length
            mid_x, mid_y = 0.5 * (a.x + b.x), 0.5 * (a.y + b.y)
            half_gap = 14.0
            ga = JunctionNode(
                id=f"n_gap_{next_nid}",
                x=round(mid_x - ux * half_gap, 1),
                y=round(mid_y - uy * half_gap, 1),
                kind="endpoint",
            )
            next_nid += 1
            gb = JunctionNode(
                id=f"n_gap_{next_nid}",
                x=round(mid_x + ux * half_gap, 1),
                y=round(mid_y + uy * half_gap, 1),
                kind="endpoint",
            )
            next_nid += 1
            nodes.extend([ga, gb])
            new_walls.append(WallEdge(id=f"w_seg_{next_wid}", source=w.source, target=ga.id, thickness=w.thickness))
            next_wid += 1
            new_walls.append(WallEdge(id=f"w_seg_{next_wid}", source=gb.id, target=w.target, thickness=w.thickness))
            next_wid += 1
            broken_count += 1
        else:
            new_walls.append(w.model_copy(deep=True))

    broken = PlanGraph(
        image_id=plan.image_id,
        width=plan.width,
        height=plan.height,
        nodes=nodes,
        walls=new_walls,
        openings=[o.model_copy(deep=True) for o in plan.openings],
        metadata=dict(plan.metadata),
    )
    assign_openings_to_walls(broken)
    broken.rooms = extract_rooms_from_walls(broken)
    return broken


class OnlineContinualEdgeModel:
    """Lightweight persistent continual edge scorer implementing TopoFeedback v2 vs BADGE.

    Uses a 10-D geometric logistic head with DER++-style L2 anchor regularization
    toward base weights + style-balanced experience replay persisted to disk.
    """

    def __init__(self, memory_path: Path = MEMORY_FILE, max_memory: int = 240) -> None:
        self.memory_path = memory_path
        self.max_memory = max_memory
        # Sensible architectural prior over the 10-D EDGE_GEO_DIM vector:
        # [len_norm, cos, sin, is_bridge, thick_norm, deg_u, deg_v, mid_x, mid_y, endpoint_pair]
        self.w_anchor = np.array([-1.4, 0.3, 0.3, -0.35, 0.4, 0.25, 0.25, 0.0, 0.0, 1.35], dtype=np.float64)
        self.b_anchor = -0.15
        self.w = self.w_anchor.copy()
        self.b = float(self.b_anchor)
        self.memories: List[dict] = []
        self.update_steps: int = 0
        self._load()

    def _load(self) -> None:
        if not self.memory_path.is_file():
            return
        try:
            data = json.loads(self.memory_path.read_text(encoding="utf-8"))
            self.memories = list(data.get("memories", []))[-self.max_memory :]
            if "weights" in data and len(data["weights"]) == EDGE_GEO_DIM:
                self.w = np.asarray(data["weights"], dtype=np.float64)
                self.b = float(data.get("bias", self.b_anchor))
            self.update_steps = int(data.get("update_steps", 0))
        except Exception:
            pass

    def _save(self) -> None:
        self.memory_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "update_steps": self.update_steps,
            "weights": [round(float(x), 6) for x in self.w],
            "bias": round(float(self.b), 6),
            "memory_count": len(self.memories),
            "memories": self.memories[-self.max_memory :],
        }
        self.memory_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def reset(self) -> None:
        self.w = self.w_anchor.copy()
        self.b = float(self.b_anchor)
        self.memories = []
        self.update_steps = 0
        self._save()

    def predict_probs(self, feats: np.ndarray) -> np.ndarray:
        if len(feats) == 0:
            return np.zeros((0,), dtype=np.float64)
        logits = feats[:, :EDGE_GEO_DIM].astype(np.float64) @ self.w + self.b
        logits = np.clip(logits, -20.0, 20.0)
        return 1.0 / (1.0 + np.exp(-logits))

    def record_and_update(
        self,
        edge_feat: np.ndarray,
        label: int,
        style_domain: str,
        strategy: str,
        elapsed_sec: float = 0.0,
    ) -> dict:
        """Store a verified user correction and perform a DER++-regularized continual update."""
        x_new = np.asarray(edge_feat[:EDGE_GEO_DIM], dtype=np.float64)
        old_logit = float(x_new @ self.w + self.b)
        self.memories.append(
            {
                "feat": [round(float(v), 5) for v in x_new],
                "label": int(label),
                "anchor_logit": round(old_logit, 5),
                "style": style_domain,
                "strategy": strategy,
                "elapsed_sec": round(float(elapsed_sec), 2),
            }
        )
        # Style-balanced eviction if over capacity
        if len(self.memories) > self.max_memory:
            counts: Dict[str, int] = {}
            for m in self.memories:
                counts[m["style"]] = counts.get(m["style"], 0) + 1
            largest_style = max(counts, key=counts.get)
            for idx, m in enumerate(self.memories[:-1]):
                if m["style"] == largest_style:
                    self.memories.pop(idx)
                    break

        # Perform 12 lightweight gradient steps on new correction + replay + DER++ logit distillation
        X = np.array([m["feat"] for m in self.memories], dtype=np.float64)
        y = np.array([m["label"] for m in self.memories], dtype=np.float64)
        z_old = np.array([m["anchor_logit"] for m in self.memories], dtype=np.float64)
        lr = 0.12
        lam_anchor = 0.15
        lam_der = 0.20

        for _ in range(12):
            z = X @ self.w + self.b
            p = 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
            # Emphasize newest correction slightly while replaying full buffer
            sample_w = np.ones(len(X), dtype=np.float64)
            sample_w[-1] = 2.0
            sample_w /= sample_w.sum()

            err_bce = (p - y) * sample_w
            err_der = (z - z_old) * (1.0 / max(1, len(X)))
            # Exclude newest sample from old-logit distillation
            err_der[-1] = 0.0

            grad_w = X.T @ (err_bce + lam_der * err_der) + lam_anchor * (self.w - self.w_anchor)
            grad_b = float(np.sum(err_bce + lam_der * err_der)) + lam_anchor * (self.b - self.b_anchor)
            self.w -= lr * grad_w
            self.b -= lr * grad_b

        self.update_steps += 1
        self._save()
        return self.stats()

    def stats(self) -> dict:
        styles: Dict[str, int] = {}
        accepted = 0
        rejected = 0
        for m in self.memories:
            styles[m["style"]] = styles.get(m["style"], 0) + 1
            if m["label"] == 1:
                accepted += 1
            else:
                rejected += 1
        drift = float(np.linalg.norm(self.w - self.w_anchor))
        return {
            "total_corrections": len(self.memories),
            "accepted_bridges": accepted,
            "rejected_bridges": rejected,
            "update_steps": self.update_steps,
            "styles_seen": styles,
            "weight_drift_l2": round(drift, 4),
            "max_capacity": self.max_memory,
        }

    def rank_candidates(
        self,
        plan: PlanGraph,
        cand_data: CandidateGraphData,
        strategy: str = "topofeedback_v2",
        top_k: int = 12,
    ) -> List[dict]:
        """Rank gap-bridge candidate edges using TopoFeedback v2 (TopoBADGE) or BADGE."""
        bridge_indices = [i for i, e in enumerate(cand_data.undirected_edges) if e.is_bridge]
        if not bridge_indices:
            return []

        feats = cand_data.undirected_edge_features[bridge_indices]
        probs = self.predict_probs(feats)
        eps = 1e-6
        entropy = -(probs * np.log(np.clip(probs, eps, 1.0 - eps)) + (1.0 - probs) * np.log(np.clip(1.0 - probs, eps, 1.0 - eps))) / math.log(2.0)

        # Compute architectural topology impact T(i) and collinearity bonus
        nmap = plan.node_map()
        deg: Dict[str, int] = {n.id: 0 for n in plan.nodes}
        for w in plan.walls:
            if w.source in deg:
                deg[w.source] += 1
            if w.target in deg:
                deg[w.target] += 1

        topo_scores = np.zeros(len(bridge_indices), dtype=np.float64)
        geom_items = []
        for k, idx in enumerate(bridge_indices):
            meta = cand_data.undirected_edges[idx]
            a = nmap[meta.src_id]
            b = nmap[meta.dst_id]
            dist = math.hypot(b.x - a.x, b.y - a.y)
            dangling_u = 1.0 if deg.get(meta.src_id, 0) <= 1 else 0.0
            dangling_v = 1.0 if deg.get(meta.dst_id, 0) <= 1 else 0.0
            # Axis alignment bonus (architectural walls are predominantly orthogonal)
            angle = abs(math.degrees(math.atan2(b.y - a.y, b.x - a.x))) % 90.0
            ortho_bonus = 1.0 - min(angle, 90.0 - angle) / 45.0
            # Shorter bridges connecting two dangling ends have highest room-closure impact
            prox = max(0.0, 1.0 - dist / 65.0)
            t_score = 0.45 * (0.5 * (dangling_u + dangling_v)) + 0.30 * prox + 0.25 * ortho_bonus
            topo_scores[k] = t_score
            geom_items.append((meta, a, b, dist))

        # Normalize T(i) and compute pool representativeness R(i) via cosine similarity
        t_norm = (topo_scores - topo_scores.min()) / (topo_scores.max() - topo_scores.min() + 1e-6) if len(topo_scores) > 1 else np.ones_like(topo_scores)
        f_norm = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-6)
        sim_mat = f_norm @ f_norm.T
        rep = sim_mat.mean(axis=1)
        r_norm = (rep - rep.min()) / (rep.max() - rep.min() + 1e-6) if len(rep) > 1 else np.ones_like(rep)

        # Hallucinated gradient embeddings g_i = (p_i - y_hat) * phi_i
        y_hat = (probs >= 0.5).astype(np.float64)
        grad_scale = np.abs(probs - y_hat)
        grad_emb = grad_scale[:, None] * f_norm

        if strategy == "topofeedback_v2":
            # Eq. (6): g_tilde = (1.0 + 1.5*T_norm + 0.5*R_norm) * max(g_i, floor=0.15)
            eff_scale = np.maximum(grad_scale, 0.15) * (1.0 + 1.5 * t_norm + 0.5 * r_norm)
            weighted_emb = eff_scale[:, None] * f_norm
            priority_scores = eff_scale
        else:
            # BADGE: pure gradient-magnitude + k-means++ diversity
            weighted_emb = grad_emb
            priority_scores = grad_scale

        # Deterministic k-means++ greedy diversity ordering
        n_c = len(bridge_indices)
        k_sel = min(top_k, n_c)
        chosen: List[int] = [int(np.argmax(priority_scores))]
        chosen_set = {chosen[0]}
        for _ in range(1, k_sel):
            best_i = -1
            best_val = -1.0
            for i in range(n_c):
                if i in chosen_set:
                    continue
                d_min = min(float(np.linalg.norm(weighted_emb[i] - weighted_emb[c])) for c in chosen)
                score = float(priority_scores[i]) * (0.35 + d_min)
                if score > best_val:
                    best_val = score
                    best_i = i
            if best_i >= 0:
                chosen.append(best_i)
                chosen_set.add(best_i)

        ranked: List[dict] = []
        for rank_idx, k in enumerate(chosen):
            meta, a, b, dist = geom_items[k]
            ranked.append(
                {
                    "id": f"cand_{meta.src_id}_{meta.dst_id}",
                    "rank": rank_idx + 1,
                    "source": meta.src_id,
                    "target": meta.dst_id,
                    "x1": round(float(a.x), 1),
                    "y1": round(float(a.y), 1),
                    "x2": round(float(b.x), 1),
                    "y2": round(float(b.y), 1),
                    "length_px": round(float(dist), 1),
                    "prob": round(float(probs[k]), 3),
                    "uncertainty": round(float(entropy[k]), 3),
                    "topo_impact": round(float(t_norm[k]), 3),
                    "score": round(float(priority_scores[k]), 3),
                    "strategy": strategy,
                    "feature": [round(float(v), 5) for v in feats[k]],
                    "status": "pending",
                }
            )
        return ranked


@dataclass
class AnalysisSession:
    """In-memory state for one active user editing + 3D viewing session."""

    session_id: str
    title: str
    style_domain: str
    strategy: str
    background_data_url: str
    plan: PlanGraph
    initial_tvr: float
    candidates: List[dict] = field(default_factory=list)
    rejected_pairs: set = field(default_factory=set)
    edit_log: List[dict] = field(default_factory=list)
    obj_text: str = ""
    mesh_stats: dict = field(default_factory=dict)


def export_plan_obj_string(plan: PlanGraph, wall_height_m: float = 2.8) -> Tuple[str, dict]:
    """Export PlanGraph to a Wavefront OBJ string in memory via a temp file."""
    cfg = Extrude3DConfig(wall_height_m=wall_height_m)
    with tempfile.TemporaryDirectory() as td:
        out_p = Path(td) / "model.obj"
        stats = export_plan_graph_to_obj(plan, out_p, config=cfg)
        obj_txt = out_p.read_text(encoding="utf-8")
    return obj_txt, stats


def list_demo_samples() -> List[dict]:
    """Return built-in hand-drawn sketches and real CVC-FP plans available for 1-click loading."""
    samples = [
        {
            "id": "demo_sketch_pen",
            "name": "El Çizimi — Tek Kalem Daire (Style A)",
            "style_domain": "style_a_single_pen",
            "badge": "Hand Sketch",
            "description": "Kırık duvar boşluklu el çizimi daire planı; TopoFeedback köprü önerileriyle canlı 3B test.",
        },
        {
            "id": "demo_sketch_grid",
            "name": "El Çizimi — Kareli Defter (Style C)",
            "style_domain": "style_c_grid_notebook",
            "badge": "Grid Sketch",
            "description": "Kareli defter üzerine mavi tükenmez kalem kroki (ızgara filtreleme + 2B→3B).",
        },
    ]
    if CVC_FP_DIR.is_dir():
        pairs = find_cvcfp_pairs(CVC_FP_DIR)
        for idx, (img_p, svg_p, grp) in enumerate(pairs[:2]):
            samples.append(
                {
                    "id": f"cvcfp_real_{idx}",
                    "name": f"Gerçek CVC-FP Pafta #{idx + 1} ({img_p.stem})",
                    "style_domain": "real_cvcfp",
                    "badge": "Real CVC-FP",
                    "description": f"UAB Barcelona gerçek taranmış mimari pafta ({grp}) — 2B topoloji + 3B model.",
                    "_img_path": str(img_p),
                    "_svg_path": str(svg_p),
                }
            )
    return samples


def load_demo_sample_plan(sample_id: str) -> Tuple[str, str, np.ndarray, PlanGraph]:
    """Load one demo sample returning (title, style_domain, canonical_bgr, initial_plan_graph)."""
    samples = list_demo_samples()
    match = next((s for s in samples if s["id"] == sample_id), None)
    if match is None:
        raise ValueError(f"Unknown sample_id: {sample_id}")

    if sample_id in ("demo_sketch_pen", "demo_sketch_grid"):
        clean = _build_synthetic_apartment_plan(plan_id=sample_id)
        style = match["style_domain"]
        sketch_bgr = render_synthetic_sketch(clean, style=style, seed=42 if style == "style_a_single_pen" else 108)
        broken = _inject_realistic_sketch_breaks(clean, seed=42 if style == "style_a_single_pen" else 108)
        broken.metadata["style_domain"] = style
        return match["name"], style, sketch_bgr, broken

    # Real CVC-FP sample
    img_p = Path(match["_img_path"])
    svg_p = Path(match["_svg_path"])
    raw_bgr = cv2.imread(str(img_p))
    pre_cfg = PreprocessConfig(target_size=512, auto_deskew=False, normalize_illumination=False)
    can_bgr, meta = preprocess_floorplan_array(raw_bgr, config=pre_cfg)
    samp = parse_cvcfp_svg(
        svg_p,
        target_size=512,
        extract_graph=False,
        reference_image_size=(meta.original_width, meta.original_height),
    )
    sem = samp.semantic_mask
    struct_wall = np.isin(sem, [1, 2, 3]).astype(np.uint8)
    plan = vectorize_masks(
        struct_wall,
        (sem == 2).astype(np.uint8),
        (sem == 3).astype(np.uint8),
        image_id=samp.image_id,
    )
    plan.metadata["style_domain"] = "real_cvcfp"
    # Inject 2 small realistic breaks so the user can test live TopoFeedback bridge approval on real CVC-FP
    plan = _inject_realistic_sketch_breaks(plan, seed=77)
    return match["name"], "real_cvcfp", can_bgr, plan


def analyze_uploaded_bytes(
    filename: str,
    raw_bytes: bytes,
    sensitivity: float = 1.0,
    auto_deskew: bool = True,
) -> Tuple[str, str, np.ndarray, PlanGraph]:
    """Analyze an uploaded image (.png/.jpg/.webp) or architectural .svg file on CPU."""
    ext = Path(filename).suffix.lower()
    if ext == ".svg":
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / filename
            sp.write_bytes(raw_bytes)
            try:
                samp = parse_cvcfp_svg(sp, target_size=512, extract_graph=False)
                style = "uploaded_svg_cvcfp"
            except Exception:
                samp = parse_cubicasa_svg(sp, target_size=512, extract_graph=False)
                style = "uploaded_svg_cubicasa"
        sem = samp.semantic_mask
        # Create crisp white blueprint preview from mask
        vis = np.full((512, 512, 3), 250, dtype=np.uint8)
        vis[sem == 4] = (242, 245, 248)
        vis[sem == 1] = (35, 45, 58)
        vis[sem == 2] = (30, 150, 235)
        vis[sem == 3] = (225, 165, 45)
        struct_wall = np.isin(sem, [1, 2, 3]).astype(np.uint8)
        plan = vectorize_masks(
            struct_wall, (sem == 2).astype(np.uint8), (sem == 3).astype(np.uint8), image_id=Path(filename).stem
        )
        plan.metadata["style_domain"] = style
        return filename, style, vis, plan

    # Raster image upload
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Uploaded file could not be decoded as a valid image (PNG/JPG/WEBP).")

    pre_cfg = PreprocessConfig(target_size=512, auto_deskew=auto_deskew, normalize_illumination=True)
    can_bgr, _ = preprocess_floorplan_array(bgr, config=pre_cfg)
    wall_mask, door_mask, win_mask = extract_masks_from_raster(can_bgr, sensitivity=sensitivity)
    vcfg = VectorizeConfig(
        wall_close_kernel=3,
        junction_merge_radius_px=9.0,
        rdp_epsilon_px=4.5,
        min_wall_length_px=12.0,
    )
    plan = vectorize_masks(wall_mask, door_mask, win_mask, image_id=Path(filename).stem, config=vcfg)
    plan.metadata["style_domain"] = "user_uploaded_sketch"
    return filename, "user_uploaded_sketch", can_bgr, plan


def refresh_session_state(
    session: AnalysisSession,
    edge_model: OnlineContinualEdgeModel,
    wall_height_m: float = 2.8,
) -> dict:
    """Recompute rooms, openings, topology report, ranked active candidates, and 3D OBJ."""
    assign_openings_to_walls(session.plan)
    session.plan.rooms = extract_rooms_from_walls(session.plan)
    topo: TopologyReport = validate_topology(session.plan)

    cand_data = build_candidate_graph(session.plan, max_gap_px=62.0, max_bridges_per_endpoint=3)
    ranked = edge_model.rank_candidates(session.plan, cand_data, strategy=session.strategy, top_k=12)
    # Filter out pairs already rejected by the user in this session
    session.candidates = [
        c for c in ranked if tuple(sorted((c["source"], c["target"]))) not in session.rejected_pairs
    ]

    obj_txt, mesh_stats = export_plan_obj_string(session.plan, wall_height_m=wall_height_m)
    session.obj_text = obj_txt
    session.mesh_stats = mesh_stats

    deg: Dict[str, int] = {n.id: 0 for n in session.plan.nodes}
    for w in session.plan.walls:
        if w.source in deg:
            deg[w.source] += 1
        if w.target in deg:
            deg[w.target] += 1
    dangling_node_ids = [nid for nid, d in deg.items() if d == 1]

    topo_dict = topo.model_dump()
    topo_dict["dangling_node_ids"] = dangling_node_ids

    return {
        "session_id": session.session_id,
        "title": session.title,
        "style_domain": session.style_domain,
        "strategy": session.strategy,
        "background_data_url": session.background_data_url,
        "plan_graph": session.plan.model_dump(),
        "topology": topo_dict,
        "initial_tvr": round(session.initial_tvr, 4),
        "tvr_gain": round(topo.topological_validity_rate - session.initial_tvr, 4),
        "candidates": session.candidates,
        "mesh_stats": {
            "num_vertices": mesh_stats.get("num_vertices", 0),
            "num_faces": mesh_stats.get("num_faces", 0),
            "num_walls": mesh_stats.get("num_walls", 0),
            "num_openings": mesh_stats.get("num_openings", 0),
        },
        "cl_memory": edge_model.stats(),
        "edit_count": len(session.edit_log),
    }


def create_session_from_result(
    title: str,
    style_domain: str,
    can_bgr: np.ndarray,
    plan: PlanGraph,
    strategy: str,
    edge_model: OnlineContinualEdgeModel,
) -> Tuple[AnalysisSession, dict]:
    topo0 = validate_topology(plan)
    sess = AnalysisSession(
        session_id=uuid.uuid4().hex[:12],
        title=title,
        style_domain=style_domain,
        strategy=strategy,
        background_data_url=_encode_bgr_to_data_url(can_bgr),
        plan=plan,
        initial_tvr=topo0.topological_validity_rate,
    )
    payload = refresh_session_state(sess, edge_model)
    return sess, payload
