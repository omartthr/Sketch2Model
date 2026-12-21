"""Evaluation metrics (segmentation, graph matching, continual learning) and resource monitor."""

from __future__ import annotations

import math
import threading
import time
from contextlib import contextmanager
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import psutil

from ai_engine.schemas import (
    ClassScore,
    GraphMetrics,
    PlanGraph,
    SegmentationMetrics,
    SystemMetrics,
)


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den > 0 else 0.0


def _prf(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    if tp == 0 and fp == 0 and fn == 0:
        return 1.0, 1.0, 1.0
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2.0 * precision * recall, precision + recall)
    return precision, recall, f1


def compute_segmentation_metrics(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    class_names: Dict[int, str],
) -> SegmentationMetrics:
    """Compute per-class Precision, Recall, F1, and IoU for integer segmentation maps."""
    if pred_mask.shape != gt_mask.shape:
        raise ValueError(f"Mask shape mismatch: pred={pred_mask.shape}, gt={gt_mask.shape}")

    per_class: Dict[str, ClassScore] = {}
    f1_vals: List[float] = []
    iou_vals: List[float] = []

    for cid, name in class_names.items():
        p = pred_mask == cid
        g = gt_mask == cid
        tp = int(np.logical_and(p, g).sum())
        fp = int(np.logical_and(p, ~g).sum())
        fn = int(np.logical_and(~p, g).sum())
        precision, recall, f1 = _prf(tp, fp, fn)
        union = tp + fp + fn
        iou = 1.0 if union == 0 else _safe_div(tp, union)
        per_class[name] = ClassScore(precision=precision, recall=recall, f1=f1, iou=iou)
        f1_vals.append(f1)
        iou_vals.append(iou)

    macro_f1 = float(np.mean(f1_vals)) if f1_vals else 0.0
    mean_iou = float(np.mean(iou_vals)) if iou_vals else 0.0
    return SegmentationMetrics(per_class=per_class, macro_f1=macro_f1, mean_iou=mean_iou)


def _greedy_point_match(
    preds: Sequence[Tuple[float, float]],
    gts: Sequence[Tuple[float, float]],
    radius: float,
) -> Tuple[int, int, int]:
    """One-to-one greedy Euclidean matching within a pixel radius."""
    if not preds and not gts:
        return 0, 0, 0
    if not preds:
        return 0, 0, len(gts)
    if not gts:
        return 0, len(preds), 0

    pairs: List[Tuple[float, int, int]] = []
    for i, (px, py) in enumerate(preds):
        for j, (gx, gy) in enumerate(gts):
            dist = math.hypot(px - gx, py - gy)
            if dist <= radius:
                pairs.append((dist, i, j))
    pairs.sort(key=lambda item: item[0])

    matched_p = set()
    matched_g = set()
    for _, i, j in pairs:
        if i not in matched_p and j not in matched_g:
            matched_p.add(i)
            matched_g.add(j)

    tp = len(matched_p)
    fp = len(preds) - tp
    fn = len(gts) - tp
    return tp, fp, fn


def _segment_distance(
    seg_a: Tuple[Tuple[float, float], Tuple[float, float]],
    seg_b: Tuple[Tuple[float, float], Tuple[float, float]],
) -> float:
    """Symmetric endpoint distance between two undirected 2D wall segments."""
    (a1, a2) = seg_a
    (b1, b2) = seg_b
    d_direct = max(math.hypot(a1[0] - b1[0], a1[1] - b1[1]), math.hypot(a2[0] - b2[0], a2[1] - b2[1]))
    d_swap = max(math.hypot(a1[0] - b2[0], a1[1] - b2[1]), math.hypot(a2[0] - b1[0], a2[1] - b1[1]))
    return min(d_direct, d_swap)


def _greedy_edge_match(
    pred_segs: Sequence[Tuple[Tuple[float, float], Tuple[float, float]]],
    gt_segs: Sequence[Tuple[Tuple[float, float], Tuple[float, float]]],
    tol_px: float,
) -> Tuple[int, int, int]:
    if not pred_segs and not gt_segs:
        return 0, 0, 0
    if not pred_segs:
        return 0, 0, len(gt_segs)
    if not gt_segs:
        return 0, len(pred_segs), 0

    pairs: List[Tuple[float, int, int]] = []
    for i, ps in enumerate(pred_segs):
        for j, gs in enumerate(gt_segs):
            dist = _segment_distance(ps, gs)
            if dist <= tol_px:
                pairs.append((dist, i, j))
    pairs.sort(key=lambda item: item[0])

    matched_p = set()
    matched_g = set()
    for _, i, j in pairs:
        if i not in matched_p and j not in matched_g:
            matched_p.add(i)
            matched_g.add(j)

    tp = len(matched_p)
    return tp, len(pred_segs) - tp, len(gt_segs) - tp


def compute_graph_metrics(
    pred: PlanGraph,
    gt: PlanGraph,
    topological_validity_rate: float,
    node_tol_px: float = 12.0,
    edge_tol_px: float = 16.0,
    opening_tol_px: float = 18.0,
) -> GraphMetrics:
    """Evaluate Node F1, Graph Edge F1, and typed Opening F1 between two PlanGraphs."""
    pred_nodes = [(n.x, n.y) for n in pred.nodes]
    gt_nodes = [(n.x, n.y) for n in gt.nodes]
    ntp, nfp, nfn = _greedy_point_match(pred_nodes, gt_nodes, radius=node_tol_px)
    n_prec, n_rec, n_f1 = _prf(ntp, nfp, nfn)

    p_map = pred.node_map()
    g_map = gt.node_map()
    pred_segs = [
        ((p_map[w.source].x, p_map[w.source].y), (p_map[w.target].x, p_map[w.target].y))
        for w in pred.walls
        if w.source in p_map and w.target in p_map
    ]
    gt_segs = [
        ((g_map[w.source].x, g_map[w.source].y), (g_map[w.target].x, g_map[w.target].y))
        for w in gt.walls
        if w.source in g_map and w.target in g_map
    ]
    etp, efp, efn = _greedy_edge_match(pred_segs, gt_segs, tol_px=edge_tol_px)
    e_prec, e_rec, e_f1 = _prf(etp, efp, efn)

    # Match openings strictly within the same semantic kind (door vs window).
    otp = ofp = ofn = 0
    for kind in ("door", "window"):
        p_ops = [(o.x, o.y) for o in pred.openings if o.kind == kind]
        g_ops = [(o.x, o.y) for o in gt.openings if o.kind == kind]
        tp_k, fp_k, fn_k = _greedy_point_match(p_ops, g_ops, radius=opening_tol_px)
        otp += tp_k
        ofp += fp_k
        ofn += fn_k
    o_prec, o_rec, o_f1 = _prf(otp, ofp, ofn)

    return GraphMetrics(
        node_precision=n_prec,
        node_recall=n_rec,
        node_f1=n_f1,
        edge_precision=e_prec,
        edge_recall=e_rec,
        edge_f1=e_f1,
        opening_precision=o_prec,
        opening_recall=o_rec,
        opening_f1=o_f1,
        topological_validity_rate=float(np.clip(topological_validity_rate, 0.0, 1.0)),
    )


def compute_learning_gain(score_before: float, score_after: float) -> float:
    """Delta in target-style accuracy after continual adaptation."""
    return float(score_after - score_before)


def compute_forgetting_rate(old_style_before: float, old_style_after: float) -> float:
    """Non-negative drop in performance on previously mastered styles."""
    return float(max(0.0, old_style_before - old_style_after))


def compute_correction_efficiency(learning_gain: float, num_corrections: int) -> float:
    """Learning gain normalized per user correction."""
    return _safe_div(learning_gain, float(num_corrections))


class ResourceMonitor:
    """Lightweight background sampler measuring elapsed wall-time, peak RAM, and CUDA VRAM."""

    def __init__(self, poll_interval_sec: float = 0.05) -> None:
        self.poll_interval_sec = poll_interval_sec
        self._process = psutil.Process()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._peak_ram_mb = 0.0
        self._start_time = 0.0

    def _sample(self) -> None:
        while not self._stop_event.is_set():
            rss_mb = self._process.memory_info().rss / (1024 * 1024)
            if rss_mb > self._peak_ram_mb:
                self._peak_ram_mb = rss_mb
            self._stop_event.wait(self.poll_interval_sec)

    @contextmanager
    def track(self, device: str = "cpu") -> Iterator[Dict[str, SystemMetrics]]:
        self._peak_ram_mb = self._process.memory_info().rss / (1024 * 1024)
        self._stop_event.clear()
        self._start_time = time.perf_counter()

        torch_mod = None
        if device.startswith("cuda"):
            try:
                import torch  # type: ignore

                if torch.cuda.is_available():
                    torch_mod = torch
                    torch.cuda.reset_peak_memory_stats()
            except ImportError:
                torch_mod = None

        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        holder: Dict[str, SystemMetrics] = {}
        try:
            yield holder
        finally:
            self._stop_event.set()
            if self._thread is not None:
                self._thread.join(timeout=1.0)
            elapsed = time.perf_counter() - self._start_time
            rss_mb = self._process.memory_info().rss / (1024 * 1024)
            self._peak_ram_mb = max(self._peak_ram_mb, rss_mb)
            peak_vram_mb = 0.0
            if torch_mod is not None:
                peak_vram_mb = float(torch_mod.cuda.max_memory_allocated() / (1024 * 1024))
            holder["metrics"] = SystemMetrics(
                elapsed_sec=round(elapsed, 4),
                peak_ram_mb=round(self._peak_ram_mb, 2),
                peak_vram_mb=round(peak_vram_mb, 2),
                device=device,
            )
