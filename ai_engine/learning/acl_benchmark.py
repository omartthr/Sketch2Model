"""Simulated Oracle Active Continual Learning (ACL) Benchmark Harness (Stages 3–4).

Runs fair, isolated, multi-seed comparisons across all 6 strategies:
  `fixed`, `random`, `uncertainty`, `badge`, `topology_only`, `topofeedback`
plus Replay vs. No-Replay catastrophic forgetting ablations and U/T/R ablations.

Strictly enforces:
  - Identical starting weights & replay buffer for every strategy in each seed.
  - Zero oracle peeking during query selection (GT labels are only revealed for
    the exact `budget` candidate edges chosen by the strategy).
  - Separate evaluation of target unseen style (Learning Gain) vs. previously
    mastered styles (Forgetting Rate).
"""

from __future__ import annotations

import copy
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ai_engine.graph.candidate_builder import CandidateGraphData, apply_gnn_edge_predictions
from ai_engine.learning.continual_trainer import ContinualConfig, adapt_gnn_ensemble_continual
from ai_engine.learning.query_strategies import (
    QueryCandidate,
    StrategyName,
    TopoFeedbackConfig,
    select_queries,
)
from ai_engine.learning.replay_buffer import ExperienceReplayBuffer, ReplayGraphMemory
from ai_engine.metrics import (
    compute_correction_efficiency,
    compute_forgetting_rate,
    compute_graph_metrics,
    compute_learning_gain,
)
from ai_engine.models.topo_gnn import TopoGNNEnsemble
from ai_engine.schemas import PlanGraph
from ai_engine.topology import compute_element_topology_impact, validate_topology


@dataclass
class PlanCandidateBundle:
    """One floor plan pre-extracted into candidate graph + hidden oracle GT edge labels."""

    image_id: str
    style_tag: str
    raw_graph: PlanGraph
    gt_graph: PlanGraph
    cand_graph: CandidateGraphData
    gt_edge_labels: np.ndarray  # (E,) float32 in {0, 1} — hidden from query selection


def _edge_binary_f1(probs: np.ndarray, targets: np.ndarray, threshold: float = 0.5) -> float:
    if probs.size == 0:
        return 1.0
    preds = (probs >= threshold).astype(np.int32)
    gts = (targets >= 0.5).astype(np.int32)
    tp = int(np.logical_and(preds == 1, gts == 1).sum())
    fp = int(np.logical_and(preds == 1, gts == 0).sum())
    fn = int(np.logical_and(preds == 0, gts == 1).sum())
    if tp == 0 and fp == 0 and fn == 0:
        return 1.0
    denom = 2 * tp + fp + fn
    return float(2.0 * tp / denom) if denom > 0 else 0.0


@torch.no_grad()
def evaluate_ensemble_on_bundles(
    ensemble: TopoGNNEnsemble,
    bundles: Sequence[PlanCandidateBundle],
    device: Optional[torch.device] = None,
) -> Dict[str, float]:
    """Evaluate Graph Edge F1, Edge Classification F1, TVR, and Closed Rooms on a bundle list."""
    if not bundles:
        return {
            "edge_cls_f1": 0.0,
            "bridge_cls_f1": 0.0,
            "graph_edge_f1": 0.0,
            "node_f1": 0.0,
            "tvr": 0.0,
            "avg_rooms": 0.0,
        }

    dev = device or next(ensemble.parameters()).device
    edge_cls_f1s, bridge_f1s, graph_ef1s, node_f1s, tvrs, rooms_list = [], [], [], [], [], []

    for b in bundles:
        cand = b.cand_graph
        if len(cand.undirected_edges) == 0:
            topo = validate_topology(b.raw_graph)
            gm = compute_graph_metrics(b.raw_graph, b.gt_graph, topo.topological_validity_rate)
            graph_ef1s.append(gm.edge_f1)
            node_f1s.append(gm.node_f1)
            tvrs.append(topo.topological_validity_rate)
            rooms_list.append(topo.num_rooms)
            continue

        out = ensemble.predict_with_uncertainty(
            torch.from_numpy(cand.node_features).to(dev),
            torch.from_numpy(cand.edge_index).to(dev),
            torch.from_numpy(cand.edge_features).to(dev),
        )
        probs_np = out["mean_prob"].cpu().numpy()
        uncerts_np = out["entropy"].cpu().numpy()

        edge_cls_f1s.append(_edge_binary_f1(probs_np, b.gt_edge_labels))
        bridge_mask = np.array([e.is_bridge for e in cand.undirected_edges], dtype=bool)
        if bridge_mask.any():
            bridge_f1s.append(_edge_binary_f1(probs_np[bridge_mask], b.gt_edge_labels[bridge_mask]))

        refined = apply_gnn_edge_predictions(
            b.raw_graph, cand, probs_np.tolist(), uncerts_np.tolist()
        )
        topo = validate_topology(refined)
        gm = compute_graph_metrics(refined, b.gt_graph, topo.topological_validity_rate)
        graph_ef1s.append(gm.edge_f1)
        node_f1s.append(gm.node_f1)
        tvrs.append(topo.topological_validity_rate)
        rooms_list.append(topo.num_rooms)

    return {
        "edge_cls_f1": round(float(np.mean(edge_cls_f1s)) if edge_cls_f1s else 0.0, 4),
        "bridge_cls_f1": round(float(np.mean(bridge_f1s)) if bridge_f1s else 0.0, 4),
        "graph_edge_f1": round(float(np.mean(graph_ef1s)), 4),
        "node_f1": round(float(np.mean(node_f1s)), 4),
        "tvr": round(float(np.mean(tvrs)), 4),
        "avg_rooms": round(float(np.mean(rooms_list)), 2),
    }


@torch.no_grad()
def extract_query_candidates(
    ensemble: TopoGNNEnsemble,
    adapt_pool: Sequence[PlanCandidateBundle],
    device: Optional[torch.device] = None,
) -> Tuple[List[QueryCandidate], Dict[int, np.ndarray]]:
    """Build queryable candidate pool with ensemble uncertainty U(i), topology T(i), and embeddings.

    Returns:
        candidates: Flat list of QueryCandidate items across all plans in `adapt_pool`.
        anchor_logits_by_sample: Mean pre-update logits per plan (used for DER++ memory anchor).
    """
    dev = device or next(ensemble.parameters()).device
    candidates: List[QueryCandidate] = []
    anchor_logits_by_sample: Dict[int, np.ndarray] = {}

    for s_idx, bundle in enumerate(adapt_pool):
        cand = bundle.cand_graph
        if len(cand.undirected_edges) == 0:
            anchor_logits_by_sample[s_idx] = np.zeros(0, dtype=np.float32)
            continue

        out = ensemble.predict_with_uncertainty(
            torch.from_numpy(cand.node_features).to(dev),
            torch.from_numpy(cand.edge_index).to(dev),
            torch.from_numpy(cand.edge_features).to(dev),
        )
        probs = out["mean_prob"].cpu().numpy()
        entropies = out["entropy"].cpu().numpy()
        epistemic_var = out["epistemic_var"].cpu().numpy()
        embs = out["edge_embeddings"].cpu().numpy()

        # Store safe logit anchor from ensemble mean probability for DER++
        p_clip = np.clip(probs, 1e-5, 1.0 - 1e-5)
        anchor_logits_by_sample[s_idx] = np.log(p_clip / (1.0 - p_clip)).astype(np.float32)

        # Compute per-element structural topology violation impact T(i)
        topo_rep = validate_topology(bundle.raw_graph)
        elem_impact = compute_element_topology_impact(bundle.raw_graph, topo_rep)

        for e_idx, meta in enumerate(cand.undirected_edges):
            # Combine incident node & wall violation severity; bridge edges connecting dangling
            # endpoints directly resolve open-wall / room-leakage violations.
            t_src = elem_impact.get(meta.src_id, 0.0)
            t_dst = elem_impact.get(meta.dst_id, 0.0)
            t_wall = elem_impact.get(meta.wall_id, 0.0) if meta.wall_id else 0.0
            t_score = min(1.0, max(t_wall, 0.5 * (t_src + t_dst)) + (0.25 if meta.is_bridge else 0.0))

            # Combined uncertainty signal (normalized entropy + epistemic disagreement)
            u_score = float(entropies[e_idx] + 2.0 * epistemic_var[e_idx])
            eid = meta.wall_id or f"bridge_{meta.src_id}_{meta.dst_id}"

            candidates.append(
                QueryCandidate(
                    sample_idx=s_idx,
                    edge_idx=e_idx,
                    element_id=eid,
                    prob=float(probs[e_idx]),
                    uncertainty=u_score,
                    topology_impact=float(t_score),
                    embedding=embs[e_idx],
                    is_bridge=meta.is_bridge,
                    style_tag=bundle.style_tag,
                )
            )
    return candidates, anchor_logits_by_sample


def build_base_replay_buffer(
    ensemble: TopoGNNEnsemble,
    old_bundles: Sequence[PlanCandidateBundle],
    max_capacity: int = 200,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> ExperienceReplayBuffer:
    """Seed an ExperienceReplayBuffer with fully verified old-style memories + anchor logits."""
    dev = device or next(ensemble.parameters()).device
    buf = ExperienceReplayBuffer(max_capacity=max_capacity, seed=seed)
    for b in old_bundles:
        cand = b.cand_graph
        if len(cand.undirected_edges) == 0:
            continue
        out = ensemble.predict_with_uncertainty(
            torch.from_numpy(cand.node_features).to(dev),
            torch.from_numpy(cand.edge_index).to(dev),
            torch.from_numpy(cand.edge_features).to(dev),
        )
        probs = np.clip(out["mean_prob"].cpu().numpy(), 1e-5, 1.0 - 1e-5)
        logits = np.log(probs / (1.0 - probs)).astype(np.float32)
        buf.add_or_merge(
            ReplayGraphMemory(
                memory_id=f"{b.style_tag}::{b.image_id}",
                style_tag=b.style_tag,
                node_features=cand.node_features.copy(),
                edge_index=cand.edge_index.copy(),
                edge_features=cand.edge_features.copy(),
                edge_labels=b.gt_edge_labels.copy(),
                label_mask=np.ones(len(cand.undirected_edges), dtype=bool),
                stored_logits=logits,
                is_bridge=np.array([e.is_bridge for e in cand.undirected_edges], dtype=bool),
            )
        )
    return buf


def run_acl_trial(
    base_ensemble: TopoGNNEnsemble,
    base_replay_buffer: ExperienceReplayBuffer,
    adapt_pool: Sequence[PlanCandidateBundle],
    target_test_bundles: Sequence[PlanCandidateBundle],
    old_style_bundles: Sequence[PlanCandidateBundle],
    strategy: StrategyName,
    budget: int,
    seed: int = 42,
    cl_config: Optional[ContinualConfig] = None,
    topo_config: Optional[TopoFeedbackConfig] = None,
    device: Optional[torch.device] = None,
    precomputed_target_before: Optional[Dict[str, float]] = None,
    precomputed_old_before: Optional[Dict[str, float]] = None,
    precomputed_candidates: Optional[Tuple[List[QueryCandidate], Dict[int, np.ndarray]]] = None,
) -> Dict[str, object]:
    """Execute one isolated, fair Oracle Active Continual Learning trial."""
    dev = device or next(base_ensemble.parameters()).device
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Isolate model & memory buffer so strategies never contaminate one another
    model = copy.deepcopy(base_ensemble).to(dev)
    replay_buf = base_replay_buffer.clone(seed=seed)

    target_before = (
        precomputed_target_before
        if precomputed_target_before is not None
        else evaluate_ensemble_on_bundles(model, target_test_bundles, device=dev)
    )
    old_before = (
        precomputed_old_before
        if precomputed_old_before is not None
        else evaluate_ensemble_on_bundles(model, old_style_bundles, device=dev)
    )

    if strategy == "fixed" or budget <= 0:
        return {
            "strategy": strategy,
            "budget": 0,
            "seed": seed,
            "use_replay": bool((cl_config or ContinualConfig()).use_replay),
            "target_before": target_before,
            "target_after": target_before,
            "old_before": old_before,
            "old_after": old_before,
            "learning_gain_edge_cls_f1": 0.0,
            "learning_gain_graph_edge_f1": 0.0,
            "learning_gain_tvr": 0.0,
            "forgetting_rate_edge_cls_f1": 0.0,
            "forgetting_rate_graph_edge_f1": 0.0,
            "correction_efficiency_edge_cls": 0.0,
            "correction_efficiency_graph_edge": 0.0,
            "num_queried_edges": 0,
        }

    # 1. Query selection without peeking at oracle GT (reuse cached pre-update candidates if provided)
    if precomputed_candidates is not None:
        candidates, anchor_logits = precomputed_candidates
    else:
        candidates, anchor_logits = extract_query_candidates(model, adapt_pool, device=dev)
    chosen_indices = select_queries(
        candidates,
        budget=budget,
        strategy=strategy,
        seed=seed,
        topo_config=topo_config,
    )

    # 2. Simulated Oracle reveals GT strictly for the chosen candidate edges
    by_sample: Dict[int, List[int]] = defaultdict(list)
    for c_idx in chosen_indices:
        c = candidates[c_idx]
        by_sample[c.sample_idx].append(c.edge_idx)

    new_memories: List[ReplayGraphMemory] = []
    for s_idx, edge_idxs in by_sample.items():
        b = adapt_pool[s_idx]
        cand = b.cand_graph
        n_e = len(cand.undirected_edges)
        mask = np.zeros(n_e, dtype=bool)
        partial_labels = np.zeros(n_e, dtype=np.float32)
        for ei in edge_idxs:
            mask[ei] = True
            partial_labels[ei] = float(b.gt_edge_labels[ei])

        new_memories.append(
            ReplayGraphMemory(
                memory_id=f"{b.style_tag}::{b.image_id}",
                style_tag=b.style_tag,
                node_features=cand.node_features.copy(),
                edge_index=cand.edge_index.copy(),
                edge_features=cand.edge_features.copy(),
                edge_labels=partial_labels,
                label_mask=mask,
                stored_logits=anchor_logits[s_idx].copy(),
                is_bridge=np.array([e.is_bridge for e in cand.undirected_edges], dtype=bool),
            )
        )

    # 3. Masked Continual Learning update (DER++ Replay optional for ablation)
    train_stats = adapt_gnn_ensemble_continual(
        model,
        new_memories=new_memories,
        replay_buffer=replay_buf,
        config=cl_config,
        device=dev,
    )

    target_after = evaluate_ensemble_on_bundles(model, target_test_bundles, device=dev)
    old_after = evaluate_ensemble_on_bundles(model, old_style_bundles, device=dev)

    lg_cls = compute_learning_gain(target_before["edge_cls_f1"], target_after["edge_cls_f1"])
    lg_graph = compute_learning_gain(target_before["graph_edge_f1"], target_after["graph_edge_f1"])
    lg_tvr = compute_learning_gain(target_before["tvr"], target_after["tvr"])
    fg_cls = compute_forgetting_rate(old_before["edge_cls_f1"], old_after["edge_cls_f1"])
    fg_graph = compute_forgetting_rate(old_before["graph_edge_f1"], old_after["graph_edge_f1"])

    n_q = len(chosen_indices)
    return {
        "strategy": strategy,
        "budget": budget,
        "seed": seed,
        "use_replay": bool((cl_config or ContinualConfig()).use_replay),
        "target_before": target_before,
        "target_after": target_after,
        "old_before": old_before,
        "old_after": old_after,
        "learning_gain_edge_cls_f1": round(lg_cls, 4),
        "learning_gain_graph_edge_f1": round(lg_graph, 4),
        "learning_gain_tvr": round(lg_tvr, 4),
        "forgetting_rate_edge_cls_f1": round(fg_cls, 4),
        "forgetting_rate_graph_edge_f1": round(fg_graph, 4),
        "correction_efficiency_edge_cls": round(compute_correction_efficiency(lg_cls, n_q), 6),
        "correction_efficiency_graph_edge": round(compute_correction_efficiency(lg_graph, n_q), 6),
        "num_queried_edges": n_q,
        "train_stats": train_stats,
    }
