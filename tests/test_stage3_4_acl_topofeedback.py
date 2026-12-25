"""Stage 3 & 4 local CPU unit tests: all 6 query strategies (including BADGE & TopoFeedback),
MMR diversity, representativeness density, and style-balanced DER++ ExperienceReplayBuffer.
"""

from __future__ import annotations

import numpy as np
import pytest

from ai_engine.learning.query_strategies import (
    ALL_STRATEGIES,
    QueryCandidate,
    TopoFeedbackConfig,
    compute_representativeness_density,
    select_queries,
)
from ai_engine.learning.replay_buffer import ExperienceReplayBuffer, ReplayGraphMemory


def _make_clustered_candidates() -> list[QueryCandidate]:
    """Create 30 synthetic candidates with 2 recurring error clusters + 1 isolated noisy outlier."""
    rng = np.random.default_rng(7)
    cands: list[QueryCandidate] = []

    # Cluster 0 (12 recurring door-gap errors): high uncertainty + high topology impact + tight cluster
    center_0 = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    for i in range(12):
        emb = center_0 + rng.normal(0.0, 0.05, size=6).astype(np.float32)
        cands.append(
            QueryCandidate(
                sample_idx=i,
                edge_idx=0,
                element_id=f"c0_{i}",
                prob=0.50,
                uncertainty=0.85 + 0.005 * i,
                topology_impact=0.90,
                embedding=emb,
                is_bridge=True,
                style_tag="style_c",
            )
        )

    # Cluster 1 (12 recurring corner-break errors): high uncertainty + high topology impact + orthogonal cluster
    center_1 = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    for i in range(12):
        emb = center_1 + rng.normal(0.0, 0.05, size=6).astype(np.float32)
        cands.append(
            QueryCandidate(
                sample_idx=20 + i,
                edge_idx=1,
                element_id=f"c1_{i}",
                prob=0.48,
                uncertainty=0.82 + 0.004 * i,
                topology_impact=0.88,
                embedding=emb,
                is_bridge=True,
                style_tag="style_c",
            )
        )

    # 6 low-impact / confident background walls + 1 isolated high-entropy noise outlier (idx 29)
    for i in range(5):
        emb = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32) + rng.normal(0, 0.1, size=6).astype(np.float32)
        cands.append(
            QueryCandidate(
                sample_idx=40 + i,
                edge_idx=2,
                element_id=f"bg_{i}",
                prob=0.96,
                uncertainty=0.05,
                topology_impact=0.0,
                embedding=emb,
                is_bridge=False,
                style_tag="style_c",
            )
        )
    # Isolated outlier: highest raw entropy (0.99), zero topology impact, orthogonal lonely embedding
    cands.append(
        QueryCandidate(
            sample_idx=99,
            edge_idx=0,
            element_id="isolated_outlier",
            prob=0.50,
            uncertainty=0.99,
            topology_impact=0.0,
            embedding=np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32),
            is_bridge=False,
            style_tag="style_c",
        )
    )
    return cands


def test_all_six_strategies_obey_budget_and_uniqueness() -> None:
    cands = _make_clustered_candidates()
    for strat in ALL_STRATEGIES:
        sel = select_queries(cands, budget=6, strategy=strat, seed=42)
        if strat == "fixed":
            assert sel == []
        else:
            assert len(sel) == 6
            assert len(set(sel)) == 6
            assert all(0 <= i < len(cands) for i in sel)


def test_uncertainty_vs_topofeedback_rejects_isolated_zero_topology_outlier() -> None:
    cands = _make_clustered_candidates()
    outlier_idx = len(cands) - 1

    # Pure uncertainty picks the isolated zero-topology outlier first!
    u_sel = select_queries(cands, budget=4, strategy="uncertainty", seed=42)
    assert u_sel[0] == outlier_idx

    # Representativeness density should be much higher for recurring clusters than the lonely outlier
    dens = compute_representativeness_density(cands, top_k=6)
    assert float(dens[0]) > float(dens[outlier_idx]) + 0.3

    # TopoFeedback v1 (linear U+T+R with MMR diversity) should pick from BOTH recurring error clusters
    # and NOT waste its first picks on the isolated zero-topology outlier
    tf_sel = select_queries(
        cands,
        budget=4,
        strategy="topofeedback",
        topo_config=TopoFeedbackConfig(
            mode="linear_v1",
            w_uncertainty=0.35,
            w_topology=0.35,
            w_representativeness=0.30,
            diversity_lambda=0.35,
        ),
    )
    assert outlier_idx not in tf_sel
    selected_prefixes = {cands[i].element_id.split("_")[0] for i in tf_sel}
    assert {"c0", "c1"}.issubset(selected_prefixes)


def test_topofeedback_v2_topobadge_prioritizes_topology_and_diversity() -> None:
    cands = _make_clustered_candidates()
    outlier_idx = len(cands) - 1

    # TopoFeedback v2 (TopoBADGE) modulates gradient embeddings with T(i) and R(i) + k-means++:
    # first pick must come from high-topology recurring cluster (NOT zero-topology outlier),
    # and budget=4 must cover both recurring error clusters.
    v2_sel = select_queries(
        cands,
        budget=4,
        strategy="topofeedback",
        seed=42,
        topo_config=TopoFeedbackConfig(
            mode="topobadge_v2",
            beta_topology=1.5,
            beta_representativeness=0.5,
            topology_grad_floor=0.15,
        ),
    )
    assert len(v2_sel) == 4
    assert v2_sel[0] != outlier_idx
    selected_prefixes = {cands[i].element_id.split("_")[0] for i in v2_sel}
    assert {"c0", "c1"}.issubset(selected_prefixes)


def test_badge_covers_multiple_gradient_clusters() -> None:
    cands = _make_clustered_candidates()
    sel = select_queries(cands, budget=4, strategy="badge", seed=42)
    assert len(sel) == 4
    prefixes = {cands[i].element_id.split("_")[0] for i in sel}
    # k-means++ seeding over orthogonal gradient embeddings must cover >=2 distinct clusters
    assert len(prefixes) >= 2


def test_replay_buffer_style_balanced_eviction_and_partial_merge() -> None:
    buf = ExperienceReplayBuffer(max_capacity=10, seed=42)

    def _dummy_mem(mid: str, style: str, mask_idx: int, label_val: float, logit_val: float) -> ReplayGraphMemory:
        mask = np.zeros(4, dtype=bool)
        mask[mask_idx] = True
        labels = np.zeros(4, dtype=np.float32)
        labels[mask_idx] = label_val
        return ReplayGraphMemory(
            memory_id=mid,
            style_tag=style,
            node_features=np.zeros((3, 8), dtype=np.float32),
            edge_index=np.array([[0, 1, 1, 2, 1, 0, 2, 1], [1, 2, 0, 1, 0, 1, 1, 2]], dtype=np.int64),
            edge_features=np.zeros((8, 10), dtype=np.float32),
            edge_labels=labels,
            label_mask=mask,
            stored_logits=np.full(4, logit_val, dtype=np.float32),
            is_bridge=np.array([False, False, True, True], dtype=bool),
        )

    # Seed 5 old digital_D0 memories
    for i in range(5):
        buf.add_or_merge(_dummy_mem(f"d0_{i}", "digital_D0", 0, 1.0, 2.0))

    # Flood buffer with 20 new style_d memories; style-balanced eviction must preserve digital_D0!
    for i in range(20):
        buf.add_or_merge(_dummy_mem(f"sd_{i}", "style_d", 1, 0.0, -1.0))

    assert len(buf) == 10
    counts = buf.style_counts()
    assert counts["digital_D0"] == 5
    assert counts["style_d"] == 5

    # Merging a second partial correction on an existing memory unions the mask and keeps anchor logits
    buf.add_or_merge(_dummy_mem("d0_0", "digital_D0", 2, 1.0, 99.0))
    merged = next(m for m in buf.all_items() if m.memory_id == "d0_0")
    assert bool(merged.label_mask[0]) is True
    assert bool(merged.label_mask[2]) is True
    assert bool(merged.label_mask[1]) is False
    # Original anchor logit (2.0) must be preserved for DER++ distillation
    assert float(merged.stored_logits[0]) == pytest.approx(2.0)

    # Stratified sampling returns both styles
    batch = buf.sample(batch_size=4)
    assert len(batch) == 4
    assert len({m.style_tag for m in batch}) == 2

    # Cloned buffer is isolated
    cloned = buf.clone(seed=99)
    cloned.add_or_merge(_dummy_mem("extra", "style_x", 0, 1.0, 0.0))
    assert "style_x" not in buf.style_counts()
