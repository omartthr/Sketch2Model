"""Query selection strategies for Human-in-the-Loop floor plan learning (Stage 4).

Implements all 6 benchmarked strategies under one unified interface:
  1. `fixed`         : Static baseline (0 queries).
  2. `random`        : Seeded uniform random sampling.
  3. `uncertainty`   : Pure predictive entropy / ensemble variance U(i).
  4. `badge`         : Faithfully implemented BADGE (Ash et al., ICLR 2020) —
                       hallucinated-label gradient embeddings + k-means++ seeding.
  5. `topology_only` : Pure architectural topology violation impact T(i).
  6. `topofeedback`  : Proposed method combining normalized Uncertainty U(i),
                       Topological Impact T(i), and Cross-Plan Representativeness R(i)
                       with greedy MMR diversity selection (supports U/T/R ablations).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

StrategyName = Literal[
    "fixed",
    "random",
    "uncertainty",
    "badge",
    "topology_only",
    "topofeedback",
]

ALL_STRATEGIES: Tuple[StrategyName, ...] = (
    "fixed",
    "random",
    "uncertainty",
    "badge",
    "topology_only",
    "topofeedback",
)


@dataclass
class QueryCandidate:
    """One queryable candidate structural element (wall or gap-bridge edge) in a plan."""

    sample_idx: int
    edge_idx: int
    element_id: str
    prob: float                     # Ensemble mean probability p_i in [0, 1]
    uncertainty: float              # Predictive entropy / epistemic std U(i) >= 0
    topology_impact: float          # Structural violation impact T(i) in [0, 1]
    embedding: np.ndarray           # Feature/GNN embedding z_i (D,) float32
    is_bridge: bool = False
    style_tag: str = "unknown"
    meta: Dict[str, object] = field(default_factory=dict)


@dataclass
class TopoFeedbackConfig:
    """Weights and selection mode for TopoFeedback (supports v1 linear & v2 TopoBADGE ablations)."""

    mode: Literal["topobadge_v2", "linear_v1"] = "topobadge_v2"
    # v2 (TopoBADGE) parameters: topology- & density-modulated gradient embeddings + k-means++
    beta_topology: float = 1.5
    beta_representativeness: float = 0.5
    topology_grad_floor: float = 0.15
    # v1 (Linear U+T+R + MMR) parameters (kept for direct v1 vs v2 ablation)
    w_uncertainty: float = 0.40
    w_topology: float = 0.35
    w_representativeness: float = 0.25
    density_top_k: int = 10
    diversity_lambda: float = 0.25
    bridge_bonus: float = 0.05


def _minmax_norm(values: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return values
    vmin = float(values.min())
    vmax = float(values.max())
    if vmax - vmin < 1e-8:
        return np.zeros_like(values, dtype=np.float32)
    return ((values - vmin) / (vmax - vmin)).astype(np.float32)


def _l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.maximum(norms, 1e-8)


def _kmeans_pp_seed(vectors: np.ndarray, k: int, seed: int = 42) -> List[int]:
    """Select `k` diverse high-norm indices via k-means++ seeding over `(N, D)` vectors."""
    n = vectors.shape[0]
    k_eff = min(k, n)
    if k_eff <= 0:
        return []
    rng = np.random.default_rng(seed)
    norms_sq = np.sum(vectors * vectors, axis=1)
    first = int(np.argmax(norms_sq))
    selected = [first]
    min_dist_sq = np.sum((vectors - vectors[first]) ** 2, axis=1)
    min_dist_sq[first] = 0.0

    for _ in range(1, k_eff):
        total = float(min_dist_sq.sum())
        if total <= 1e-12:
            remaining = [i for i in range(n) if i not in selected]
            nxt = int(rng.choice(remaining))
        else:
            probs_sel = min_dist_sq / total
            nxt = int(rng.choice(n, p=probs_sel))
        selected.append(nxt)
        new_dist_sq = np.sum((vectors - vectors[nxt]) ** 2, axis=1)
        min_dist_sq = np.minimum(min_dist_sq, new_dist_sq)
        min_dist_sq[nxt] = 0.0
    return selected


def _compute_badge_selection(
    candidates: Sequence[QueryCandidate],
    budget: int,
    seed: int = 42,
) -> List[int]:
    """BADGE (Ash et al., ICLR 2020): gradient embeddings + k-means++ seeding.

    For binary edge classification with sigmoid probability p_i and embedding z_i:
      hallucinated label y_hat = 1 if p_i >= 0.5 else 0
      gradient w.r.t. final linear weight: g_i = (p_i - y_hat) * z_i
    """
    n = len(candidates)
    k = min(budget, n)
    if k <= 0:
        return []

    embs = np.stack([c.embedding.astype(np.float32) for c in candidates], axis=0)
    probs = np.array([float(np.clip(c.prob, 1e-6, 1.0 - 1e-6)) for c in candidates], dtype=np.float32)
    y_hat = (probs >= 0.5).astype(np.float32)
    grad_scales = (probs - y_hat)[:, None]
    grad_embs = grad_scales * embs
    return _kmeans_pp_seed(grad_embs, k=k, seed=seed)


def _compute_topobadge_v2_selection(
    candidates: Sequence[QueryCandidate],
    budget: int,
    seed: int = 42,
    config: Optional[TopoFeedbackConfig] = None,
) -> List[int]:
    """TopoFeedback v2 (TopoBADGE): Topology- & density-modulated gradient embeddings + k-means++.

    Generalizes BADGE by modulating gradient embedding magnitude with normalized
    architectural topology violation impact T(i) and cross-plan density R(i):
      g_tilde_i = (1 + beta_T * T_norm(i) + beta_R * R_norm(i)) * g_i
    Includes a small topological floor so confidently-wrong broken walls retain
    non-zero gradient norm instead of vanishing when p_i -> 0 or 1.
    """
    cfg = config or TopoFeedbackConfig()
    n = len(candidates)
    k = min(budget, n)
    if k <= 0:
        return []

    embs = np.stack([c.embedding.astype(np.float32) for c in candidates], axis=0)
    probs = np.array([float(np.clip(c.prob, 1e-6, 1.0 - 1e-6)) for c in candidates], dtype=np.float32)
    y_hat = (probs >= 0.5).astype(np.float32)
    raw_delta = probs - y_hat  # in [-0.5, 0.5]

    t_norm = _minmax_norm(np.array([float(c.topology_impact) for c in candidates], dtype=np.float32))
    r_norm = (
        _minmax_norm(compute_representativeness_density(candidates, top_k=cfg.density_top_k))
        if cfg.beta_representativeness > 0.0
        else np.zeros(n, dtype=np.float32)
    )

    # Preserve sign while enforcing a small floor for topologically broken edges
    signs = np.where(raw_delta >= 0.0, 1.0, -1.0).astype(np.float32)
    eff_mag = np.maximum(np.abs(raw_delta), cfg.topology_grad_floor * t_norm)
    topo_mod = 1.0 + cfg.beta_topology * t_norm + cfg.beta_representativeness * r_norm
    mod_grad_embs = (signs * eff_mag * topo_mod)[:, None] * embs
    return _kmeans_pp_seed(mod_grad_embs, k=k, seed=seed)


def compute_representativeness_density(
    candidates: Sequence[QueryCandidate],
    top_k: int = 10,
) -> np.ndarray:
    """Measure how frequently an uncertain pattern recurs across the incoming candidate pool.

    Uses uncertainty-weighted mean top-k cosine similarity in embedding space so
    systemic style errors (repeated across plans) outrank isolated one-off noise.
    """
    n = len(candidates)
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    if n == 1:
        return np.ones(1, dtype=np.float32)

    embs = np.stack([c.embedding.astype(np.float32) for c in candidates], axis=0)
    normed = _l2_normalize_rows(embs)
    sim = normed @ normed.T  # (N, N) cosine similarity in [-1, 1]
    np.fill_diagonal(sim, -1.0)

    # Weight neighbors by their uncertainty so density focuses on recurring *error* modes
    u_raw = np.array([max(0.0, float(c.uncertainty)) for c in candidates], dtype=np.float32)
    u_weights = 0.25 + 0.75 * _minmax_norm(u_raw)
    weighted_sim = np.clip(sim, 0.0, 1.0) * u_weights[None, :]

    k_eff = min(max(1, top_k), n - 1)
    # Partition top-k similarities per row
    top_vals = np.partition(weighted_sim, n - k_eff, axis=1)[:, n - k_eff :]
    return top_vals.mean(axis=1).astype(np.float32)


def _compute_topofeedback_selection(
    candidates: Sequence[QueryCandidate],
    budget: int,
    config: Optional[TopoFeedbackConfig] = None,
) -> Tuple[List[int], np.ndarray]:
    """TopoFeedback: U(i) + T(i) + R(i) base score with greedy MMR diversity selection."""
    cfg = config or TopoFeedbackConfig()
    n = len(candidates)
    k = min(budget, n)
    if k <= 0:
        return [], np.zeros(n, dtype=np.float32)

    u_norm = _minmax_norm(np.array([float(c.uncertainty) for c in candidates], dtype=np.float32))
    t_norm = _minmax_norm(np.array([float(c.topology_impact) for c in candidates], dtype=np.float32))
    r_norm = _minmax_norm(compute_representativeness_density(candidates, top_k=cfg.density_top_k))
    bridge_vec = np.array([1.0 if c.is_bridge else 0.0 for c in candidates], dtype=np.float32)

    base_scores = (
        cfg.w_uncertainty * u_norm
        + cfg.w_topology * t_norm
        + cfg.w_representativeness * r_norm
        + cfg.bridge_bonus * bridge_vec
    )

    if cfg.diversity_lambda <= 0.0 or k == 1:
        order = np.argsort(-base_scores)[:k].tolist()
        return order, base_scores

    embs = _l2_normalize_rows(np.stack([c.embedding.astype(np.float32) for c in candidates], axis=0))
    sim_matrix = np.clip(embs @ embs.T, 0.0, 1.0)

    selected: List[int] = []
    chosen_mask = np.zeros(n, dtype=bool)
    max_sim_to_selected = np.zeros(n, dtype=np.float32)

    for step in range(k):
        if step == 0:
            effective = base_scores.copy()
        else:
            effective = base_scores - cfg.diversity_lambda * max_sim_to_selected
        effective[chosen_mask] = -1e9
        best_idx = int(np.argmax(effective))
        selected.append(best_idx)
        chosen_mask[best_idx] = True
        max_sim_to_selected = np.maximum(max_sim_to_selected, sim_matrix[:, best_idx])

    return selected, base_scores


def select_queries(
    candidates: Sequence[QueryCandidate],
    budget: int,
    strategy: StrategyName,
    seed: int = 42,
    topo_config: Optional[TopoFeedbackConfig] = None,
) -> List[int]:
    """Select up to `budget` candidate indices according to the requested AL strategy."""
    n = len(candidates)
    k = min(max(0, int(budget)), n)
    if k == 0 or strategy == "fixed":
        return []

    rng = np.random.default_rng(seed)

    if strategy == "random":
        return rng.choice(n, size=k, replace=False).tolist()

    if strategy == "uncertainty":
        # Tiny deterministic jitter breaks exact ties cleanly
        scores = np.array([float(c.uncertainty) for c in candidates], dtype=np.float64)
        scores += rng.uniform(0.0, 1e-7, size=n)
        return np.argsort(-scores)[:k].tolist()

    if strategy == "topology_only":
        scores = np.array([float(c.topology_impact) for c in candidates], dtype=np.float64)
        scores += rng.uniform(0.0, 1e-7, size=n)
        return np.argsort(-scores)[:k].tolist()

    if strategy == "badge":
        return _compute_badge_selection(candidates, budget=k, seed=seed)

    if strategy == "topofeedback":
        cfg = topo_config or TopoFeedbackConfig()
        if cfg.mode == "topobadge_v2":
            return _compute_topobadge_v2_selection(candidates, budget=k, seed=seed, config=cfg)
        selected, _ = _compute_topofeedback_selection(candidates, budget=k, config=cfg)
        return selected

    raise ValueError(f"Unknown query strategy: {strategy}")
