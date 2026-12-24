"""Style-balanced Experience Replay & Dark Experience Replay++ (DER++) Memory Buffer.

Prevents catastrophic forgetting during continual adaptation from sparse, partial
human/oracle corrections by:
  1. Maintaining balanced per-style memory slots (old styles like `digital_D0`
     cannot be evicted by a flood of new sketch edits).
  2. Storing explicit `label_mask` vectors so replay updates only supervise
     verified/corrected edges (zero confirmation bias on untouched elements).
  3. Storing historical `stored_logits` so DER++ logit distillation preserves
     previously learned decision boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np


@dataclass
class ReplayGraphMemory:
    """One graph snapshot stored in the continual learning replay buffer."""

    memory_id: str
    style_tag: str
    node_features: np.ndarray     # (N, Fn) float32
    edge_index: np.ndarray        # (2, 2*E) int64
    edge_features: np.ndarray     # (2*E, Fe) float32
    edge_labels: np.ndarray       # (E,) float32 in {0, 1}
    label_mask: np.ndarray        # (E,) bool — True ONLY for verified/corrected edges
    stored_logits: np.ndarray     # (E,) float32 — old model logits for DER++ distillation
    is_bridge: np.ndarray         # (E,) bool


class ExperienceReplayBuffer:
    """Fixed-capacity, style-balanced continual memory buffer supporting DER++."""

    def __init__(self, max_capacity: int = 200, seed: int = 42) -> None:
        if max_capacity <= 0:
            raise ValueError("max_capacity must be positive")
        self.max_capacity = max_capacity
        self._rng = np.random.default_rng(seed)
        self._items: Dict[str, ReplayGraphMemory] = {}

    def __len__(self) -> int:
        return len(self._items)

    def style_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for item in self._items.values():
            counts[item.style_tag] = counts.get(item.style_tag, 0) + 1
        return counts

    def add_or_merge(self, memory: ReplayGraphMemory) -> None:
        """Insert a new memory or merge newly verified edges into an existing plan memory."""
        if memory.memory_id in self._items:
            existing = self._items[memory.memory_id]
            # Union newly verified labels onto existing partial mask
            merged_mask = np.logical_or(existing.label_mask, memory.label_mask)
            merged_labels = existing.edge_labels.copy()
            merged_labels[memory.label_mask] = memory.edge_labels[memory.label_mask]
            self._items[memory.memory_id] = ReplayGraphMemory(
                memory_id=existing.memory_id,
                style_tag=existing.style_tag,
                node_features=memory.node_features,
                edge_index=memory.edge_index,
                edge_features=memory.edge_features,
                edge_labels=merged_labels,
                label_mask=merged_mask,
                stored_logits=existing.stored_logits,  # Keep anchor logits for distillation
                is_bridge=memory.is_bridge,
            )
            return

        self._items[memory.memory_id] = memory
        if len(self._items) > self.max_capacity:
            self._evict_one_from_largest_style(protect_id=memory.memory_id)

    def _evict_one_from_largest_style(self, protect_id: Optional[str] = None) -> None:
        """Evict a random memory from the currently most over-represented style."""
        counts = self.style_counts()
        max_count = max(counts.values())
        largest_styles = [st for st, cnt in counts.items() if cnt == max_count]
        target_style = str(self._rng.choice(largest_styles))
        candidates = [
            mid
            for mid, item in self._items.items()
            if item.style_tag == target_style and mid != protect_id
        ]
        if not candidates:
            candidates = [mid for mid, item in self._items.items() if item.style_tag == target_style]
        evict_id = str(self._rng.choice(candidates))
        del self._items[evict_id]

    def sample(
        self,
        batch_size: int,
        exclude_style: Optional[str] = None,
    ) -> List[ReplayGraphMemory]:
        """Draw a style-stratified mini-batch from memory."""
        pool = [
            item
            for item in self._items.values()
            if (exclude_style is None or item.style_tag != exclude_style)
        ]
        if not pool or batch_size <= 0:
            return []
        if len(pool) <= batch_size:
            return list(pool)

        # Stratified round-robin sampling across styles for balanced rehearsal
        by_style: Dict[str, List[ReplayGraphMemory]] = {}
        for item in pool:
            by_style.setdefault(item.style_tag, []).append(item)

        styles = list(by_style.keys())
        self._rng.shuffle(styles)
        for st in styles:
            self._rng.shuffle(by_style[st])

        sampled: List[ReplayGraphMemory] = []
        cursor = {st: 0 for st in styles}
        while len(sampled) < batch_size:
            progressed = False
            for st in styles:
                idx = cursor[st]
                if idx < len(by_style[st]):
                    sampled.append(by_style[st][idx])
                    cursor[st] += 1
                    progressed = True
                    if len(sampled) >= batch_size:
                        break
            if not progressed:
                break
        return sampled

    def all_items(self) -> List[ReplayGraphMemory]:
        return list(self._items.values())

    def clone(self, seed: Optional[int] = None) -> "ExperienceReplayBuffer":
        """Create an isolated shallow copy of the buffer for fair multi-strategy benchmarking."""
        copy_buf = ExperienceReplayBuffer(max_capacity=self.max_capacity, seed=seed or 42)
        for mid, item in self._items.items():
            copy_buf._items[mid] = ReplayGraphMemory(
                memory_id=item.memory_id,
                style_tag=item.style_tag,
                node_features=item.node_features.copy(),
                edge_index=item.edge_index.copy(),
                edge_features=item.edge_features.copy(),
                edge_labels=item.edge_labels.copy(),
                label_mask=item.label_mask.copy(),
                stored_logits=item.stored_logits.copy(),
                is_bridge=item.is_bridge.copy(),
            )
        return copy_buf
