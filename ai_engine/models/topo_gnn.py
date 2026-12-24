"""Pure-PyTorch Edge-Aware GATv2 Topological Refiner & Deep Ensemble (Stage 2–4).

Implemented using pure vectorized PyTorch (`index_add_` + numerically stable segment
softmax) so it runs identically on CPU and CUDA with ZERO dependency on compiled
`torch-geometric` / `torch-scatter` binary wheels.

Supports:
  - Dynamic GATv2 attention incorporating both node and edge features (Brody et al., ICLR 2022).
  - Undirected edge classification (prune spurious walls + accept gap-closing bridges).
  - Deep Ensemble uncertainty estimation (`TopoGNNEnsemble`) returning predictive mean,
    epistemic variance, and binary entropy for Stage 4 `TopoFeedback`.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ai_engine.graph.candidate_builder import EDGE_GEO_DIM, NODE_GEO_DIM


def _segment_softmax(scores: torch.Tensor, dst_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Numerically stable per-destination-node softmax over edge scores `(E_dir, H)`."""
    if scores.numel() == 0:
        return scores
    # Compute max per destination node for numerical stability
    max_per_node = torch.full(
        (num_nodes, scores.shape[1]),
        float("-inf"),
        device=scores.device,
        dtype=scores.dtype,
    )
    max_per_node.scatter_reduce_(
        0,
        dst_index.unsqueeze(1).expand_as(scores),
        scores,
        reduce="amax",
        include_self=True,
    )
    shifted = scores - max_per_node[dst_index]
    exp_scores = torch.exp(shifted)
    denom = torch.zeros((num_nodes, scores.shape[1]), device=scores.device, dtype=scores.dtype)
    denom.index_add_(0, dst_index, exp_scores)
    return exp_scores / denom[dst_index].clamp(min=1e-8)


class PureGATv2Layer(nn.Module):
    """Edge-feature-aware GATv2 message passing layer in pure PyTorch."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        edge_dim: int,
        heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if out_dim % heads != 0:
            raise ValueError(f"out_dim ({out_dim}) must be divisible by heads ({heads})")
        self.heads = heads
        self.head_dim = out_dim // heads

        self.lin_src = nn.Linear(in_dim, out_dim, bias=False)
        self.lin_dst = nn.Linear(in_dim, out_dim, bias=False)
        self.lin_edge = nn.Linear(edge_dim, out_dim, bias=False)
        self.attn_vec = nn.Parameter(torch.empty(heads, self.head_dim))
        nn.init.xavier_uniform_(self.attn_vec)

        self.res_proj = nn.Linear(in_dim, out_dim, bias=False) if in_dim != out_dim else nn.Identity()
        self.norm = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        num_nodes = x.shape[0]
        if num_nodes == 0 or edge_index.shape[1] == 0:
            return self.norm(self.res_proj(x))

        src, dst = edge_index[0], edge_index[1]
        h_src = self.lin_src(x).view(num_nodes, self.heads, self.head_dim)
        h_dst = self.lin_dst(x).view(num_nodes, self.heads, self.head_dim)
        h_edge = self.lin_edge(edge_attr).view(-1, self.heads, self.head_dim)

        # GATv2 dynamic attention: a^T LeakyReLU(W_s h_i + W_t h_j + W_e e_ij)
        msg_pre = F.leaky_relu(h_src[src] + h_dst[dst] + h_edge, negative_slope=0.2)
        attn_scores = (msg_pre * self.attn_vec.unsqueeze(0)).sum(dim=-1)  # (E_dir, H)
        alpha = _segment_softmax(attn_scores, dst, num_nodes)
        alpha = self.dropout(alpha)

        weighted_msg = (h_src[src] + h_edge) * alpha.unsqueeze(-1)  # (E_dir, H, D)
        agg = torch.zeros((num_nodes, self.heads, self.head_dim), device=x.device, dtype=x.dtype)
        agg.index_add_(0, dst, weighted_msg)
        out = agg.reshape(num_nodes, self.heads * self.head_dim)
        return self.norm(self.res_proj(x) + self.dropout(out))


class TopoGATv2Refiner(nn.Module):
    """3-layer edge-aware GATv2 predicting validity of existing walls and gap-bridge edges."""

    def __init__(
        self,
        node_in_dim: int = NODE_GEO_DIM,
        edge_in_dim: int = EDGE_GEO_DIM,
        hidden_dim: int = 64,
        heads: int = 4,
        num_layers: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.node_in_dim = node_in_dim
        self.edge_in_dim = edge_in_dim
        self.hidden_dim = hidden_dim

        self.node_enc = nn.Sequential(
            nn.Linear(node_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.edge_enc = nn.Sequential(
            nn.Linear(edge_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.layers = nn.ModuleList(
            [
                PureGATv2Layer(hidden_dim, hidden_dim, hidden_dim, heads=heads, dropout=dropout)
                for _ in range(num_layers)
            ]
        )
        # Symmetric edge readout on undirected pairs (u, v): [h_u + h_v, |h_u - h_v|, e_uv]
        self.edge_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        node_x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        h = self.node_enc(node_x)
        e = self.edge_enc(edge_attr)
        for layer in self.layers:
            h = layer(h, edge_index, e)

        # First half of bidirectional edges corresponds to the E undirected candidate edges
        num_undir = edge_index.shape[1] // 2
        if num_undir == 0:
            empty = torch.zeros(0, device=node_x.device, dtype=node_x.dtype)
            return {"edge_logits": empty, "edge_embeddings": torch.zeros((0, self.hidden_dim * 3), device=node_x.device), "node_embeddings": h}

        u = edge_index[0, :num_undir]
        v = edge_index[1, :num_undir]
        hu, hv = h[u], h[v]
        eu = e[:num_undir]
        pair_feat = torch.cat([hu + hv, torch.abs(hu - hv), eu], dim=-1)
        logits = self.edge_mlp(pair_feat).squeeze(-1)
        return {
            "edge_logits": logits,
            "edge_embeddings": pair_feat,
            "node_embeddings": h,
        }


class TopoGNNEnsemble(nn.Module):
    """Lightweight Deep Ensemble of K TopoGATv2Refiner models for calibrated uncertainty."""

    def __init__(
        self,
        num_members: int = 5,
        node_in_dim: int = NODE_GEO_DIM,
        edge_in_dim: int = EDGE_GEO_DIM,
        hidden_dim: int = 64,
        heads: int = 4,
        num_layers: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.members = nn.ModuleList(
            [
                TopoGATv2Refiner(
                    node_in_dim=node_in_dim,
                    edge_in_dim=edge_in_dim,
                    hidden_dim=hidden_dim,
                    heads=heads,
                    num_layers=num_layers,
                    dropout=dropout,
                )
                for _ in range(num_members)
            ]
        )

    @torch.no_grad()
    def predict_with_uncertainty(
        self,
        node_x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Return ensemble mean probability, epistemic variance, and predictive entropy."""
        member_probs: List[torch.Tensor] = []
        member_embs: List[torch.Tensor] = []
        for m in self.members:
            m.eval()
            out = m(node_x, edge_index, edge_attr)
            member_probs.append(torch.sigmoid(out["edge_logits"]))
            member_embs.append(out["edge_embeddings"])

        stacked = torch.stack(member_probs, dim=0)  # (K, E)
        mean_prob = stacked.mean(dim=0)
        epistemic_var = stacked.var(dim=0, unbiased=False)
        p_clip = mean_prob.clamp(1e-6, 1.0 - 1e-6)
        entropy = -(p_clip * torch.log(p_clip) + (1.0 - p_clip) * torch.log(1.0 - p_clip))
        mean_emb = torch.stack(member_embs, dim=0).mean(dim=0)

        return {
            "mean_prob": mean_prob,
            "epistemic_var": epistemic_var,
            "entropy": entropy,
            "edge_embeddings": mean_emb,
        }
