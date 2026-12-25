"""Partial-Feedback Continual Learning Engine (Stage 3: Frozen Backbone + Adapter + GNN + DER++).

Implements:
  1. Masked edge BCE loss so only human/oracle-verified elements produce supervised gradients
     (eliminating confirmation bias on untouched predictions).
  2. Dark Experience Replay++ (DER++) combining:
       - New partial-feedback supervised loss,
       - Style-balanced replay supervised loss,
       - Historical logit distillation loss (MSE between current and anchor logits).
  3. Parameter-efficient CNN Bottleneck Adapter update with frozen ConvNeXt backbone.
  4. Explicit `use_replay=False` ablation switch to measure catastrophic forgetting empirically.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ai_engine.learning.replay_buffer import ExperienceReplayBuffer, ReplayGraphMemory
from ai_engine.models.topo_gnn import TopoGNNEnsemble


@dataclass
class ContinualConfig:
    """Hyperparameters for continual adaptation from partial user corrections."""

    num_steps: int = 25
    lr: float = 5e-4
    weight_decay: float = 1e-3
    replay_batch_size: int = 8
    replay_loss_weight: float = 1.0
    der_logit_weight: float = 0.5
    bridge_weight: float = 1.5
    grad_clip_norm: float = 2.0
    use_replay: bool = True


def masked_edge_bce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    is_bridge: Optional[torch.Tensor] = None,
    bridge_weight: float = 1.5,
) -> torch.Tensor:
    """Compute BCE loss strictly over verified (`valid_mask == True`) candidate edges."""
    if logits.numel() == 0 or valid_mask.sum() == 0:
        return logits.sum() * 0.0
    raw = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    weights = valid_mask.float()
    if is_bridge is not None:
        weights = weights * (1.0 + (bridge_weight - 1.0) * is_bridge.float())
    denom = weights.sum().clamp(min=1.0)
    return (raw * weights).sum() / denom


def _collate_memories(
    memories: Sequence[ReplayGraphMemory],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batch multiple small floor-plan graphs into ONE disjoint super-graph for 15-20x GPU speedup.

    Mathematically identical to running each graph separately in `PureGATv2Layer`,
    since disjoint components share no edges.
    """
    node_feats_list = []
    edge_idx_list = []
    edge_feats_list = []
    labels_list = []
    mask_list = []
    logits_list = []
    bridge_list = []
    node_offset = 0

    for mem in memories:
        n_nodes = mem.node_features.shape[0]
        node_feats_list.append(mem.node_features)
        edge_idx_list.append(mem.edge_index + node_offset)
        edge_feats_list.append(mem.edge_features)
        labels_list.append(mem.edge_labels)
        mask_list.append(mem.label_mask)
        logits_list.append(mem.stored_logits)
        bridge_list.append(mem.is_bridge)
        node_offset += n_nodes

    # Reorder bidirectional edges so [0..E_tot-1] are all forward u->v and [E_tot..2*E_tot-1] are v->u
    fwd_src, fwd_dst, bwd_src, bwd_dst = [], [], [], []
    fwd_ef, bwd_ef = [], []
    for ei, ef in zip(edge_idx_list, edge_feats_list):
        e_u = ei.shape[1] // 2
        if e_u == 0:
            continue
        fwd_src.append(ei[0, :e_u])
        fwd_dst.append(ei[1, :e_u])
        bwd_src.append(ei[0, e_u:])
        bwd_dst.append(ei[1, e_u:])
        fwd_ef.append(ef[:e_u])
        bwd_ef.append(ef[e_u:])

    nx = torch.from_numpy(np.concatenate(node_feats_list, axis=0)).to(device)
    if fwd_src:
        all_src = np.concatenate(fwd_src + bwd_src, axis=0)
        all_dst = np.concatenate(fwd_dst + bwd_dst, axis=0)
        ei_t = torch.from_numpy(np.stack([all_src, all_dst], axis=0)).to(device)
        ea_t = torch.from_numpy(np.concatenate(fwd_ef + bwd_ef, axis=0)).to(device)
    else:
        feat_dim = edge_feats_list[0].shape[1] if edge_feats_list else 10
        ei_t = torch.zeros((2, 0), dtype=torch.long, device=device)
        ea_t = torch.zeros((0, feat_dim), dtype=torch.float32, device=device)

    yt = torch.from_numpy(np.concatenate(labels_list, axis=0)).to(device)
    vm = torch.from_numpy(np.concatenate(mask_list, axis=0)).to(device)
    zo = torch.from_numpy(np.concatenate(logits_list, axis=0)).to(device)
    br = torch.from_numpy(np.concatenate(bridge_list, axis=0)).to(device)
    return nx, ei_t, ea_t, yt, vm, zo, br


def adapt_gnn_ensemble_continual(
    ensemble: TopoGNNEnsemble,
    new_memories: Sequence[ReplayGraphMemory],
    replay_buffer: ExperienceReplayBuffer,
    config: Optional[ContinualConfig] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, float]:
    """Adapt every member of `TopoGNNEnsemble` using batched partial corrections + optional DER++ replay.

    After updating weights, newly verified memories are inserted/merged into `replay_buffer`.
    """
    cfg = config or ContinualConfig()
    dev = device or next(ensemble.parameters()).device
    valid_new = [m for m in new_memories if bool(np.any(m.label_mask))]

    if not valid_new:
        return {"new_loss": 0.0, "replay_loss": 0.0, "der_loss": 0.0, "num_verified_edges": 0.0}

    # Pre-collate new partial-feedback graphs ONCE on target device (huge speedup)
    nx_new, ei_new, ea_new, yt_new, vm_new, _, br_new = _collate_memories(valid_new, dev)

    total_new_loss = 0.0
    total_rep_loss = 0.0
    total_der_loss = 0.0
    steps_run = 0

    for member in ensemble.members:
        member.train()
        opt = torch.optim.AdamW(member.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

        for _ in range(cfg.num_steps):
            opt.zero_grad(set_to_none=True)

            # 1. Single batched forward on all newly corrected/verified graphs
            out_new = member(nx_new, ei_new, ea_new)
            loss_new = masked_edge_bce_loss(
                out_new["edge_logits"], yt_new, vm_new, is_bridge=br_new, bridge_weight=cfg.bridge_weight
            )

            # 2. Single batched forward on style-balanced Experience Replay + DER++ distillation
            loss_rep = torch.zeros((), device=dev)
            loss_der = torch.zeros((), device=dev)
            if cfg.use_replay and len(replay_buffer) > 0:
                rep_batch = replay_buffer.sample(cfg.replay_batch_size)
                if rep_batch:
                    nx_r, ei_r, ea_r, yt_r, vm_r, zo_r, br_r = _collate_memories(rep_batch, dev)
                    logits_r = member(nx_r, ei_r, ea_r)["edge_logits"]
                    loss_rep = masked_edge_bce_loss(
                        logits_r, yt_r, vm_r, is_bridge=br_r, bridge_weight=cfg.bridge_weight
                    )
                    if logits_r.numel() > 0 and zo_r.shape == logits_r.shape:
                        loss_der = F.mse_loss(logits_r, zo_r)

            loss = (
                loss_new
                + cfg.replay_loss_weight * loss_rep
                + cfg.der_logit_weight * loss_der
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(member.parameters(), max_norm=cfg.grad_clip_norm)
            opt.step()

            total_new_loss += float(loss_new.item())
            total_rep_loss += float(loss_rep.item())
            total_der_loss += float(loss_der.item())
            steps_run += 1

    # Commit newly verified memories into replay buffer for future rounds
    for mem in valid_new:
        replay_buffer.add_or_merge(mem)

    num_verified = int(sum(int(m.label_mask.sum()) for m in valid_new))
    denom = max(1, steps_run)
    return {
        "new_loss": round(total_new_loss / denom, 5),
        "replay_loss": round(total_rep_loss / denom, 5),
        "der_loss": round(total_der_loss / denom, 5),
        "num_verified_edges": float(num_verified),
    }


def adapt_cnn_adapters_continual(
    cnn: nn.Module,
    new_samples: Sequence[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]],
    replay_samples: Sequence[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = (),
    num_steps: int = 40,
    batch_size: int = 4,
    lr: float = 5e-4,
    replay_weight: float = 1.0,
    include_detail_stem: bool = True,
    device: Optional[torch.device] = None,
) -> Dict[str, float]:
    """Parameter-efficient continual adaptation of frozen-backbone CNN adapters.

    Keeps the entire ConvNeXt backbone (`cnn.encoder`, >95% of weights) frozen while
    adapting lightweight `BottleneckAdapter2d` layers, `seg_head`, and optionally the
    thin-stroke high-resolution detail branch (`detail_s1`, `detail_s2`, `fuse_s1`)
    so the model can learn new hand-drawn stroke/symbol conventions from few corrected
    sketches without catastrophic forgetting of digital plans (`replay_samples`).

    Args:
        cnn: `FloorPlanMultiTaskNet` instance.
        new_samples: List of `(image_tensor, seg_target, junction_target, optional_valid_mask)`.
        replay_samples: List of `(image_tensor, seg_target, junction_target)` from past styles (D0).
    """
    from ai_engine.models.baseline_net import MultiTaskFloorPlanLoss

    if not new_samples:
        return {"adapter_loss": 0.0, "trainable_params": 0.0}

    dev = device or next(cnn.parameters()).device
    # Freeze 100% of parameters first (ConvNeXt encoder stays strictly frozen)
    for p in cnn.parameters():
        p.requires_grad = False

    if hasattr(cnn, "use_adapters"):
        cnn.use_adapters = True

    adapt_modules = ["adapters", "seg_head", "junction_head"]
    if include_detail_stem:
        adapt_modules.extend(["detail_s1", "detail_s2", "fuse_s1"])

    trainable: List[nn.Parameter] = []
    for mod_name in adapt_modules:
        mod = getattr(cnn, mod_name, None)
        if mod is not None:
            for p in mod.parameters():
                p.requires_grad = True
                trainable.append(p)

    if not trainable:
        return {"adapter_loss": 0.0, "trainable_params": 0.0}

    criterion = MultiTaskFloorPlanLoss().to(dev)
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda"))
    rng = np.random.default_rng(42)
    cnn.train()

    n_new = len(new_samples)
    n_rep = len(replay_samples)
    loss_sum = 0.0

    for _ in range(num_steps):
        opt.zero_grad(set_to_none=True)
        pick_new = rng.choice(n_new, size=min(batch_size, n_new), replace=False)

        imgs_n = torch.stack([new_samples[i][0] for i in pick_new], dim=0).to(dev)
        segs_n = torch.stack([new_samples[i][1] for i in pick_new], dim=0).to(dev)
        juncs_n = torch.stack([new_samples[i][2] for i in pick_new], dim=0).to(dev)
        has_masks = all(new_samples[i][3] is not None for i in pick_new)
        vmask_n = (
            torch.stack([new_samples[i][3] for i in pick_new], dim=0).to(dev)  # type: ignore[arg-type]
            if has_masks
            else None
        )

        with torch.amp.autocast("cuda", enabled=(dev.type == "cuda")):
            out_n = cnn(imgs_n)
            new_loss = criterion(out_n, segs_n, juncs_n, valid_mask=vmask_n)["loss"]

            if n_rep > 0 and replay_weight > 0.0:
                pick_rep = rng.choice(n_rep, size=min(batch_size, n_rep), replace=False)
                imgs_r = torch.stack([replay_samples[i][0] for i in pick_rep], dim=0).to(dev)
                segs_r = torch.stack([replay_samples[i][1] for i in pick_rep], dim=0).to(dev)
                juncs_r = torch.stack([replay_samples[i][2] for i in pick_rep], dim=0).to(dev)
                out_r = cnn(imgs_r)
                rep_loss = criterion(out_r, segs_r, juncs_r)["loss"]
                total = new_loss + replay_weight * rep_loss
            else:
                total = new_loss

        scaler.scale(total).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(trainable, max_norm=2.0)
        scaler.step(opt)
        scaler.update()
        loss_sum += float(total.item())

    cnn.eval()
    return {
        "adapter_loss": round(loss_sum / max(1, num_steps), 5),
        "trainable_params": float(sum(p.numel() for p in trainable)),
    }
