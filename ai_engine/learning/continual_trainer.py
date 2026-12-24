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


def _memory_to_tensors(
    mem: ReplayGraphMemory,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.from_numpy(mem.node_features).to(device),
        torch.from_numpy(mem.edge_index).to(device),
        torch.from_numpy(mem.edge_features).to(device),
        torch.from_numpy(mem.edge_labels).to(device),
        torch.from_numpy(mem.label_mask).to(device),
        torch.from_numpy(mem.stored_logits).to(device),
        torch.from_numpy(mem.is_bridge).to(device),
    )


def adapt_gnn_ensemble_continual(
    ensemble: TopoGNNEnsemble,
    new_memories: Sequence[ReplayGraphMemory],
    replay_buffer: ExperienceReplayBuffer,
    config: Optional[ContinualConfig] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, float]:
    """Adapt every member of `TopoGNNEnsemble` using partial corrections + optional DER++ replay.

    After updating weights, newly verified memories are inserted/merged into `replay_buffer`.
    """
    cfg = config or ContinualConfig()
    dev = device or next(ensemble.parameters()).device
    valid_new = [m for m in new_memories if bool(np.any(m.label_mask))]

    if not valid_new:
        return {"new_loss": 0.0, "replay_loss": 0.0, "der_loss": 0.0, "num_verified_edges": 0.0}

    total_new_loss = 0.0
    total_rep_loss = 0.0
    total_der_loss = 0.0
    steps_run = 0

    for member in ensemble.members:
        member.train()
        opt = torch.optim.AdamW(member.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

        for _ in range(cfg.num_steps):
            opt.zero_grad(set_to_none=True)

            # 1. Supervised masked loss strictly on newly corrected/verified edges
            loss_new_acc = torch.zeros((), device=dev)
            for mem in valid_new:
                nx, ei, ea, yt, vm, _, br = _memory_to_tensors(mem, dev)
                out = member(nx, ei, ea)
                loss_new_acc = loss_new_acc + masked_edge_bce_loss(
                    out["edge_logits"], yt, vm, is_bridge=br, bridge_weight=cfg.bridge_weight
                )
            loss_new = loss_new_acc / float(len(valid_new))

            # 2. Style-balanced Experience Replay + DER++ logit distillation
            loss_rep = torch.zeros((), device=dev)
            loss_der = torch.zeros((), device=dev)
            if cfg.use_replay and len(replay_buffer) > 0:
                rep_batch = replay_buffer.sample(cfg.replay_batch_size)
                if rep_batch:
                    rep_sup_acc = torch.zeros((), device=dev)
                    rep_der_acc = torch.zeros((), device=dev)
                    for rmem in rep_batch:
                        nx, ei, ea, yt, vm, z_old, br = _memory_to_tensors(rmem, dev)
                        out_r = member(nx, ei, ea)
                        logits_r = out_r["edge_logits"]
                        rep_sup_acc = rep_sup_acc + masked_edge_bce_loss(
                            logits_r, yt, vm, is_bridge=br, bridge_weight=cfg.bridge_weight
                        )
                        if logits_r.numel() > 0 and z_old.shape == logits_r.shape:
                            rep_der_acc = rep_der_acc + F.mse_loss(logits_r, z_old)
                    loss_rep = rep_sup_acc / float(len(rep_batch))
                    loss_der = rep_der_acc / float(len(rep_batch))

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
