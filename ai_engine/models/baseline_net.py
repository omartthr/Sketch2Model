"""Unified Multi-Task 2D Floor Plan Recognition Network (Stage 1 Baseline v2).

Architectural choices aligned with Stage 0 decisions & Stage 1 Run 1 diagnostics:
  - Uses a ConvNeXt encoder (`LayerNorm`) and `GroupNorm` decoder blocks instead of
    `BatchNorm` to prevent running-statistics drift during future small-batch
    Continual Learning (Stage 3/4).
  - Includes a lightweight full-resolution (`stride 1` & `stride 2`) GroupNorm detail
    branch fused into the FPN decoder so 3–5 px thin walls, doors, and windows are
    preserved instead of blurred out by ConvNeXt's 4x4 patchify stem.
  - Exposes intermediate FPN features for downstream GNN RoIAlign (Stage 2) and
    supports freezing the backbone while enabling lightweight bottleneck adapters
    for parameter-efficient Continual Learning (Stage 3).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class BottleneckAdapter2d(nn.Module):
    """Zero-initialized residual 1x1 bottleneck adapter for continual style adaptation."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(16, channels // reduction)
        self.down = nn.Conv2d(channels, mid, kernel_size=1, bias=False)
        self.norm = nn.GroupNorm(min(8, mid), mid)
        self.act = nn.GELU()
        self.up = nn.Conv2d(mid, channels, kernel_size=1, bias=True)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.up(self.act(self.norm(self.down(x))))


class GNConvBlock(nn.Module):
    """GroupNorm + GELU 3x3 double convolution block (BatchNorm-free)."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        groups: int = 8,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        g = min(groups, out_ch)
        while out_ch % g != 0 and g > 1:
            g -= 1
        layers: List[nn.Module] = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(g, out_ch),
            nn.GELU(),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout2d(dropout))
        layers.extend(
            [
                nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(g, out_ch),
                nn.GELU(),
            ]
        )
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class FloorPlanMultiTaskNet(nn.Module):
    """Single-backbone ConvNeXt + High-Res Detail Skip + GroupNorm FPN decoder."""

    def __init__(
        self,
        backbone_name: str = "convnext_tiny.fb_in22k_ft_in1k",
        pretrained: bool = True,
        num_classes: int = 5,
        fpn_dim: int = 128,
        use_adapters: bool = False,
        decoder_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        import timm  # Deferred import so local CPU non-torch workflows stay lightweight.

        self.backbone_name = backbone_name
        self.num_classes = num_classes
        self.fpn_dim = fpn_dim

        self.encoder = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(0, 1, 2, 3),
        )
        enc_channels: List[int] = list(self.encoder.feature_info.channels())
        if len(enc_channels) != 4:
            raise ValueError(f"Expected 4 feature stages from {backbone_name}, got {enc_channels}")

        # High-resolution BatchNorm-free detail branch to retain thin walls, doors, and windows
        self.detail_s1 = GNConvBlock(3, 32, groups=8)
        self.detail_s2 = nn.Sequential(
            nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 48),
            nn.GELU(),
            nn.Conv2d(48, 48, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 48),
            nn.GELU(),
        )

        self.laterals = nn.ModuleList(
            [nn.Conv2d(ch, fpn_dim, kernel_size=1, bias=False) for ch in enc_channels]
        )
        self.adapters = nn.ModuleList(
            [BottleneckAdapter2d(fpn_dim) for _ in enc_channels]
        )
        self.use_adapters = use_adapters

        # Stride-4 FPN fusion -> progressive 2x upsampling fused with detail_s2 & detail_s1
        self.smooth_s4 = GNConvBlock(fpn_dim * 4, fpn_dim, dropout=decoder_dropout)
        self.fuse_s2 = GNConvBlock(fpn_dim + 48, 96, dropout=decoder_dropout)
        self.fuse_s1 = GNConvBlock(96 + 32, 64, dropout=decoder_dropout)

        self.seg_head = nn.Conv2d(64, num_classes, kernel_size=1)
        self.junction_head = nn.Conv2d(64, 1, kernel_size=1)

    def freeze_backbone(self) -> None:
        """Freeze encoder weights for Stage 3 parameter-efficient continual learning."""
        for p in self.encoder.parameters():
            p.requires_grad = False

    def unfreeze_backbone(self) -> None:
        for p in self.encoder.parameters():
            p.requires_grad = True

    def parameter_groups(
        self,
        encoder_lr: float = 8e-5,
        decoder_lr: float = 3e-4,
        weight_decay: float = 1e-2,
    ) -> List[Dict[str, object]]:
        """Return differential learning-rate parameter groups (lower LR for pretrained ConvNeXt)."""
        enc_params = [p for p in self.encoder.parameters() if p.requires_grad]
        enc_ids = {id(p) for p in enc_params}
        dec_params = [p for p in self.parameters() if p.requires_grad and id(p) not in enc_ids]
        groups: List[Dict[str, object]] = []
        if enc_params:
            groups.append({"params": enc_params, "lr": encoder_lr, "weight_decay": weight_decay})
        if dec_params:
            groups.append({"params": dec_params, "lr": decoder_lr, "weight_decay": weight_decay})
        return groups

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        h, w = x.shape[-2:]
        d1 = self.detail_s1(x)   # (B, 32, H, W)
        d2 = self.detail_s2(d1)  # (B, 48, H/2, W/2)

        feats = self.encoder(x)  # strides 4, 8, 16, 32
        s4_h, s4_w = feats[0].shape[-2:]
        projected = []
        for idx, (f, lat, adp) in enumerate(zip(feats, self.laterals, self.adapters)):
            p = lat(f)
            if self.use_adapters:
                p = adp(p)
            if idx > 0:
                p = F.interpolate(p, size=(s4_h, s4_w), mode="bilinear", align_corners=False)
            projected.append(p)

        fused_s4 = self.smooth_s4(torch.cat(projected, dim=1))  # (B, fpn_dim, H/4, W/4)
        up_s2 = F.interpolate(fused_s4, size=d2.shape[-2:], mode="bilinear", align_corners=False)
        dec_s2 = self.fuse_s2(torch.cat([up_s2, d2], dim=1))

        up_s1 = F.interpolate(dec_s2, size=(h, w), mode="bilinear", align_corners=False)
        dec_s1 = self.fuse_s1(torch.cat([up_s1, d1], dim=1))

        return {
            "seg_logits": self.seg_head(dec_s1),
            "junction_logits": self.junction_head(dec_s1),
            "fpn_features": fused_s4,
        }


class MultiTaskFloorPlanLoss(nn.Module):
    """Calibrated CE + strong foreground Soft Dice (segmentation) + weighted BCE (junctions)."""

    def __init__(
        self,
        class_weights: Optional[Tuple[float, ...]] = (0.5, 2.0, 3.5, 3.0, 1.0),
        dice_weight: float = 1.5,
        junction_weight: float = 1.0,
        junction_pos_weight: float = 8.0,
    ) -> None:
        super().__init__()
        self.dice_weight = dice_weight
        self.junction_weight = junction_weight
        self.register_buffer(
            "class_weights",
            torch.tensor(class_weights, dtype=torch.float32) if class_weights else None,
        )
        self.register_buffer(
            "junction_pos_weight",
            torch.tensor([junction_pos_weight], dtype=torch.float32),
        )

    @staticmethod
    def _soft_dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        num_classes = logits.shape[1]
        probs = torch.softmax(logits, dim=1)
        one_hot = F.one_hot(targets.clamp(0, num_classes - 1), num_classes=num_classes)
        one_hot = one_hot.permute(0, 3, 1, 2).float()
        # Exclude background (class 0) so thin walls, doors, windows directly optimize F1/IoU
        probs_fg = probs[:, 1:]
        target_fg = one_hot[:, 1:]
        inter = (probs_fg * target_fg).sum(dim=(0, 2, 3))
        denom = probs_fg.sum(dim=(0, 2, 3)) + target_fg.sum(dim=(0, 2, 3))
        dice = (2.0 * inter + eps) / (denom + eps)
        return 1.0 - dice.mean()

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        seg_target: torch.Tensor,
        junction_target: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        seg_logits = outputs["seg_logits"]
        junc_logits = outputs["junction_logits"]

        if valid_mask is not None:
            ce_map = F.cross_entropy(seg_logits, seg_target, weight=self.class_weights, reduction="none")
            denom = valid_mask.float().sum().clamp(min=1.0)
            ce_loss = (ce_map * valid_mask.float()).sum() / denom
            dice_loss = torch.zeros((), device=seg_logits.device)
        else:
            ce_loss = F.cross_entropy(seg_logits, seg_target, weight=self.class_weights)
            dice_loss = self._soft_dice_loss(seg_logits, seg_target)

        if junction_target.ndim == 3:
            junction_target = junction_target.unsqueeze(1)
        junc_loss = F.binary_cross_entropy_with_logits(
            junc_logits,
            junction_target.float(),
            pos_weight=self.junction_pos_weight,
        )

        total = ce_loss + self.dice_weight * dice_loss + self.junction_weight * junc_loss
        return {
            "loss": total,
            "ce_loss": ce_loss.detach(),
            "dice_loss": dice_loss.detach(),
            "junction_loss": junc_loss.detach(),
        }
