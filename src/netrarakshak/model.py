"""EfficientNet-B0 model builder, imbalance strategies, and loss setup."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import WeightedRandomSampler
from torchvision.models import (
    ConvNeXt_Tiny_Weights,
    EfficientNet_B0_Weights,
    EfficientNet_B2_Weights,
    EfficientNet_B3_Weights,
    convnext_tiny,
    efficientnet_b0,
    efficientnet_b2,
    efficientnet_b3,
)

from src.netrarakshak.config import NUM_CLASSES


def build_efficientnet_b0(
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    dropout: float = 0.2,
) -> nn.Module:
    """Load EfficientNet-B0 (ImageNet weights by default) with a custom head."""
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = efficientnet_b0(weights=weights)

    in_features = int(model.classifier[1].in_features)
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout, inplace=True),
        nn.Linear(in_features, num_classes),
    )
    return model


def build_model_by_name(
    arch: str = "efficientnet_b0",
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    dropout: float = 0.25,
) -> nn.Module:
    """Build supported torchvision vision backbones uniformly (`b0`, `b2`, `b3`, `convnext_tiny`)."""
    key = arch.lower().strip()
    if key in ("efficientnet_b0", "efficientnet-b0"):
        return build_efficientnet_b0(num_classes=num_classes, pretrained=pretrained, dropout=dropout)
    if key in ("efficientnet_b2", "efficientnet-b2"):
        weights = EfficientNet_B2_Weights.IMAGENET1K_V1 if pretrained else None
        model = efficientnet_b2(weights=weights)
        in_features = int(model.classifier[1].in_features)
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout, inplace=True),
            nn.Linear(in_features, num_classes),
        )
        return model
    if key in ("efficientnet_b3", "efficientnet-b3"):
        weights = EfficientNet_B3_Weights.IMAGENET1K_V1 if pretrained else None
        model = efficientnet_b3(weights=weights)
        in_features = int(model.classifier[1].in_features)
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout, inplace=True),
            nn.Linear(in_features, num_classes),
        )
        return model
    if key in ("convnext_tiny", "convnext-tiny"):
        weights = ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        model = convnext_tiny(weights=weights)
        in_features = int(model.classifier[2].in_features)
        model.classifier[2] = nn.Linear(in_features, num_classes)
        return model
    raise ValueError(f"Unsupported architecture: {arch!r}")


def freeze_backbone(model: nn.Module) -> None:
    """Freeze all EfficientNet feature extractor parameters; keep classifier trainable."""
    for param in model.features.parameters():
        param.requires_grad = False
    for param in model.classifier.parameters():
        param.requires_grad = True


def unfreeze_top_backbone_layers(model: nn.Module, num_blocks: int = 2) -> None:
    """Unfreeze the top `num_blocks` stages of `model.features` (or all if num_blocks < 0)."""
    freeze_backbone(model)
    feature_blocks = list(model.features.children())
    if num_blocks == 0:
        return
    blocks_to_unfreeze = feature_blocks if num_blocks < 0 else feature_blocks[-num_blocks:]
    for block in blocks_to_unfreeze:
        for param in block.parameters():
            param.requires_grad = True


def count_trainable_parameters(model: nn.Module) -> tuple[int, int]:
    """Return (trainable_params, total_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


def _normalize_present_weights(raw: np.ndarray, present_mask: np.ndarray) -> torch.Tensor:
    """Normalize weights so the mean across present classes equals 1.0."""
    weights = np.ones_like(raw, dtype=np.float64)
    if present_mask.any():
        mean_present = float(raw[present_mask].mean())
        weights[present_mask] = raw[present_mask] / max(mean_present, 1e-8)
    return torch.tensor(weights, dtype=torch.float32)


def compute_class_weights(
    labels: Iterable[int],
    num_classes: int = NUM_CLASSES,
    power: float = 0.75,
) -> torch.Tensor:
    """Compute smoothed inverse-frequency class weights from training labels only."""
    label_arr = np.asarray(list(labels), dtype=np.int64)
    if label_arr.size == 0:
        return torch.ones(num_classes, dtype=torch.float32)

    counts = np.bincount(label_arr, minlength=num_classes).astype(np.float64)
    present_mask = counts > 0
    raw = np.zeros(num_classes, dtype=np.float64)
    if present_mask.any():
        total = float(counts.sum())
        raw[present_mask] = (total / (num_classes * counts[present_mask])) ** power
    return _normalize_present_weights(raw, present_mask)


def compute_effective_number_weights(
    labels: Iterable[int],
    num_classes: int = NUM_CLASSES,
    beta: float = 0.999,
) -> torch.Tensor:
    """Compute Class-Balanced effective-number weights (Cui et al., CVPR 2019).

    `w_c = (1 - beta) / (1 - beta ** n_c)`, normalized to unit mean over present classes.
    """
    if not 0.0 <= beta < 1.0:
        raise ValueError(f"beta must be in [0, 1), got {beta}")
    label_arr = np.asarray(list(labels), dtype=np.int64)
    if label_arr.size == 0:
        return torch.ones(num_classes, dtype=torch.float32)

    counts = np.bincount(label_arr, minlength=num_classes).astype(np.float64)
    present_mask = counts > 0
    raw = np.zeros(num_classes, dtype=np.float64)
    if present_mask.any():
        effective_num = 1.0 - np.power(beta, counts[present_mask])
        raw[present_mask] = (1.0 - beta) / np.maximum(effective_num, 1e-8)
    return _normalize_present_weights(raw, present_mask)


def build_weighted_sampler(
    labels: Iterable[int],
    num_classes: int = NUM_CLASSES,
    power: float = 0.5,
    seed: int = 42,
) -> WeightedRandomSampler:
    """Create a tempered WeightedRandomSampler from training labels only."""
    label_arr = np.asarray(list(labels), dtype=np.int64)
    if label_arr.size == 0:
        raise ValueError("Cannot build WeightedRandomSampler from empty labels.")

    class_weights = compute_class_weights(label_arr, num_classes=num_classes, power=power)
    sample_weights = class_weights[torch.as_tensor(label_arr, dtype=torch.long)].double()
    generator = torch.Generator()
    generator.manual_seed(seed)
    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(label_arr),
        replacement=True,
        generator=generator,
    )


class FocalLoss(nn.Module):
    """Numerically stable multi-class Focal Loss with optional class alpha & label smoothing."""

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: torch.Tensor | None = None,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.gamma = float(gamma)
        self.label_smoothing = float(label_smoothing)
        if alpha is not None:
            self.register_buffer("alpha", alpha.detach().clone().float())
        else:
            self.alpha = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(
            logits,
            targets,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )
        probs = F.softmax(logits.float(), dim=1)
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1).clamp(min=1e-6, max=1.0)
        focal_weight = (1.0 - pt) ** self.gamma
        loss = focal_weight * ce.float()
        if self.alpha is not None:
            alpha_t = self.alpha.to(logits.device)[targets]
            loss = alpha_t * loss
        return loss.mean()


def build_loss_function(
    class_weights: torch.Tensor | None = None,
    label_smoothing: float = 0.05,
    loss_type: str = "weighted_ce",
    focal_gamma: float = 2.0,
) -> nn.Module:
    """Create classification loss (`ce`, `weighted_ce`, `effective_ce`, or `focal`)."""
    normalized = loss_type.lower().strip()
    if normalized == "ce":
        return nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    if normalized in ("weighted_ce", "effective_ce"):
        return nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
    if normalized == "focal":
        return FocalLoss(
            gamma=focal_gamma,
            alpha=class_weights,
            label_smoothing=label_smoothing,
        )
    raise ValueError(f"Unsupported loss_type: {loss_type!r}")


class BinaryFocalWithLogitsLoss(nn.Module):
    """Numerically stable binary focal loss with optional positive class weighting."""

    def __init__(self, gamma: float = 2.0, pos_weight: float = 1.35) -> None:
        super().__init__()
        self.gamma = float(gamma)
        self.register_buffer("pos_weight", torch.tensor([float(pos_weight)], dtype=torch.float32))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_f = logits.view(-1).float()
        targets_f = targets.view(-1).float()
        bce = F.binary_cross_entropy_with_logits(
            logits_f,
            targets_f,
            reduction="none",
            pos_weight=self.pos_weight.to(logits_f.device),
        )
        p = torch.sigmoid(logits_f)
        pt = targets_f * p + (1.0 - targets_f) * (1.0 - p)
        focal_factor = (1.0 - pt.clamp(min=1e-6, max=1.0 - 1e-6)) ** self.gamma
        return (focal_factor * bce).mean()
