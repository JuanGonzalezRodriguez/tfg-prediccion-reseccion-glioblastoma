"""Funciones de pérdida y su construcción a partir de config."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BCEWithLabelSmoothing(nn.Module):
    """BCE con logits + label smoothing y pos_weight opcional."""

    def __init__(self, smoothing: float = 0.1, pos_weight=None, reduction: str = "mean"):
        super().__init__()
        self.smoothing = smoothing
        self.pos_weight = pos_weight
        self.reduction = reduction

    def forward(self, input, target):
        target = target.float()
        smoothed_target = target * (1.0 - self.smoothing) + 0.5 * self.smoothing
        return F.binary_cross_entropy_with_logits(
            input, smoothed_target,
            pos_weight=self.pos_weight,
            reduction=self.reduction,
        )


def build_criterion(
    name: str = "bce",
    pos_weight: float | None = None,
    smoothing: float = 0.1,
    device=None,
) -> nn.Module:
    """Crea el criterio de pérdida."""
    pw = None
    if pos_weight is not None:
        pw = torch.tensor([pos_weight], dtype=torch.float32)
        if device is not None:
            pw = pw.to(device)

    name = name.lower().strip()
    if name == "bce":
        return nn.BCEWithLogitsLoss(pos_weight=pw)
    if name == "bce_smooth":
        return BCEWithLabelSmoothing(smoothing=smoothing, pos_weight=pw)
    raise ValueError(f"Criterio '{name}' no reconocido. Usa 'bce' o 'bce_smooth'.")