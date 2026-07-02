"""Composite loss utilities."""

import torch
import torch.nn as nn


class TotalLoss(nn.Module):
    """Simple combined loss wrapper."""

    def __init__(self, losses: list[nn.Module] | None = None) -> None:
        super().__init__()
        self.losses = losses or []

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        total = torch.zeros(1, device=logits.device, dtype=logits.dtype)
        for loss in self.losses:
            total = total + loss(logits, targets)
        return total
