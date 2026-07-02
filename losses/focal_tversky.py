"""Focal Tversky loss placeholder."""

import torch
import torch.nn as nn


class FocalTverskyLoss(nn.Module):
    """Placeholder module for focal Tversky loss."""

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return torch.zeros(1, device=logits.device, dtype=logits.dtype)
