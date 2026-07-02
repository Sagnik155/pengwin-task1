"""Dice loss implementation."""

import torch
import torch.nn as nn


class DiceLoss(nn.Module):
    """Dice loss for segmentation."""

    def __init__(self, smooth: float = 1e-6) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits, dim=1)
        targets_one_hot = torch.nn.functional.one_hot(targets.long(), num_classes=probs.size(1)).permute(0, 4, 1, 2, 3)
        intersection = (probs * targets_one_hot).sum(dim=(2, 3, 4))
        union = probs.sum(dim=(2, 3, 4)) + targets_one_hot.sum(dim=(2, 3, 4))
        return 1 - ((2.0 * intersection + self.smooth) / (union + self.smooth)).mean()
