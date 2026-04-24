"""
Losses for Change Detection
============================
Combined BCE + Dice loss — standard for imbalanced binary segmentation.
Change pixels (foreground) are rare, so pure BCE tends to predict all-zeros.
Dice loss directly optimizes F1/IoU and handles class imbalance well.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        probs  = torch.sigmoid(logits).view(-1)
        labels = labels.float().view(-1)
        intersection = (probs * labels).sum()
        dice = (2.0 * intersection + self.smooth) / (probs.sum() + labels.sum() + self.smooth)
        return 1.0 - dice


class BCEDiceLoss(nn.Module):
    """
    Combined BCE + Dice loss.
    Args:
        bce_weight: weight for BCE term (1 - bce_weight for Dice)
        pos_weight: upweights positive (change) class in BCE
    """
    def __init__(self, bce_weight: float = 0.5, pos_weight: float = 3.0):
        super().__init__()
        self.bce_weight  = bce_weight
        self.dice_weight = 1.0 - bce_weight
        self.dice = DiceLoss()
        pw = torch.tensor([pos_weight])
        self.register_buffer("pos_weight", pw)

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        labels = labels.float()
        bce  = F.binary_cross_entropy_with_logits(logits, labels,
                                                   pos_weight=self.pos_weight.to(logits.device))
        dice = self.dice(logits, labels)
        return self.bce_weight * bce + self.dice_weight * dice
