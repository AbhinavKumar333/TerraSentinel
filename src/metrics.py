"""
Change Detection Metrics
========================
All metrics operate on binary predictions (0/1) and binary labels (0/1).
Supports both torch.Tensor and numpy.ndarray inputs.
"""

import numpy as np
import torch


def _to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


class ChangeDetectionMetrics:
    """
    Accumulates predictions across batches, computes final metrics at epoch end.

    Usage:
        metrics = ChangeDetectionMetrics(threshold=0.5)
        for batch in dataloader:
            logits, labels = model(batch), batch['label']
            metrics.update(logits, labels)
        results = metrics.compute()
        metrics.reset()
    """

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self.reset()

    def reset(self):
        self.tp = 0
        self.fp = 0
        self.fn = 0
        self.tn = 0

    def update(self, logits: torch.Tensor, labels: torch.Tensor):
        """
        Args:
            logits: raw model output (B, 1, H, W) or (B, H, W) — sigmoid NOT applied yet
            labels: binary ground truth (B, 1, H, W) or (B, H, W)
        """
        with torch.no_grad():
            preds = (torch.sigmoid(logits) > self.threshold).long()
            labels = labels.long()

            preds = preds.view(-1)
            labels = labels.view(-1)

            self.tp += ((preds == 1) & (labels == 1)).sum().item()
            self.fp += ((preds == 1) & (labels == 0)).sum().item()
            self.fn += ((preds == 0) & (labels == 1)).sum().item()
            self.tn += ((preds == 0) & (labels == 0)).sum().item()

    def compute(self) -> dict:
        """Returns a dict with all metrics."""
        tp, fp, fn, tn = self.tp, self.fp, self.fn, self.tn
        total = tp + fp + fn + tn

        precision = tp / (tp + fp + 1e-8)
        recall    = tp / (tp + fn + 1e-8)
        f1        = 2 * precision * recall / (precision + recall + 1e-8)
        iou       = tp / (tp + fp + fn + 1e-8)
        oa        = (tp + tn) / (total + 1e-8)

        # Cohen's Kappa
        p_obs  = oa
        p_e    = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / (total ** 2 + 1e-8)
        kappa  = (p_obs - p_e) / (1 - p_e + 1e-8)

        return {
            "precision": round(precision, 4),
            "recall":    round(recall,    4),
            "f1":        round(f1,        4),
            "iou":       round(iou,       4),
            "oa":        round(oa,        4),
            "kappa":     round(kappa,     4),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        }

    def __repr__(self):
        m = self.compute()
        return (f"Metrics(F1={m['f1']:.4f}, IoU={m['iou']:.4f}, "
                f"Prec={m['precision']:.4f}, Rec={m['recall']:.4f}, "
                f"OA={m['oa']:.4f}, Kappa={m['kappa']:.4f})")


def compute_metrics_from_arrays(preds: np.ndarray, labels: np.ndarray,
                                 threshold: float = 0.5) -> dict:
    """
    One-shot metric computation from numpy arrays (for eval scripts).
    preds: float array of probabilities or raw logits
    labels: binary integer array
    """
    m = ChangeDetectionMetrics(threshold=threshold)
    m.update(torch.from_numpy(preds.astype(np.float32)),
             torch.from_numpy(labels.astype(np.float32)))
    return m.compute()
