"""
Trainer
=========
Handles the full train/eval loop, checkpointing, and logging.
Keeps train.py clean — just call trainer.fit().
"""

import os
import json
import time
from pathlib import Path

import torch
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

from .metrics import ChangeDetectionMetrics
from .losses  import BCEDiceLoss


class Trainer:
    """
    Args:
        model        : nn.Module (UNet or BIT)
        cfg          : full config dict
        device       : torch.device
        checkpoint_dir: where to save best.pth and last.pth
        log_dir      : where to write metrics JSON log
    """

    def __init__(self, model, cfg: dict, device: torch.device,
                 checkpoint_dir: str = "checkpoints",
                 log_dir: str = "logs"):
        self.model  = model.to(device)
        self.cfg    = cfg
        self.device = device

        self.ckpt_dir = Path(checkpoint_dir)
        self.log_dir  = Path(log_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        tc = cfg["training"]
        self.epochs   = tc["epochs"]
        self.patience = tc["early_stop_patience"]

        # Loss
        self.criterion = BCEDiceLoss(
            bce_weight=tc["bce_weight"],
            pos_weight=tc["pos_weight"],
        ).to(device)

        # Optimizer
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=tc["lr"],
            weight_decay=tc["weight_decay"],
        )

        # Scheduler
        sched = tc.get("scheduler", "cosine")
        if sched == "cosine":
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=self.epochs, eta_min=1e-6
            )
        elif sched == "step":
            self.scheduler = optim.lr_scheduler.StepLR(
                self.optimizer, step_size=20, gamma=0.5
            )
        else:
            self.scheduler = None

        # Mixed precision (skip on MPS — not fully supported)
        self.use_amp = (device.type == "cuda")
        self.scaler  = GradScaler() if self.use_amp else None

        self.metrics = ChangeDetectionMetrics(threshold=0.5)
        self.history = []
        self.best_f1 = 0.0
        self.no_improve = 0

    # ------------------------------------------------------------------
    def _forward(self, batch):
        images = batch["image"].to(self.device)
        labels = batch["label"].to(self.device)
        if self.use_amp:
            with autocast():
                logits = self.model(images)
                loss   = self.criterion(logits, labels)
        else:
            logits = self.model(images)
            loss   = self.criterion(logits, labels)
        return logits, labels, loss

    # ------------------------------------------------------------------
    def train_epoch(self, loader) -> dict:
        self.model.train()
        self.metrics.reset()
        total_loss = 0.0
        t0 = time.time()

        for batch in tqdm(loader, desc="  train", leave=False, ncols=80):
            self.optimizer.zero_grad()
            logits, labels, loss = self._forward(batch)

            if self.use_amp:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()

            total_loss += loss.item()
            self.metrics.update(logits.detach(), labels.detach())

        m = self.metrics.compute()
        m["loss"] = round(total_loss / len(loader), 5)
        m["time_s"] = round(time.time() - t0, 1)
        return m

    # ------------------------------------------------------------------
    @torch.no_grad()
    def eval_epoch(self, loader, desc: str = "val") -> dict:
        self.model.eval()
        self.metrics.reset()
        total_loss = 0.0

        for batch in tqdm(loader, desc=f"  {desc}", leave=False, ncols=80):
            logits, labels, loss = self._forward(batch)
            total_loss += loss.item()
            self.metrics.update(logits, labels)

        m = self.metrics.compute()
        m["loss"] = round(total_loss / len(loader), 5)
        return m

    # ------------------------------------------------------------------
    def fit(self, train_loader, val_loader=None):
        """
        Full training loop.
        val_loader: optional — used for early stopping and best-model tracking.
                    If None, uses train metrics for tracking.
        """
        print(f"\n{'='*60}")
        print(f"  Model      : {self.cfg['model']['name'].upper()}  "
              f"({self.model.n_params:,} params)")
        print(f"  Device     : {self.device}")
        print(f"  Epochs     : {self.epochs}  |  Patience: {self.patience}")
        print(f"{'='*60}\n")

        for epoch in range(1, self.epochs + 1):
            print(f"Epoch [{epoch:3d}/{self.epochs}]")
            train_m = self.train_epoch(train_loader)
            print(f"  Train — Loss:{train_m['loss']:.4f}  F1:{train_m['f1']:.4f}  "
                  f"IoU:{train_m['iou']:.4f}  ({train_m['time_s']}s)")

            val_m = {}
            if val_loader is not None:
                val_m = self.eval_epoch(val_loader, desc="val ")
                print(f"  Val   — Loss:{val_m['loss']:.4f}  F1:{val_m['f1']:.4f}  "
                      f"IoU:{val_m['iou']:.4f}")
                track_f1 = val_m["f1"]
            else:
                track_f1 = train_m["f1"]

            if self.scheduler is not None:
                self.scheduler.step()

            # Logging
            row = {"epoch": epoch, "train": train_m, "val": val_m,
                   "lr": self.optimizer.param_groups[0]["lr"]}
            self.history.append(row)
            self._save_log()

            # Checkpointing
            self._save_checkpoint("last.pth")
            if track_f1 > self.best_f1:
                self.best_f1 = track_f1
                self._save_checkpoint("best.pth")
                print(f"  ✓ New best F1: {self.best_f1:.4f}")
                self.no_improve = 0
            else:
                self.no_improve += 1

            # Early stopping
            if self.no_improve >= self.patience:
                print(f"\n  Early stopping after {self.patience} epochs without improvement.")
                break

        print(f"\n  Training complete. Best F1: {self.best_f1:.4f}")
        print(f"  Checkpoints: {self.ckpt_dir}")

    # ------------------------------------------------------------------
    def _save_checkpoint(self, filename: str):
        path = self.ckpt_dir / filename
        torch.save({
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "best_f1": self.best_f1,
            "history": self.history,
            "cfg": self.cfg,
        }, path)

    def load_best(self):
        path = self.ckpt_dir / "best.pth"
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state"])
        print(f"  Loaded best checkpoint (F1={ckpt['best_f1']:.4f})")

    def _save_log(self):
        path = self.log_dir / "training_log.json"
        with open(path, "w") as f:
            json.dump(self.history, f, indent=2)
