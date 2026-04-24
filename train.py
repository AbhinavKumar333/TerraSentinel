"""
Train — Main training entry point
===================================
Usage:
    python train.py --config configs/default.yaml --model unet
    python train.py --config configs/default.yaml --model bit
"""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import yaml

from src.dataset import make_dataloaders
from src.models  import build_model
from src.trainer import Trainer


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(cfg_device: str) -> torch.device:
    if cfg_device == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if cfg_device == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    print(f"  [WARN] '{cfg_device}' not available — falling back to CPU")
    return torch.device("cpu")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml",
                        help="Path to YAML config file")
    parser.add_argument("--model",  default="unet", choices=["unet", "bit"],
                        help="Model architecture")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Override epochs from config")
    parser.add_argument("--lr",     type=float, default=None,
                        help="Override learning rate from config")
    args = parser.parse_args()

    # Load config
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    # CLI overrides
    cfg["model"]["name"] = args.model
    if args.epochs: cfg["training"]["epochs"] = args.epochs
    if args.lr:     cfg["training"]["lr"]     = args.lr

    set_seed(cfg["training"]["seed"])
    device = get_device(cfg.get("device", "cpu"))

    print(f"\n{'='*60}")
    print(f"  TerraSentinel — Change Detection Training")
    print(f"  Model  : {args.model.upper()}")
    print(f"  Config : {args.config}")
    print(f"{'='*60}\n")

    # Data
    print("Building dataloaders...")
    train_loader, test_loaders = make_dataloaders(cfg, device)
    print(f"  Train batches : {len(train_loader)}")
    for k, v in test_loaders.items():
        print(f"  Test {k} batches: {len(v)}")

    if len(train_loader) == 0:
        print("\n[ERROR] No training patches found. Check that annual merged TIFs exist.")
        print(f"  Expected: {cfg['data']['root_dir']}/2011_annual_merged.tif")
        return

    # Model
    model = build_model(cfg)
    print(f"\nModel: {args.model.upper()}  ({model.n_params:,} trainable params)")

    # Trainer — use first test pair as validation during training
    ckpt_dir = str(Path(cfg["paths"]["checkpoint_dir"]) / args.model)
    log_dir  = str(Path(cfg["paths"]["log_dir"])        / args.model)

    trainer = Trainer(
        model=model, cfg=cfg, device=device,
        checkpoint_dir=ckpt_dir,
        log_dir=log_dir,
    )

    # Grab a val loader (first test pair) for in-training monitoring
    first_test_key = list(test_loaders.keys())[0] if test_loaders else None
    val_loader = test_loaders.get(first_test_key) if first_test_key else None
    if val_loader:
        print(f"  Using {first_test_key} as validation set during training")

    # Train
    trainer.fit(train_loader, val_loader=val_loader)

    print("\nTraining complete. Run evaluation:")
    print(f"  python evaluate.py --config {args.config} --model {args.model}")


if __name__ == "__main__":
    main()
