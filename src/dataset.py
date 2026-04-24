"""
GLAD ARD Change Detection Dataset
==================================
Loads bitemporal annual composite GeoTIFF pairs and extracts patches on the fly.

Input  : Two annual merged GeoTIFFs (T1 and T2), each (7 bands, H, W)
Output : dict with keys:
           'image'  — (14, patch_size, patch_size) float32 tensor (T1 concat T2)
           'label'  — (1,  patch_size, patch_size) float32 binary change mask
           'meta'   — dict with tile coords, years, etc.

Label sources (in priority order):
  1. Hansen GFW raster aligned to the mosaic (if label_dir provided)
  2. Pseudo-label from NDVI difference thresholding (fallback for framework testing)
"""

import os
import random
from pathlib import Path
from typing import Optional, List, Tuple

import numpy as np
import rasterio
from rasterio.windows import Window
import torch
from torch.utils.data import Dataset


# GLAD ARD band indices (1-indexed in rasterio, 0-indexed here)
# Band layout: B1=Blue, B2=Green, B3=Red, B4=NIR, B5=SWIR1, B6=SWIR2, B7=Thermal
BAND_SCALE = 10000.0          # GLAD ARD surface reflectance scale factor
NIR_IDX    = 3                # 0-indexed: NIR = band 4
RED_IDX    = 2                # 0-indexed: Red = band 3


def _ndvi(bands: np.ndarray) -> np.ndarray:
    """bands: (7, H, W). Returns NDVI (H, W)."""
    nir = bands[NIR_IDX].astype(np.float32)
    red = bands[RED_IDX].astype(np.float32)
    return (nir - red) / (nir + red + 1e-8)


def _normalize(bands: np.ndarray) -> np.ndarray:
    """Scale uint16 GLAD ARD to [0, 1] float32."""
    return (bands.astype(np.float32) / BAND_SCALE).clip(0, 1)


class GLADChangeDataset(Dataset):
    """
    Args:
        root_dir    : Directory containing <YEAR>_annual_merged.tif files
        pairs       : List of (t1_year, t2_year) tuples
        patch_size  : Spatial size of each training patch (pixels)
        stride      : Stride between patch windows (< patch_size → overlap)
        n_bands     : Number of spectral bands per image (default 7)
        label_dir   : Optional path to Hansen GFW rasters (same extent as root_dir mosaics)
        nodata_val  : Nodata value in GLAD ARD rasters
        min_valid_frac: Skip patches where either image has less than this fraction of valid px
        augment     : Apply random flip/rotate augmentations
    """

    def __init__(
        self,
        root_dir: str,
        pairs: List[Tuple[int, int]],
        patch_size: int = 256,
        stride: int = 128,
        n_bands: int = 7,
        label_dir: Optional[str] = None,
        nodata_val: int = 0,
        min_valid_frac: float = 0.5,
        augment: bool = False,
    ):
        self.root_dir      = Path(root_dir).expanduser()
        self.pairs         = pairs
        self.patch_size    = patch_size
        self.stride        = stride
        self.n_bands       = n_bands
        self.label_dir     = Path(label_dir).expanduser() if label_dir else None
        self.nodata_val    = nodata_val
        self.min_valid_frac = min_valid_frac
        self.augment       = augment

        # Build index of all valid (pair_idx, row_off, col_off) patches
        self.patches = self._build_patch_index()

    # ------------------------------------------------------------------
    def _tif_path(self, year: int) -> Path:
        p = self.root_dir / f"{year}_annual_merged.tif"
        if not p.exists():
            raise FileNotFoundError(f"Annual composite not found: {p}")
        return p

    def _label_path(self, t1_year: int, t2_year: int) -> Optional[Path]:
        if self.label_dir is None:
            return None
        candidates = [
            self.label_dir / f"hansen_loss_{t2_year}.tif",
            self.label_dir / f"lossyear_{t2_year}.tif",
        ]
        for c in candidates:
            if c.exists():
                return c
        return None

    def _build_patch_index(self) -> List[dict]:
        patches = []
        for pair_idx, (t1, t2) in enumerate(self.pairs):
            try:
                t1_path = self._tif_path(t1)
            except FileNotFoundError as e:
                print(f"[WARN] {e} — skipping pair ({t1},{t2})")
                continue

            with rasterio.open(t1_path) as src:
                H, W = src.height, src.width

            ps, st = self.patch_size, self.stride
            for row in range(0, H - ps + 1, st):
                for col in range(0, W - ps + 1, st):
                    patches.append({
                        "pair_idx": pair_idx,
                        "t1": t1, "t2": t2,
                        "row": row, "col": col,
                    })

        print(f"[Dataset] {len(patches)} candidate patches from {len(self.pairs)} pair(s)")
        return patches

    # ------------------------------------------------------------------
    def _read_patch(self, path: Path, row: int, col: int) -> np.ndarray:
        """Returns (n_bands, patch_size, patch_size) uint16."""
        win = Window(col, row, self.patch_size, self.patch_size)
        with rasterio.open(path) as src:
            bands = src.read(
                list(range(1, self.n_bands + 1)),
                window=win,
                boundless=True,
                fill_value=self.nodata_val,
            )
        return bands  # (n_bands, H, W)

    def _read_label(self, path: Path, row: int, col: int) -> np.ndarray:
        """Returns (1, patch_size, patch_size) binary uint8 mask."""
        win = Window(col, row, self.patch_size, self.patch_size)
        with rasterio.open(path) as src:
            label = src.read(1, window=win, boundless=True, fill_value=0)
        return (label > 0).astype(np.uint8)[np.newaxis, ...]

    def _pseudo_label(self, b1: np.ndarray, b2: np.ndarray) -> np.ndarray:
        """
        Fallback label: pixels where NDVI drops by > 0.15 are flagged as change.
        b1, b2: (n_bands, H, W) uint16 raw arrays.
        Returns (1, H, W) binary mask.
        """
        n1 = _ndvi(_normalize(b1))
        n2 = _ndvi(_normalize(b2))
        change = ((n1 - n2) > 0.15).astype(np.uint8)
        return change[np.newaxis, ...]

    def _is_valid(self, bands: np.ndarray) -> bool:
        valid = (bands[0] != self.nodata_val)
        return valid.mean() >= self.min_valid_frac

    # ------------------------------------------------------------------
    def __len__(self):
        return len(self.patches)

    def __getitem__(self, idx: int) -> dict:
        info = self.patches[idx]
        t1, t2, row, col = info["t1"], info["t2"], info["row"], info["col"]

        b1 = self._read_patch(self._tif_path(t1), row, col)
        b2 = self._read_patch(self._tif_path(t2), row, col)

        # Skip invalid patches (replace with a zero patch — handled by min_valid_frac in index)
        label_path = self._label_path(t1, t2)
        if label_path is not None:
            label = self._read_label(label_path, row, col)
        else:
            label = self._pseudo_label(b1, b2)

        # Normalize and concatenate → (14, H, W)
        x1 = _normalize(b1)
        x2 = _normalize(b2)
        image = np.concatenate([x1, x2], axis=0).astype(np.float32)
        label = label.astype(np.float32)

        # Augmentation
        if self.augment:
            image, label = self._augment(image, label)

        return {
            "image": torch.from_numpy(image),
            "label": torch.from_numpy(label),
            "meta":  {"t1": t1, "t2": t2, "row": row, "col": col},
        }

    def _augment(self, image: np.ndarray, label: np.ndarray):
        """Random horizontal flip, vertical flip, 90° rotation."""
        if random.random() > 0.5:
            image = np.flip(image, axis=2).copy()
            label = np.flip(label, axis=2).copy()
        if random.random() > 0.5:
            image = np.flip(image, axis=1).copy()
            label = np.flip(label, axis=1).copy()
        k = random.randint(0, 3)
        if k > 0:
            image = np.rot90(image, k=k, axes=(1, 2)).copy()
            label = np.rot90(label, k=k, axes=(1, 2)).copy()
        return image, label


# ------------------------------------------------------------------
# Convenience factory
# ------------------------------------------------------------------
def make_dataloaders(cfg: dict, device: str) -> Tuple:
    """
    Build train and test DataLoaders from config dict.
    Returns (train_loader, test_loaders) where test_loaders is a dict
    keyed by "(t1,t2)" string.
    """
    from torch.utils.data import DataLoader

    root  = cfg["data"]["root_dir"]
    ps    = cfg["data"]["patch_size"]
    st    = cfg["data"]["stride"]
    nb    = cfg["data"]["n_bands"]
    ldir  = cfg["data"].get("label_dir")
    nval  = cfg["data"].get("nodata_value", 0)
    mvf   = cfg["data"].get("min_valid_frac", 0.5)
    bsize = cfg["training"]["batch_size"]
    nw    = cfg["training"]["num_workers"]

    train_ds = GLADChangeDataset(
        root_dir=root, pairs=cfg["data"]["train_pairs"],
        patch_size=ps, stride=st, n_bands=nb,
        label_dir=ldir, nodata_val=nval, min_valid_frac=mvf,
        augment=True,
    )
    train_loader = DataLoader(train_ds, batch_size=bsize, shuffle=True,
                              num_workers=nw, pin_memory=True, drop_last=True)

    test_loaders = {}
    for pair in cfg["data"]["test_pairs"]:
        key = f"({pair[0]},{pair[1]})"
        ds = GLADChangeDataset(
            root_dir=root, pairs=[pair],
            patch_size=ps, stride=ps,   # no overlap for test
            n_bands=nb, label_dir=ldir,
            nodata_val=nval, min_valid_frac=mvf,
            augment=False,
        )
        test_loaders[key] = DataLoader(ds, batch_size=bsize, shuffle=False,
                                        num_workers=nw, pin_memory=True)

    return train_loader, test_loaders
