from .unet import UNet
from .bit  import BIT

__all__ = ["UNet", "BIT"]

_REGISTRY = {
    "unet": UNet,
    "bit":  BIT,
}

def build_model(cfg: dict):
    """
    Instantiate a model from config dict.
    cfg must have cfg['model']['name'] set to 'unet' or 'bit'.
    """
    name = cfg["model"]["name"].lower()
    if name not in _REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Choose from: {list(_REGISTRY)}")

    mc = cfg["model"]

    if name == "unet":
        return UNet(
            in_channels=mc["in_channels"],
            n_classes=mc["n_classes"],
            base_channels=mc["base_channels"],
        )

    if name == "bit":
        bc = mc["bit"]
        return BIT(
            in_channels=mc["in_channels"] // 2,  # per-image bands
            n_classes=mc["n_classes"],
            token_len=bc["token_len"],
            n_heads=bc["n_heads"],
            n_layers=bc["n_transformer_layers"],
            dropout=bc["dropout"],
        )
