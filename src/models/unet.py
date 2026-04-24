"""
FC-EF U-Net — Fully Convolutional Early Fusion
================================================
The simplest and most effective change detection baseline.
T1 and T2 are concatenated along the channel dimension (early fusion)
before the encoder, giving the model access to both images at every layer.

Input  : (B, 14, H, W)  — 7 GLAD ARD bands × 2 images
Output : (B,  1, H, W)  — binary change logits (sigmoid not applied)

Reference: Caye Daudt et al. 2018 "Fully Convolutional Siamese Networks
           for Change Detection", ICIP 2018.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------------
class _ConvBnRelu(nn.Sequential):
    def __init__(self, in_ch: int, out_ch: int, kernel: int = 3):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel, padding=kernel // 2, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


class _EncoderBlock(nn.Module):
    """Two conv-bn-relu + MaxPool."""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            _ConvBnRelu(in_ch, out_ch),
            _ConvBnRelu(out_ch, out_ch),
        )
        self.pool = nn.MaxPool2d(2, 2)

    def forward(self, x):
        skip = self.block(x)
        return self.pool(skip), skip


class _DecoderBlock(nn.Module):
    """Bilinear upsample + skip connection concat + two conv-bn-relu."""
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
        )
        self.block = nn.Sequential(
            _ConvBnRelu(out_ch + skip_ch, out_ch),
            _ConvBnRelu(out_ch, out_ch),
        )

    def forward(self, x, skip):
        x = self.up(x)
        # Handle size mismatch from odd-sized inputs
        if x.shape != skip.shape:
            x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.block(x)


# ------------------------------------------------------------------
class UNet(nn.Module):
    """
    Early-Fusion U-Net for change detection.

    Args:
        in_channels : total input channels (n_bands * 2, default 14)
        n_classes   : output channels (1 for binary change)
        base_channels: feature channels in first encoder block (doubles each level)
    """

    def __init__(self, in_channels: int = 14, n_classes: int = 1, base_channels: int = 64):
        super().__init__()
        b = base_channels

        # Encoder
        self.enc1 = _EncoderBlock(in_channels, b)
        self.enc2 = _EncoderBlock(b,      b * 2)
        self.enc3 = _EncoderBlock(b * 2,  b * 4)
        self.enc4 = _EncoderBlock(b * 4,  b * 8)

        # Bottleneck
        self.bottleneck = nn.Sequential(
            _ConvBnRelu(b * 8,  b * 16),
            _ConvBnRelu(b * 16, b * 16),
        )

        # Decoder
        self.dec4 = _DecoderBlock(b * 16, b * 8,  b * 8)
        self.dec3 = _DecoderBlock(b * 8,  b * 4,  b * 4)
        self.dec2 = _DecoderBlock(b * 4,  b * 2,  b * 2)
        self.dec1 = _DecoderBlock(b * 2,  b,       b)

        # Head
        self.head = nn.Conv2d(b, n_classes, kernel_size=1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, 14, H, W)  — T1 and T2 concatenated along channels
        returns: (B, 1, H, W) logits
        """
        x1, s1 = self.enc1(x)
        x2, s2 = self.enc2(x1)
        x3, s3 = self.enc3(x2)
        x4, s4 = self.enc4(x3)

        b = self.bottleneck(x4)

        d4 = self.dec4(b,  s4)
        d3 = self.dec3(d4, s3)
        d2 = self.dec2(d3, s2)
        d1 = self.dec1(d2, s1)

        return self.head(d1)

    @property
    def n_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
