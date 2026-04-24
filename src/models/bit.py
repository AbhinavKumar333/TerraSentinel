"""
BIT — Bitemporal Image Transformer
=====================================
Chen et al. 2021 "Remote Sensing Image Change Detection with Transformers"
https://arxiv.org/abs/2103.00208

Architecture:
  1. Shared ResNet-18 backbone — extracts spatial features from T1 and T2 separately
  2. Tokenizer (1×1 conv → global avg pool) — compresses spatial features to L tokens
  3. Transformer encoder — models long-range dependencies across tokens
  4. MLP Decoder — reconstructs spatial change map from enriched tokens + CNN features

Input  : (B, 14, H, W) — first 7 ch = T1, last 7 ch = T2
Output : (B,  1, H, W) — binary change logits
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights


# ------------------------------------------------------------------
# Lightweight ResNet-18 backbone (shared between T1 and T2)
# ------------------------------------------------------------------
class ResNetEncoder(nn.Module):
    """
    ResNet-18 truncated at layer3 to keep spatial resolution reasonable.
    Adapted for arbitrary in_channels (from 3 RGB to n_bands).
    """
    def __init__(self, in_channels: int = 7, pretrained: bool = True):
        super().__init__()
        if pretrained:
            base = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        else:
            base = resnet18(weights=None)

        # Adapt first conv to in_channels
        orig_weight = base.conv1.weight.data  # (64, 3, 7, 7)
        new_conv = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        if pretrained and in_channels <= 3:
            new_conv.weight.data = orig_weight[:, :in_channels, :, :]
        elif pretrained:
            # Repeat/tile RGB weights across extra channels
            repeat = in_channels // 3 + 1
            tiled  = orig_weight.repeat(1, repeat, 1, 1)[:, :in_channels, :, :]
            new_conv.weight.data = tiled / (in_channels / 3)
        base.conv1 = new_conv

        self.layer0 = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
        self.layer1 = base.layer1   # 64 ch,  H/4
        self.layer2 = base.layer2   # 128 ch, H/8
        self.layer3 = base.layer3   # 256 ch, H/16
        self.out_channels = 256

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer0(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        return x   # (B, 256, H/16, W/16)


# ------------------------------------------------------------------
# Tokenizer — compresses CNN feature map to a sequence of tokens
# ------------------------------------------------------------------
class Tokenizer(nn.Module):
    """
    Projects CNN features (B, C, H, W) → token sequence (B, L, D).
    Uses L learnable spatial average pooling regions (via 1x1 conv + softmax attention).
    """
    def __init__(self, in_channels: int, token_len: int = 4, embed_dim: int = 64):
        super().__init__()
        self.token_len = token_len
        # Query convolution: each of the L tokens attends over spatial positions
        self.query_conv = nn.Conv2d(in_channels, token_len, kernel_size=1)
        # Projection to embed_dim
        self.proj = nn.Linear(in_channels, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, C, H, W)
        returns: (B, L, D)
        """
        B, C, H, W = x.shape
        attn = self.query_conv(x)                     # (B, L, H, W)
        attn = attn.view(B, self.token_len, H * W)
        attn = F.softmax(attn, dim=-1)                # (B, L, HW)

        x_flat = x.view(B, C, H * W)                 # (B, C, HW)
        tokens = torch.bmm(attn, x_flat.permute(0, 2, 1))  # (B, L, C)
        tokens = self.proj(tokens)                    # (B, L, D)
        return tokens


# ------------------------------------------------------------------
# Transformer Encoder
# ------------------------------------------------------------------
class TransformerEncoder(nn.Module):
    def __init__(self, embed_dim: int, n_heads: int, n_layers: int, dropout: float = 0.1):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=n_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout, batch_first=True,
            norm_first=True,                # Pre-norm is more stable
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=n_layers,
                                                  enable_nested_tensor=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens: (B, L, D) → (B, L, D)"""
        return self.transformer(tokens)


# ------------------------------------------------------------------
# Decoder — upsamples back to full resolution
# ------------------------------------------------------------------
class _ConvBnRelu(nn.Sequential):
    def __init__(self, in_ch, out_ch, k=3):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, k, padding=k // 2, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


class BITDecoder(nn.Module):
    """
    Projects enriched tokens back to spatial feature maps, then
    progressively upsamples to original resolution using CNN features.
    """
    def __init__(self, embed_dim: int, cnn_channels: int, n_classes: int = 1):
        super().__init__()
        # Token → spatial map projection
        self.token_proj = nn.Linear(embed_dim, cnn_channels)

        # Upsampling path
        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            _ConvBnRelu(cnn_channels * 2, cnn_channels // 2),
        )
        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            _ConvBnRelu(cnn_channels // 2, cnn_channels // 4),
        )
        self.up3 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            _ConvBnRelu(cnn_channels // 4, cnn_channels // 8),
        )
        self.up4 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            _ConvBnRelu(cnn_channels // 8, cnn_channels // 16),
        )
        self.head = nn.Conv2d(cnn_channels // 16, n_classes, kernel_size=1)

    def forward(self, tokens: torch.Tensor, feat_hw: tuple) -> torch.Tensor:
        """
        tokens  : (B, L, D)
        feat_hw : (H_feat, W_feat) — spatial dims of CNN features
        Returns : (B, n_classes, H_orig, W_orig)
        """
        B, L, D = tokens.shape
        Hf, Wf = feat_hw

        # Average tokens, project to cnn_channels, reshape to spatial
        t = tokens.mean(dim=1)              # (B, D)
        t = self.token_proj(t)              # (B, cnn_channels)
        t = t.unsqueeze(-1).unsqueeze(-1)   # (B, cnn_channels, 1, 1)
        t = t.expand(-1, -1, Hf, Wf)       # (B, cnn_channels, Hf, Wf)

        # We pass CNN difference as the other half of the concat
        # (caller provides feat_diff of shape (B, cnn_channels, Hf, Wf))
        # This is stored as self._feat_diff and injected by BIT.forward()
        x = torch.cat([t, self._feat_diff], dim=1)   # (B, cnn_channels*2, Hf, Wf)

        x = self.up1(x)
        x = self.up2(x)
        x = self.up3(x)
        x = self.up4(x)
        return self.head(x)


# ------------------------------------------------------------------
# BIT — Full Model
# ------------------------------------------------------------------
class BIT(nn.Module):
    """
    Bitemporal Image Transformer for change detection.

    Args:
        in_channels   : bands per image (7 for GLAD ARD)
        n_classes     : 1 for binary change
        token_len     : number of semantic tokens per image
        embed_dim     : transformer embedding dimension
        n_heads       : transformer attention heads
        n_layers      : number of transformer encoder layers
        dropout       : transformer dropout
        pretrained    : use ImageNet-pretrained ResNet-18
    """

    def __init__(
        self,
        in_channels:  int  = 7,
        n_classes:    int  = 1,
        token_len:    int  = 4,
        embed_dim:    int  = 64,
        n_heads:      int  = 8,
        n_layers:     int  = 4,
        dropout:      float = 0.1,
        pretrained:   bool  = True,
    ):
        super().__init__()

        # Shared backbone (weights shared between T1 and T2)
        self.backbone = ResNetEncoder(in_channels=in_channels, pretrained=pretrained)
        C = self.backbone.out_channels   # 256

        # Tokenizer (shared for both images)
        self.tokenizer = Tokenizer(in_channels=C, token_len=token_len, embed_dim=embed_dim)

        # Transformer encoder (processes T1 + T2 tokens jointly)
        # Token sequence: [T1 tokens | T2 tokens] → length = 2 * token_len
        self.transformer = TransformerEncoder(embed_dim, n_heads, n_layers, dropout)

        # Decoder
        self.decoder = BITDecoder(embed_dim=embed_dim, cnn_channels=C, n_classes=n_classes)

        self._init_decoder()

    def _init_decoder(self):
        for m in self.decoder.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, 14, H, W) — first 7 = T1, last 7 = T2
        Returns: (B, 1, H, W) change logits
        """
        nb = x.shape[1] // 2
        t1, t2 = x[:, :nb], x[:, nb:]

        # Shared backbone
        f1 = self.backbone(t1)   # (B, 256, H/16, W/16)
        f2 = self.backbone(t2)

        # Tokenize
        tok1 = self.tokenizer(f1)   # (B, L, D)
        tok2 = self.tokenizer(f2)
        tokens = torch.cat([tok1, tok2], dim=1)   # (B, 2L, D)

        # Transformer
        tokens = self.transformer(tokens)   # (B, 2L, D)

        # Feature difference for decoder spatial context
        feat_diff = torch.abs(f1 - f2)
        self.decoder._feat_diff = feat_diff

        # Decode
        out = self.decoder(tokens, feat_hw=(f1.shape[2], f1.shape[3]))

        # Resize to input resolution
        if out.shape[2:] != x.shape[2:]:
            out = F.interpolate(out, size=x.shape[2:], mode="bilinear", align_corners=False)

        return out

    @property
    def n_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
