from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

try:
    import torch
    import torch.nn as nn
except Exception as exc:  # pragma: no cover
    torch = None  # type: ignore
    nn = None  # type: ignore


@dataclass(frozen=True)
class DeepLabLiteConfig:
    in_channels: int = 3
    num_classes: int = 2
    base_channels: int = 32
    dropout: float = 0.1


def _require_torch() -> None:  # pragma: no cover
    if torch is None or nn is None:
        raise ImportError(
            "PyTorch is required to use this module. Install it first (pip install torch)."
        )


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, s: int = 1, p: int = 1, d: int = 1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=p, dilation=d, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):  # type: ignore[override]
        return self.net(x)


class ASPP(nn.Module):
    """
    A lightweight ASPP module (DeepLab-style) without external deps.
    """
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.b0 = ConvBNReLU(in_ch, out_ch, k=1, s=1, p=0, d=1)
        self.b1 = ConvBNReLU(in_ch, out_ch, k=3, s=1, p=6, d=6)
        self.b2 = ConvBNReLU(in_ch, out_ch, k=3, s=1, p=12, d=12)
        self.b3 = ConvBNReLU(in_ch, out_ch, k=3, s=1, p=18, d=18)

        self.proj = nn.Sequential(
            nn.Conv2d(out_ch * 4, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),
        )

    def forward(self, x):  # type: ignore[override]
        x0 = self.b0(x)
        x1 = self.b1(x)
        x2 = self.b2(x)
        x3 = self.b3(x)
        x = torch.cat([x0, x1, x2, x3], dim=1)
        return self.proj(x)


class SimpleBackbone(nn.Module):
    """
    Small CNN backbone to produce feature maps at 1/8 resolution.
    (Keeps this repo self-contained; can be replaced with torchvision backbones later.)
    """
    def __init__(self, in_ch: int, base: int) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            ConvBNReLU(in_ch, base, k=3, s=2, p=1),      # /2
            ConvBNReLU(base, base, k=3, s=1, p=1),
            ConvBNReLU(base, base * 2, k=3, s=2, p=1),   # /4
            ConvBNReLU(base * 2, base * 2, k=3, s=1, p=1),
            ConvBNReLU(base * 2, base * 4, k=3, s=2, p=1),  # /8
            ConvBNReLU(base * 4, base * 4, k=3, s=1, p=1),
        )

    def forward(self, x):  # type: ignore[override]
        return self.stem(x)


class DeepLabLite(nn.Module):
    """
    A minimal DeepLab-like segmentation model:
      backbone -> ASPP -> upsample -> logits
    Outputs logits (B, num_classes, H, W).
    """
    def __init__(self, cfg: DeepLabLiteConfig) -> None:
        _require_torch()
        super().__init__()
        self.backbone = SimpleBackbone(cfg.in_channels, cfg.base_channels)
        feat_ch = cfg.base_channels * 4

        self.aspp = ASPP(feat_ch, feat_ch)
        self.head = nn.Sequential(
            ConvBNReLU(feat_ch, feat_ch, k=3, s=1, p=1),
            nn.Dropout2d(p=cfg.dropout) if cfg.dropout and cfg.dropout > 0 else nn.Identity(),
            nn.Conv2d(feat_ch, cfg.num_classes, kernel_size=1),
        )

    def forward(self, x):  # type: ignore[override]
        h, w = x.shape[2], x.shape[3]
        feats = self.backbone(x)          # /8
        feats = self.aspp(feats)
        logits = self.head(feats)
        logits = nn.functional.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
        return logits


def build_deeplab_lite(
    in_channels: int = 3,
    num_classes: int = 2,
    base_channels: int = 32,
    dropout: float = 0.1,
) -> "DeepLabLite":
    _require_torch()
    cfg = DeepLabLiteConfig(
        in_channels=in_channels,
        num_classes=num_classes,
        base_channels=base_channels,
        dropout=dropout,
    )
    return DeepLabLite(cfg)
