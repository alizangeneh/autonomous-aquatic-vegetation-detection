from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

try:
    import torch
    import torch.nn as nn
except Exception as exc:  # pragma: no cover
    torch = None  # type: ignore
    nn = None  # type: ignore


@dataclass(frozen=True)
class UNetConfig:
    in_channels: int = 3
    num_classes: int = 2
    base_channels: int = 32
    dropout: float = 0.1


def _require_torch() -> None:  # pragma: no cover
    if torch is None or nn is None:
        raise ImportError(
            "PyTorch is required to use this module. Install it first (pip install torch)."
        )


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.drop = nn.Dropout2d(p=dropout) if dropout and dropout > 0 else nn.Identity()

    def forward(self, x):  # type: ignore[override]
        x = self.block(x)
        return self.drop(x)


class UNet(nn.Module):
    """
    A compact, reliable UNet implementation for binary/multi-class segmentation.
    Outputs logits with shape: (B, num_classes, H, W).
    """
    def __init__(self, cfg: UNetConfig) -> None:
        _require_torch()
        super().__init__()

        c = cfg.base_channels
        self.enc1 = ConvBlock(cfg.in_channels, c, dropout=cfg.dropout)
        self.pool1 = nn.MaxPool2d(2)

        self.enc2 = ConvBlock(c, c * 2, dropout=cfg.dropout)
        self.pool2 = nn.MaxPool2d(2)

        self.enc3 = ConvBlock(c * 2, c * 4, dropout=cfg.dropout)
        self.pool3 = nn.MaxPool2d(2)

        self.bottleneck = ConvBlock(c * 4, c * 8, dropout=cfg.dropout)

        self.up3 = nn.ConvTranspose2d(c * 8, c * 4, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(c * 8, c * 4, dropout=cfg.dropout)

        self.up2 = nn.ConvTranspose2d(c * 4, c * 2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(c * 4, c * 2, dropout=cfg.dropout)

        self.up1 = nn.ConvTranspose2d(c * 2, c, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(c * 2, c, dropout=cfg.dropout)

        self.head = nn.Conv2d(c, cfg.num_classes, kernel_size=1)

    @staticmethod
    def _center_crop(tensor, target_hw: Tuple[int, int]):
        _, _, h, w = tensor.shape
        th, tw = target_hw
        if h == th and w == tw:
            return tensor
        y1 = max(0, (h - th) // 2)
        x1 = max(0, (w - tw) // 2)
        return tensor[:, :, y1:y1 + th, x1:x1 + tw]

    def forward(self, x):  # type: ignore[override]
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))

        b = self.bottleneck(self.pool3(e3))

        d3 = self.up3(b)
        e3c = self._center_crop(e3, (d3.shape[2], d3.shape[3]))
        d3 = self.dec3(torch.cat([d3, e3c], dim=1))

        d2 = self.up2(d3)
        e2c = self._center_crop(e2, (d2.shape[2], d2.shape[3]))
        d2 = self.dec2(torch.cat([d2, e2c], dim=1))

        d1 = self.up1(d2)
        e1c = self._center_crop(e1, (d1.shape[2], d1.shape[3]))
        d1 = self.dec1(torch.cat([d1, e1c], dim=1))

        return self.head(d1)


def build_unet(
    in_channels: int = 3,
    num_classes: int = 2,
    base_channels: int = 32,
    dropout: float = 0.1,
) -> "UNet":
    """
    Factory function to construct UNet from simple params.
    """
    _require_torch()
    cfg = UNetConfig(
        in_channels=in_channels,
        num_classes=num_classes,
        base_channels=base_channels,
        dropout=dropout,
    )
    return UNet(cfg)
