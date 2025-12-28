from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# Torch is required for training. We import it lazily but fail clearly.
try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
except Exception as exc:  # pragma: no cover
    torch = None  # type: ignore
    nn = None  # type: ignore
    DataLoader = None  # type: ignore
    Dataset = object  # type: ignore


def _require_torch() -> None:  # pragma: no cover
    if torch is None or nn is None:
        raise ImportError("PyTorch is required for training. Install it first (pip install torch).")


# -------------------------
# Config loading (YAML optional)
# -------------------------

def _load_yaml_if_available(path: Path) -> Dict:
    if not path.exists():
        return {}
    try:
        import yaml  # type: ignore
    except Exception:
        return {}
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _default_config_path() -> Path:
    return _project_root() / "src" / "config" / "default.yaml"


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _auto_device(device_cfg: str) -> torch.device:
    if device_cfg.lower() == "cpu":
        return torch.device("cpu")
    if device_cfg.lower() == "cuda":
        return torch.device("cuda")
    # auto
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _seed_all(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# -------------------------
# Dataset
# -------------------------

class NpySegmentationDataset(Dataset):
    """
    Expects:
      data/interim/<split>/images/*.npy  -> (H,W,3) float32 or (H,W,C)
      data/interim/<split>/masks/*.npy   -> (H,W) uint8 (0/1) or float
    """
    def __init__(self, images_dir: Path, masks_dir: Path, num_classes: int) -> None:
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.num_classes = num_classes

        if not images_dir.exists():
            raise FileNotFoundError(f"Images dir not found: {images_dir}")
        if not masks_dir.exists():
            raise FileNotFoundError(f"Masks dir not found: {masks_dir}")

        self.image_files = sorted([p for p in images_dir.rglob("*.npy") if p.is_file()])
        if not self.image_files:
            raise ValueError(f"No .npy images found under: {images_dir}")

    def __len__(self) -> int:
        return len(self.image_files)

    def __getitem__(self, idx: int):
        img_path = self.image_files[idx]
        mask_path = self.masks_dir / img_path.name  # filename match

        if not mask_path.exists():
            raise FileNotFoundError(f"Mask not found for {img_path.name} at {mask_path}")

        x = np.load(img_path).astype(np.float32)  # (H,W,C) or (H,W)
        y = np.load(mask_path)

        # Ensure image shape (C,H,W)
        if x.ndim == 2:
            x = x[..., None]
        if x.ndim == 3:
            x = np.transpose(x, (2, 0, 1))  # C,H,W

        # Normalize safety: if values look like 0..255
        if x.max() > 1.5:
            x = x / 255.0

        # Mask -> long tensor with class indices (H,W)
        if y.ndim == 3 and y.shape[-1] == 1:
            y = y[..., 0]
        if y.dtype.kind in {"f"}:
            # If float mask, threshold to nearest class
            if self.num_classes == 2:
                y = (y >= 0.5).astype(np.int64)
            else:
                y = np.clip(np.round(y), 0, self.num_classes - 1).astype(np.int64)
        else:
            # uint8 0/255 etc
            if self.num_classes == 2:
                y = (y > 127).astype(np.int64) if y.max() > 1 else (y > 0).astype(np.int64)
            else:
                y = np.clip(y.astype(np.int64), 0, self.num_classes - 1)

        return torch.from_numpy(x), torch.from_numpy(y)


# -------------------------
# Metrics (fast training-side)
# -------------------------

@torch.no_grad()
def _batch_iou_from_logits(logits: torch.Tensor, targets: torch.Tensor, num_classes: int) -> float:
    """
    Computes mean IoU for binary (class=1) or macro IoU for multi-class.
    """
    if num_classes == 2:
        pred = torch.argmax(logits, dim=1)  # (B,H,W) in {0,1}
        gt = targets
        tp = torch.sum((pred == 1) & (gt == 1)).item()
        fp = torch.sum((pred == 1) & (gt == 0)).item()
        fn = torch.sum((pred == 0) & (gt == 1)).item()
        denom = tp + fp + fn
        return float(tp / (denom + 1e-12))

    pred = torch.argmax(logits, dim=1)
    ious = []
    for cls in range(num_classes):
        tp = torch.sum((pred == cls) & (targets == cls)).item()
        fp = torch.sum((pred == cls) & (targets != cls)).item()
        fn = torch.sum((pred != cls) & (targets == cls)).item()
        denom = tp + fp + fn
        ious.append(tp / (denom + 1e-12))
    return float(sum(ious) / len(ious))


# -------------------------
# Model factory
# -------------------------

def _build_model(arch: str, in_channels: int, num_classes: int, dropout: float) -> nn.Module:
    arch = arch.lower().strip()
    if arch == "unet":
        from src.models.unet import build_unet
        return build_unet(in_channels=in_channels, num_classes=num_classes, dropout=dropout)
    if arch in {"deeplab", "deeplab_lite", "deeplablite"}:
        from src.models.deeplab import build_deeplab_lite
        return build_deeplab_lite(in_channels=in_channels, num_classes=num_classes, dropout=dropout)
    raise ValueError(f"Unknown architecture: {arch}")


# -------------------------
# Train loop
# -------------------------

def _train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: Optional[torch.cuda.amp.GradScaler],
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    n = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        if scaler is not None:
            with torch.cuda.amp.autocast():
                logits = model(x)
                loss = nn.functional.cross_entropy(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(x)
            loss = nn.functional.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()

        bs = x.size(0)
        total_loss += float(loss.item()) * bs
        n += bs

    return total_loss / max(1, n)


@torch.no_grad()
def _validate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_iou = 0.0
    n = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        logits = model(x)
        loss = nn.functional.cross_entropy(logits, y)
        iou = _batch_iou_from_logits(logits, y, num_classes=num_classes)

        bs = x.size(0)
        total_loss += float(loss.item()) * bs
        total_iou += float(iou) * bs
        n += bs

    return total_loss / max(1, n), total_iou / max(1, n)


# -------------------------
# Entry point
# -------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train segmentation model from interim .npy tensors.")
    p.add_argument("--config", type=str, default="", help="Path to config YAML (optional).")
    return p.parse_args()


def main() -> None:
    _require_torch()

    args = parse_args()
    cfg_path = Path(args.config).expanduser().resolve() if args.config.strip() else _default_config_path()
    cfg = _load_yaml_if_available(cfg_path)

    # Defaults (safe)
    seed = int(cfg.get("project", {}).get("seed", 42))
    device_cfg = str(cfg.get("project", {}).get("device", "auto"))
    data_dir = str(cfg.get("paths", {}).get("interim_dir", "data/interim"))
    out_root = Path(str(cfg.get("project", {}).get("output_dir", "reports"))).expanduser().resolve()

    model_cfg = cfg.get("model", {}) if isinstance(cfg.get("model", {}), dict) else {}
    arch = str(model_cfg.get("architecture", "unet"))
    num_classes = int(model_cfg.get("num_classes", 2))
    dropout = float(model_cfg.get("dropout", 0.1))

    data_cfg = cfg.get("data", {}) if isinstance(cfg.get("data", {}), dict) else {}
    channels = data_cfg.get("channels", ["rgb"])
    in_channels = int(len(channels)) * 3 if channels == ["rgb"] else 3  # simple default

    train_cfg = cfg.get("training", {}) if isinstance(cfg.get("training", {}), dict) else {}
    epochs = int(train_cfg.get("epochs", 30))
    batch_size = int(train_cfg.get("batch_size", 8))
    lr = float(train_cfg.get("learning_rate", 3e-4))
    weight_decay = float(train_cfg.get("weight_decay", 1e-2))
    mixed_precision = bool(train_cfg.get("mixed_precision", True))
    num_workers = int(train_cfg.get("num_workers", 4))

    _ensure_dir(out_root)
    _ensure_dir(out_root / "checkpoints")
    _ensure_dir(out_root / "logs")

    device = _auto_device(device_cfg)
    _seed_all(seed)

    # Paths
    interim = Path(data_dir).expanduser().resolve()
    train_images = interim / "train" / "images"
    train_masks = interim / "train" / "masks"
    val_images = interim / "val" / "images"
    val_masks = interim / "val" / "masks"

    # Data
    train_ds = NpySegmentationDataset(train_images, train_masks, num_classes=num_classes)
    val_ds = NpySegmentationDataset(val_images, val_masks, num_classes=num_classes)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    # Model
    model = _build_model(arch=arch, in_channels=3, num_classes=num_classes, dropout=dropout)
    model = model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    scaler = torch.cuda.amp.GradScaler() if (mixed_precision and device.type == "cuda") else None

    # Logging
    run_meta = {
        "config_path": str(cfg_path) if cfg_path.exists() else "",
        "seed": seed,
        "device": str(device),
        "architecture": arch,
        "num_classes": num_classes,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": lr,
        "weight_decay": weight_decay,
        "mixed_precision": bool(scaler is not None),
        "data_interim_dir": str(interim),
    }
    (out_root / "logs" / "run_meta.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")

    best_val_iou = -1.0
    history: List[Dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        tr_loss = _train_one_epoch(model, train_loader, optimizer, scaler, device)
        va_loss, va_iou = _validate(model, val_loader, device, num_classes=num_classes)

        history.append(
            {
                "epoch": float(epoch),
                "train_loss": float(tr_loss),
                "val_loss": float(va_loss),
                "val_iou": float(va_iou),
            }
        )

        # Save best
        if va_iou > best_val_iou:
            best_val_iou = va_iou
            ckpt_path = out_root / "checkpoints" / "best.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_iou": best_val_iou,
                    "config": cfg,
                },
                ckpt_path,
            )

        print(f"[{epoch:03d}/{epochs}] train_loss={tr_loss:.4f} val_loss={va_loss:.4f} val_iou={va_iou:.4f}")

    (out_root / "logs" / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Training complete. Best val_iou={best_val_iou:.4f}")
    print(f"Artifacts saved under: {out_root}")


if __name__ == "__main__":
    main()
