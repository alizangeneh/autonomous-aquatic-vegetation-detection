from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class BinaryMetrics:
    iou: float
    f1: float
    precision: float
    recall: float
    tp: int
    fp: int
    tn: int
    fn: int

    def as_dict(self) -> Dict[str, float]:
        return {
            "iou": float(self.iou),
            "f1": float(self.f1),
            "precision": float(self.precision),
            "recall": float(self.recall),
            "tp": int(self.tp),
            "fp": int(self.fp),
            "tn": int(self.tn),
            "fn": int(self.fn),
        }


def _to_binary(x: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """
    Convert input to binary mask.
    - If float: threshold at `threshold`
    - If int/uint: treat > 0 as positive
    """
    if x.dtype.kind in {"f"}:
        return (x >= threshold).astype(np.uint8)
    return (x > 0).astype(np.uint8)


def _flatten_pair(pred: np.ndarray, target: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Flattens arrays and ensures compatible shapes.
    Supports:
      - (H, W), (H, W)
      - (H, W, 1), (H, W)
      - (1, H, W), (H, W)
      - (B, H, W), (B, H, W) (handled elsewhere)
    """
    if pred.ndim == 3 and pred.shape[-1] == 1:
        pred = pred[..., 0]
    if target.ndim == 3 and target.shape[-1] == 1:
        target = target[..., 0]
    pred = pred.reshape(-1)
    target = target.reshape(-1)
    if pred.shape != target.shape:
        raise ValueError(f"Pred/target shapes do not match after flatten: {pred.shape} vs {target.shape}")
    return pred, target


def confusion_counts(pred_bin: np.ndarray, target_bin: np.ndarray) -> Tuple[int, int, int, int]:
    """
    Returns: (tp, fp, tn, fn)
    """
    pred_bin, target_bin = _flatten_pair(pred_bin, target_bin)

    tp = int(np.sum((pred_bin == 1) & (target_bin == 1)))
    fp = int(np.sum((pred_bin == 1) & (target_bin == 0)))
    tn = int(np.sum((pred_bin == 0) & (target_bin == 0)))
    fn = int(np.sum((pred_bin == 0) & (target_bin == 1)))
    return tp, fp, tn, fn


def precision_recall_f1_iou(tp: int, fp: int, tn: int, fn: int) -> Tuple[float, float, float, float]:
    """
    Computes precision, recall, F1, IoU from confusion counts.
    Includes safe zero-division handling.
    """
    eps = 1e-12
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = (2 * precision * recall) / (precision + recall + eps)
    iou = tp / (tp + fp + fn + eps)
    return float(precision), float(recall), float(f1), float(iou)


def compute_binary_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    threshold: float = 0.5,
) -> BinaryMetrics:
    """
    Compute binary segmentation metrics.

    `pred` can be:
      - probabilities/logits in float (thresholded)
      - mask in int/bool (treated as >0)
    `target` is expected to be mask-like (0/1 or 0/255 etc).
    """
    pred_bin = _to_binary(pred, threshold=threshold)
    target_bin = _to_binary(target, threshold=0.5)

    tp, fp, tn, fn = confusion_counts(pred_bin, target_bin)
    prec, rec, f1, iou = precision_recall_f1_iou(tp, fp, tn, fn)

    return BinaryMetrics(
        iou=iou,
        f1=f1,
        precision=prec,
        recall=rec,
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
    )


def aggregate_metrics(metrics: Iterable[BinaryMetrics]) -> BinaryMetrics:
    """
    Aggregate by summing confusion counts then recomputing metrics.
    """
    tp = fp = tn = fn = 0
    for m in metrics:
        tp += int(m.tp)
        fp += int(m.fp)
        tn += int(m.tn)
        fn += int(m.fn)

    prec, rec, f1, iou = precision_recall_f1_iou(tp, fp, tn, fn)
    return BinaryMetrics(iou=iou, f1=f1, precision=prec, recall=rec, tp=tp, fp=fp, tn=tn, fn=fn)


def evaluate_npy_dirs(
    preds_dir: str,
    masks_dir: str,
    threshold: float = 0.5,
    strict_match: bool = True,
) -> Dict[str, float]:
    """
    Evaluate two directories of .npy files (predictions vs masks).

    Assumption:
      - Filenames match (or can match by stem if strict_match=False)
      - Each file contains (H,W) or (H,W,1) arrays

    Returns dict with aggregated metrics.
    """
    from pathlib import Path

    pdir = Path(preds_dir).expanduser().resolve()
    mdir = Path(masks_dir).expanduser().resolve()

    if not pdir.exists():
        raise FileNotFoundError(f"Predictions directory not found: {pdir}")
    if not mdir.exists():
        raise FileNotFoundError(f"Masks directory not found: {mdir}")

    pred_files = sorted([p for p in pdir.rglob("*.npy") if p.is_file()])
    mask_files = sorted([m for m in mdir.rglob("*.npy") if m.is_file()])

    if not pred_files:
        raise ValueError(f"No .npy prediction files found under: {pdir}")
    if not mask_files:
        raise ValueError(f"No .npy mask files found under: {mdir}")

    if strict_match:
        mask_map = {m.name: m for m in mask_files}
        pairs = [(p, mask_map.get(p.name)) for p in pred_files]
    else:
        mask_map = {m.stem.replace("_mask", ""): m for m in mask_files}
        pairs = []
        for p in pred_files:
            key = p.stem.replace("_pred", "").replace("_prediction", "")
            pairs.append((p, mask_map.get(key)))

    per_sample = []
    missing = 0

    for pred_path, mask_path in pairs:
        if mask_path is None:
            missing += 1
            continue
        pred = np.load(pred_path)
        mask = np.load(mask_path)
        per_sample.append(compute_binary_metrics(pred, mask, threshold=threshold))

    if not per_sample:
        raise ValueError("No prediction/mask pairs could be evaluated (check filenames and directories).")

    agg = aggregate_metrics(per_sample).as_dict()
    agg["evaluated_samples"] = float(len(per_sample))
    agg["missing_masks"] = float(missing)
    return agg
