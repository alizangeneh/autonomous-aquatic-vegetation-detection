from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from .metrics import aggregate_metrics, compute_binary_metrics


@dataclass(frozen=True)
class RobustnessSweep:
    name: str
    levels: List[float]


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)


def _load_yaml_if_available(path: Path) -> Dict:
    """
    Loads YAML config if PyYAML is installed.
    If not available, returns {} safely (no crash).
    """
    if not path.exists():
        return {}
    try:
        import yaml  # type: ignore
    except Exception:
        return {}

    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    return cfg


def _find_default_config() -> Path:
    # Project root is two levels up: src/evaluation -> src -> project root
    root = Path(__file__).resolve().parents[2]
    return root / "src" / "config" / "default.yaml"


def _default_reports_dir() -> Path:
    root = Path(__file__).resolve().parents[2]
    return root / "reports"


def _collect_npy_pairs(preds_dir: Path, masks_dir: Path) -> List[Tuple[Path, Path]]:
    pred_files = sorted([p for p in preds_dir.rglob("*.npy") if p.is_file()])
    mask_files = sorted([m for m in masks_dir.rglob("*.npy") if m.is_file()])

    mask_map = {m.name: m for m in mask_files}
    pairs: List[Tuple[Path, Path]] = []
    for p in pred_files:
        m = mask_map.get(p.name)
        if m is not None:
            pairs.append((p, m))
    return pairs


def _perturb_predictions(pred: np.ndarray, level: float, mode: str, rng: np.random.RandomState) -> np.ndarray:
    """
    Robustness simulation without requiring the sensing module yet.

    We emulate degradation by perturbing predicted probabilities/logits.
    This keeps the evaluation runnable and lets you produce a robustness report early.

    Modes:
      - turbidity: adds blur-like smoothing + small noise
      - sun_glint: injects sparse bright artifacts (spiky noise)
      - wave_blur: stronger smoothing
      - attenuation: shifts probabilities downward
    """
    x = pred.astype(np.float32)

    # Convert masks to "prob-like" if they are 0/1 or 0/255
    if x.dtype.kind != "f":
        x = x.astype(np.float32)

    # Ensure probabilities range [0,1] for stability
    # If values look like logits, roughly squash.
    if x.max() > 1.5 or x.min() < -0.5:
        x = 1.0 / (1.0 + np.exp(-x))
    else:
        x = np.clip(x, 0.0, 1.0)

    if mode in {"turbidity", "wave_blur"}:
        # Simple 2D box filter approximation
        k = int(max(1, round(1 + level * (7 if mode == "wave_blur" else 3))))
        if k % 2 == 0:
            k += 1
        pad = k // 2
        if x.ndim == 2:
            xp = np.pad(x, ((pad, pad), (pad, pad)), mode="reflect")
            out = np.zeros_like(x)
            for i in range(out.shape[0]):
                for j in range(out.shape[1]):
                    out[i, j] = float(np.mean(xp[i:i + k, j:j + k]))
            x = out
        elif x.ndim == 3 and x.shape[-1] == 1:
            x0 = x[..., 0]
            xp = np.pad(x0, ((pad, pad), (pad, pad)), mode="reflect")
            out = np.zeros_like(x0)
            for i in range(out.shape[0]):
                for j in range(out.shape[1]):
                    out[i, j] = float(np.mean(xp[i:i + k, j:j + k]))
            x = out[..., None]
        # Add mild gaussian noise
        x = np.clip(x + rng.normal(0.0, 0.03 * level, size=x.shape).astype(np.float32), 0.0, 1.0)

    elif mode == "sun_glint":
        # Sparse spiky artifacts
        p = min(0.25, 0.02 + 0.25 * level)
        spikes = (rng.rand(*x.shape) < p).astype(np.float32)
        amp = 0.2 + 0.8 * level
        x = np.clip(x + spikes * amp, 0.0, 1.0)

    elif mode == "attenuation":
        # Push probabilities downward (harder visibility)
        x = np.clip(x - (0.05 + 0.35 * level), 0.0, 1.0)

    else:
        # Unknown mode: return unchanged (safe behavior)
        return x

    return x


def _evaluate_pairs(pairs: List[Tuple[Path, Path]], threshold: float) -> Dict[str, float]:
    per_sample = []
    for pred_path, mask_path in pairs:
        pred = np.load(pred_path)
        mask = np.load(mask_path)
        per_sample.append(compute_binary_metrics(pred, mask, threshold=threshold))
    agg = aggregate_metrics(per_sample).as_dict()
    agg["evaluated_samples"] = float(len(per_sample))
    return agg


def _evaluate_robustness(
    pairs: List[Tuple[Path, Path]],
    threshold: float,
    sweeps: List[RobustnessSweep],
    seed: int,
) -> Dict:
    rng = np.random.RandomState(seed)

    # Baseline metrics
    baseline = _evaluate_pairs(pairs, threshold=threshold)

    results = {
        "baseline": baseline,
        "sweeps": {},
    }

    # Load preds/masks once per sample per level (memory-safe)
    for sweep in sweeps:
        sweep_out = []
        for level in sweep.levels:
            per_sample = []
            for pred_path, mask_path in pairs:
                pred = np.load(pred_path)
                mask = np.load(mask_path)

                pred_perturbed = _perturb_predictions(pred, level=level, mode=sweep.name, rng=rng)
                per_sample.append(compute_binary_metrics(pred_perturbed, mask, threshold=threshold))

            agg = aggregate_metrics(per_sample).as_dict()
            agg["level"] = float(level)
            agg["evaluated_samples"] = float(len(per_sample))
            sweep_out.append(agg)

        results["sweeps"][sweep.name] = sweep_out

    return results


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run evaluation + robustness tests (safe to run early).")
    p.add_argument("--preds", type=str, default="data/interim/test/images", help="Directory containing prediction .npy files.")
    p.add_argument("--masks", type=str, default="data/interim/test/masks", help="Directory containing mask .npy files.")
    p.add_argument("--threshold", type=float, default=0.5, help="Threshold for converting probabilities to binary.")
    p.add_argument("--config", type=str, default="", help="Path to YAML config. If empty, uses src/config/default.yaml if present.")
    p.add_argument("--out", type=str, default="", help="Output JSON path. Default: reports/robustness_report.json")
    p.add_argument("--seed", type=int, default=42, help="Random seed for robustness perturbations.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    _seed_everything(args.seed)

    cfg_path = Path(args.config).expanduser().resolve() if args.config.strip() else _find_default_config()
    cfg = _load_yaml_if_available(cfg_path)

    # Allow config overrides if YAML is present
    threshold = float(args.threshold)
    try:
        threshold = float(cfg.get("evaluation", {}).get("threshold", threshold))
    except Exception:
        pass

    preds_dir = Path(args.preds).expanduser().resolve()
    masks_dir = Path(args.masks).expanduser().resolve()

    if not preds_dir.exists():
        raise FileNotFoundError(f"Predictions directory not found: {preds_dir}")
    if not masks_dir.exists():
        raise FileNotFoundError(f"Masks directory not found: {masks_dir}")

    pairs = _collect_npy_pairs(preds_dir, masks_dir)
    if not pairs:
        raise ValueError(
            "No matching prediction/mask .npy pairs found.\n"
            f"- preds_dir: {preds_dir}\n"
            f"- masks_dir: {masks_dir}\n"
            "Make sure filenames match (e.g., same .npy names in both directories)."
        )

    # Robustness suite definition (aligned with your YAML keys)
    sweeps = [
        RobustnessSweep(name="turbidity", levels=[0.0, 0.2, 0.4, 0.6, 0.8]),
        RobustnessSweep(name="sun_glint", levels=[0.0, 0.2, 0.4, 0.6, 0.8]),
        RobustnessSweep(name="wave_blur", levels=[0.0, 0.25, 0.5, 0.75, 1.0]),
        RobustnessSweep(name="attenuation", levels=[0.0, 0.25, 0.5, 0.75, 1.0]),
    ]

    report = {
        "meta": {
            "config_path": str(cfg_path) if cfg_path.exists() else "",
            "preds_dir": str(preds_dir),
            "masks_dir": str(masks_dir),
            "threshold": float(threshold),
            "seed": int(args.seed),
        },
        "results": _evaluate_robustness(pairs, threshold=threshold, sweeps=sweeps, seed=args.seed),
    }

    out_path = Path(args.out).expanduser().resolve() if args.out.strip() else (_default_reports_dir() / "robustness_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("Robustness evaluation complete.")
    print(f"Report written to: {out_path}")


if __name__ == "__main__":
    main()
