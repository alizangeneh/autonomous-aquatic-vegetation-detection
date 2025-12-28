from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
MASK_EXTS = {".png", ".tif", ".tiff"}


@dataclass(frozen=True)
class DatasetLayout:
    """
    Standardized dataset layout under the project's data directory.

    processed/
      train/
        images/
        masks/
      val/
        images/
        masks/
      test/
        images/
        masks/
    """
    processed_dir: Path

    @property
    def train_images(self) -> Path:
        return self.processed_dir / "train" / "images"

    @property
    def train_masks(self) -> Path:
        return self.processed_dir / "train" / "masks"

    @property
    def val_images(self) -> Path:
        return self.processed_dir / "val" / "images"

    @property
    def val_masks(self) -> Path:
        return self.processed_dir / "val" / "masks"

    @property
    def test_images(self) -> Path:
        return self.processed_dir / "test" / "images"

    @property
    def test_masks(self) -> Path:
        return self.processed_dir / "test" / "masks"

    def ensure(self) -> None:
        for p in [
            self.train_images, self.train_masks,
            self.val_images, self.val_masks,
            self.test_images, self.test_masks,
        ]:
            p.mkdir(parents=True, exist_ok=True)


def _list_files(root: Path, exts: set[str]) -> List[Path]:
    files: List[Path] = []
    if not root.exists():
        return files
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            files.append(p)
    return sorted(files)


def _pair_images_and_masks(images: List[Path], masks: List[Path]) -> List[Tuple[Path, Path]]:
    """
    Pair images with masks based on stem matching.

    Assumption:
    - image stem and mask stem share a common ID.
    - Example: sample_001_rgb.png pairs with sample_001_mask.png OR sample_001.png with sample_001_mask.png
    """
    mask_by_key: Dict[str, Path] = {}
    for m in masks:
        key = m.stem.replace("_mask", "")
        mask_by_key[key] = m

    pairs: List[Tuple[Path, Path]] = []
    for img in images:
        key = img.stem.replace("_rgb", "").replace("_image", "")
        if key in mask_by_key:
            pairs.append((img, mask_by_key[key]))
    return pairs


def _split(pairs: List[Tuple[Path, Path]], train: float, val: float, test: float) -> Dict[str, List[Tuple[Path, Path]]]:
    if not pairs:
        return {"train": [], "val": [], "test": []}

    total = train + val + test
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Splits must sum to 1.0 (got {total}).")

    n = len(pairs)
    n_train = int(round(n * train))
    n_val = int(round(n * val))

    # Ensure deterministic split (pairs already sorted)
    train_pairs = pairs[:n_train]
    val_pairs = pairs[n_train:n_train + n_val]
    test_pairs = pairs[n_train + n_val:]

    return {"train": train_pairs, "val": val_pairs, "test": test_pairs}


def _safe_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    # Avoid importing shutil globally to keep module lean and explicit
    import shutil  # noqa: WPS433
    shutil.copy2(src, dst)


def build_dataset(
    raw_images_dir: Path,
    raw_masks_dir: Optional[Path],
    processed_dir: Path,
    train_split: float,
    val_split: float,
    test_split: float,
) -> Path:
    """
    Build a standardized dataset layout under processed_dir.

    If raw_masks_dir is None, this will build an image-only dataset layout:
    processed/{train,val,test}/images
    """
    layout = DatasetLayout(processed_dir=processed_dir)
    layout.ensure()

    images = _list_files(raw_images_dir, IMAGE_EXTS)

    if raw_masks_dir is None:
        # Image-only split
        pairs = [(img, None) for img in images]  # type: ignore[list-item]
        # Reuse splitting logic by adapting type
        n = len(pairs)
        n_train = int(round(n * train_split))
        n_val = int(round(n * val_split))
        splits = {
            "train": pairs[:n_train],
            "val": pairs[n_train:n_train + n_val],
            "test": pairs[n_train + n_val:],
        }

        manifest = {"mode": "images_only", "count": len(images), "splits": {k: len(v) for k, v in splits.items()}}
        (processed_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        for split_name, items in splits.items():
            for img_path, _ in items:
                dst_img = processed_dir / split_name / "images" / img_path.name
                _safe_copy(img_path, dst_img)

        return processed_dir

    masks = _list_files(raw_masks_dir, MASK_EXTS)
    paired = _pair_images_and_masks(images, masks)

    splits = _split(paired, train_split, val_split, test_split)

    manifest = {
        "mode": "images_and_masks",
        "raw_images_dir": str(raw_images_dir),
        "raw_masks_dir": str(raw_masks_dir),
        "paired_count": len(paired),
        "unpaired_images": max(0, len(images) - len(paired)),
        "unpaired_masks": max(0, len(masks) - len(paired)),
        "splits": {k: len(v) for k, v in splits.items()},
    }
    (processed_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    for split_name, items in splits.items():
        for img_path, mask_path in items:
            dst_img = processed_dir / split_name / "images" / img_path.name
            dst_mask = processed_dir / split_name / "masks" / mask_path.name
            _safe_copy(img_path, dst_img)
            _safe_copy(mask_path, dst_mask)

    return processed_dir


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build a standardized dataset layout under data/processed.")
    p.add_argument("--raw-images", type=str, required=True, help="Path to raw images directory (e.g., data/raw/images).")
    p.add_argument("--raw-masks", type=str, default="", help="Path to raw masks directory (e.g., data/raw/masks). Optional.")
    p.add_argument("--processed", type=str, default="data/processed", help="Output processed directory.")
    p.add_argument("--train", type=float, default=0.8, help="Train split fraction.")
    p.add_argument("--val", type=float, default=0.1, help="Validation split fraction.")
    p.add_argument("--test", type=float, default=0.1, help="Test split fraction.")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    raw_images_dir = Path(args.raw_images).expanduser().resolve()
    raw_masks_dir = Path(args.raw_masks).expanduser().resolve() if args.raw_masks.strip() else None
    processed_dir = Path(args.processed).expanduser().resolve()

    if not raw_images_dir.exists():
        raise FileNotFoundError(f"Raw images directory not found: {raw_images_dir}")

    if raw_masks_dir is not None and not raw_masks_dir.exists():
        raise FileNotFoundError(f"Raw masks directory not found: {raw_masks_dir}")

    processed_dir.mkdir(parents=True, exist_ok=True)

    out_dir = build_dataset(
        raw_images_dir=raw_images_dir,
        raw_masks_dir=raw_masks_dir,
        processed_dir=processed_dir,
        train_split=args.train,
        val_split=args.val,
        test_split=args.test,
    )

    print(f"Dataset built at: {out_dir}")
    print(f"Manifest written to: {out_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
