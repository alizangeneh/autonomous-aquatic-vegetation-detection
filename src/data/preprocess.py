from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class PreprocessConfig:
    target_size: Tuple[int, int] = (512, 512)  # (H, W)
    normalize: bool = True
    normalize_mode: str = "0_1"  # "0_1" | "standard"
    keep_aspect_ratio: bool = True


def _read_image(path: Path) -> np.ndarray:
    """
    Reads an image as a numpy array (H, W, C), dtype=uint8.
    Uses Pillow to avoid heavy deps.
    """
    from PIL import Image  # noqa: WPS433

    img = Image.open(path).convert("RGB")
    return np.array(img, dtype=np.uint8)


def _read_mask(path: Path) -> np.ndarray:
    """
    Reads a mask as a numpy array (H, W), dtype=uint8.
    """
    from PIL import Image  # noqa: WPS433

    m = Image.open(path).convert("L")
    return np.array(m, dtype=np.uint8)


def _resize_with_padding(arr: np.ndarray, target_h: int, target_w: int, is_mask: bool) -> np.ndarray:
    """
    Resize while keeping aspect ratio by padding.
    """
    from PIL import Image  # noqa: WPS433

    if arr.ndim == 2:
        pil = Image.fromarray(arr)
    else:
        pil = Image.fromarray(arr)

    src_w, src_h = pil.size
    scale = min(target_w / src_w, target_h / src_h)
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))

    resample = Image.NEAREST if is_mask else Image.BILINEAR
    pil_resized = pil.resize((new_w, new_h), resample=resample)

    if arr.ndim == 2:
        canvas = Image.new("L", (target_w, target_h), color=0)
    else:
        canvas = Image.new("RGB", (target_w, target_h), color=(0, 0, 0))

    left = (target_w - new_w) // 2
    top = (target_h - new_h) // 2
    canvas.paste(pil_resized, (left, top))
    return np.array(canvas)


def _resize_simple(arr: np.ndarray, target_h: int, target_w: int, is_mask: bool) -> np.ndarray:
    from PIL import Image  # noqa: WPS433

    if arr.ndim == 2:
        pil = Image.fromarray(arr)
    else:
        pil = Image.fromarray(arr)

    resample = Image.NEAREST if is_mask else Image.BILINEAR
    out = pil.resize((target_w, target_h), resample=resample)
    return np.array(out)


def _normalize(img: np.ndarray, mode: str) -> np.ndarray:
    x = img.astype(np.float32)
    if mode == "0_1":
        return x / 255.0
    if mode == "standard":
        # Standardize per-image
        mean = x.mean(axis=(0, 1), keepdims=True)
        std = x.std(axis=(0, 1), keepdims=True) + 1e-6
        return (x - mean) / std
    raise ValueError(f"Unknown normalize_mode: {mode}")


def preprocess_sample(
    image_path: Path,
    mask_path: Optional[Path],
    out_image_path: Path,
    out_mask_path: Optional[Path],
    cfg: PreprocessConfig,
) -> None:
    img = _read_image(image_path)

    if cfg.keep_aspect_ratio:
        img_out = _resize_with_padding(img, cfg.target_size[0], cfg.target_size[1], is_mask=False)
    else:
        img_out = _resize_simple(img, cfg.target_size[0], cfg.target_size[1], is_mask=False)

    if cfg.normalize:
        img_out = _normalize(img_out, cfg.normalize_mode)

    # Save image
    out_image_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_image_path.with_suffix(".npy"), img_out)

    if mask_path is not None and out_mask_path is not None:
        mask = _read_mask(mask_path)
        if cfg.keep_aspect_ratio:
            mask_out = _resize_with_padding(mask, cfg.target_size[0], cfg.target_size[1], is_mask=True)
        else:
            mask_out = _resize_simple(mask, cfg.target_size[0], cfg.target_size[1], is_mask=True)

        # Binarize if it looks like a binary mask but has grayscale noise
        if mask_out.max() <= 255:
            mask_out = (mask_out > 127).astype(np.uint8)

        out_mask_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(out_mask_path.with_suffix(".npy"), mask_out)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Preprocess images/masks into .npy tensors under data/interim.")
    p.add_argument("--in-images", type=str, required=True, help="Input images directory (e.g., data/processed/train/images).")
    p.add_argument("--in-masks", type=str, default="", help="Input masks directory (optional).")
    p.add_argument("--out", type=str, default="data/interim", help="Output directory.")
    p.add_argument("--height", type=int, default=512, help="Target height.")
    p.add_argument("--width", type=int, default=512, help="Target width.")
    p.add_argument("--normalize", action="store_true", help="Normalize images.")
    p.add_argument("--normalize-mode", type=str, default="0_1", help="0_1 or standard.")
    p.add_argument("--no-keep-aspect", action="store_true", help="Disable aspect ratio padding, use direct resize.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = PreprocessConfig(
        target_size=(args.height, args.width),
        normalize=bool(args.normalize),
        normalize_mode=args.normalize_mode,
        keep_aspect_ratio=not bool(args.no_keep_aspect),
    )

    in_images_dir = Path(args.in_images).expanduser().resolve()
    in_masks_dir = Path(args.in_masks).expanduser().resolve() if args.in_masks.strip() else None
    out_dir = Path(args.out).expanduser().resolve()

    if not in_images_dir.exists():
        raise FileNotFoundError(f"Input images directory not found: {in_images_dir}")

    # Output layout:
    # out/<split>/images/*.npy and out/<split>/masks/*.npy if masks exist
    # We infer split name from the path: .../processed/<split>/images
    try:
        split = in_images_dir.parts[-2]
    except Exception as exc:
        raise ValueError("Could not infer split name from input path.") from exc

    out_images_dir = out_dir / split / "images"
    out_masks_dir = out_dir / split / "masks" if in_masks_dir is not None else None

    image_paths = sorted([p for p in in_images_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}])

    if in_masks_dir is not None and not in_masks_dir.exists():
        raise FileNotFoundError(f"Input masks directory not found: {in_masks_dir}")

    mask_by_key = {}
    if in_masks_dir is not None:
        for m in in_masks_dir.rglob("*"):
            if m.is_file() and m.suffix.lower() in {".png", ".tif", ".tiff"}:
                key = m.stem.replace("_mask", "")
                mask_by_key[key] = m

    for img_path in image_paths:
        key = img_path.stem.replace("_rgb", "").replace("_image", "")
        mask_path = mask_by_key.get(key) if in_masks_dir is not None else None

        out_img_path = out_images_dir / img_path.with_suffix(".npy").name
        out_mask_path = (out_masks_dir / (mask_path.with_suffix(".npy").name if mask_path else (key + "_mask.npy"))) if out_masks_dir is not None else None

        preprocess_sample(
            image_path=img_path,
            mask_path=mask_path,
            out_image_path=out_img_path,
            out_mask_path=out_mask_path,
            cfg=cfg,
        )

    print(f"Preprocessing complete. Output written under: {out_dir}")


if __name__ == "__main__":
    main()
