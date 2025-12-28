from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .optical_model import OpticalAttenuationConfig, apply_beer_lambert


@dataclass(frozen=True)
class WaterNoiseConfig:
    """
    Configuration for aquatic surface and water-column noise.
    """
    turbidity_strength: float = 0.3        # 0 (clear) → 1 (very turbid)
    glint_probability: float = 0.3
    glint_intensity: Tuple[float, float] = (0.3, 0.9)
    wave_blur_kernel: int = 5              # odd integer
    apply_attenuation: bool = True


def _box_blur(img: np.ndarray, k: int) -> np.ndarray:
    """
    Simple box blur (no external deps).
    """
    if k < 3 or k % 2 == 0:
        return img

    pad = k // 2
    h, w, c = img.shape
    padded = np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    out = np.zeros_like(img)

    for i in range(h):
        for j in range(w):
            out[i, j] = padded[i:i + k, j:j + k].mean(axis=(0, 1))

    return out


def _apply_glint(
    img: np.ndarray,
    probability: float,
    intensity_range: Tuple[float, float],
    rng: np.random.RandomState,
) -> np.ndarray:
    """
    Simulate sun glint as sparse bright artifacts.
    """
    mask = rng.rand(*img.shape[:2]) < probability
    intensity = rng.uniform(intensity_range[0], intensity_range[1])
    glint = np.zeros_like(img)
    glint[mask] = intensity
    return np.clip(img + glint, 0.0, 1.0)


def _apply_turbidity(
    img: np.ndarray,
    strength: float,
    rng: np.random.RandomState,
) -> np.ndarray:
    """
    Simulate turbidity via blur + low-amplitude noise.
    """
    # Blur strength proportional to turbidity
    k = int(3 + strength * 6)
    if k % 2 == 0:
        k += 1

    out = _box_blur(img, k)

    noise = rng.normal(0.0, 0.02 + 0.05 * strength, size=out.shape).astype(np.float32)
    return np.clip(out + noise, 0.0, 1.0)


def apply_water_noise(
    image: np.ndarray,
    noise_cfg: WaterNoiseConfig,
    rng: np.random.RandomState,
    attenuation_cfg: OpticalAttenuationConfig | None = None,
) -> np.ndarray:
    """
    Apply a sequence of aquatic noise effects to an RGB image.

    Order:
      1) Optical attenuation (optional)
      2) Turbidity
      3) Wave-induced blur
      4) Sun glint
    """
    x = image.astype(np.float32)
    if x.max() > 1.5:
        x = x / 255.0

    if noise_cfg.apply_attenuation and attenuation_cfg is not None:
        x = apply_beer_lambert(x, attenuation_cfg, rng)

    x = _apply_turbidity(x, noise_cfg.turbidity_strength, rng)

    x = _box_blur(x, noise_cfg.wave_blur_kernel)

    x = _apply_glint(
        x,
        probability=noise_cfg.glint_probability,
        intensity_range=noise_cfg.glint_intensity,
        rng=rng,
    )

    return np.clip(x, 0.0, 1.0)
