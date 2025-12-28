from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class OpticalAttenuationConfig:
    """
    Configuration for underwater optical attenuation.
    """
    attenuation_coeff: float = 0.1   # Beer-Lambert coefficient
    depth_range: Tuple[float, float] = (0.1, 2.0)  # meters


def apply_beer_lambert(
    image: np.ndarray,
    cfg: OpticalAttenuationConfig,
    rng: np.random.RandomState,
) -> np.ndarray:
    """
    Apply Beer–Lambert attenuation to an RGB image.

    image:
      - shape (H, W, C)
      - dtype uint8 or float
    """
    x = image.astype(np.float32)

    if x.max() > 1.5:
        x = x / 255.0

    h, w, _ = x.shape

    # Random depth map per sample (simulates uneven plant depth)
    depth = rng.uniform(cfg.depth_range[0], cfg.depth_range[1], size=(h, w)).astype(np.float32)

    # Attenuation factor
    attenuation = np.exp(-cfg.attenuation_coeff * depth)

    # Apply equally to all channels (simple model)
    x = x * attenuation[..., None]

    return np.clip(x, 0.0, 1.0)
