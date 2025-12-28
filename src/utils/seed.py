from __future__ import annotations

from typing import Optional

import numpy as np


def seed_everything(seed: int, deterministic: bool = False) -> None:
    """
    Set random seeds for reproducibility.

    - Always seeds numpy.
    - Seeds PyTorch if available.
    - Optionally enables deterministic behavior in cuDNN (may reduce performance).

    Args:
        seed: Random seed value.
        deterministic: If True, makes some PyTorch ops deterministic when possible.
    """
    np.random.seed(seed)

    try:
        import torch  # type: ignore
    except Exception:
        return

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        try:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        except Exception:
            # Safe fallback: if backend flags not available
            pass
