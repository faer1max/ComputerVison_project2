"""Image-level readouts on a fixed patch-distance grid.

These functions only aggregate values already present in a grid. They do not
change patch scores, reference banks, or pixel maps.
"""
from __future__ import annotations

import math

import numpy as np


def _as_grid(values: np.ndarray) -> np.ndarray:
    grid = np.asarray(values, dtype=np.float64)
    if grid.ndim != 2 or grid.size == 0:
        raise ValueError("Expected a non-empty two-dimensional patch grid")
    if not np.isfinite(grid).all():
        raise ValueError("Patch grid must be finite")
    return grid


def tail_mean(grid: np.ndarray, fraction: float, power: int = 1,
              rounding: str = "floor") -> float:
    """Mean of the largest ``fraction`` of all grid values.

    ``power=2`` squares every distance before selecting the tail. The tail
    count follows AnomalyDINO's ``int`` truncation by default; ``ceil`` matches
    the D8 native top-0.3% readout applied to a 448x448 map.
    """
    grid = _as_grid(grid)
    if not 0 < fraction <= 1:
        raise ValueError("fraction must lie in (0, 1]")
    if power not in (1, 2):
        raise ValueError("power must be one or two")
    if rounding not in ("floor", "ceil"):
        raise ValueError("rounding must be 'floor' or 'ceil'")
    values = np.square(grid) if power == 2 else grid
    scaled = values.size * fraction
    count = int(math.ceil(scaled)) if rounding == "ceil" else int(scaled)
    count = max(1, count)
    return float(np.partition(values.reshape(-1), -count)[-count:].mean())


def local_2x2_score(grid: np.ndarray) -> float:
    """Maximum mean of a contiguous 2x2 window on the raw patch grid."""
    grid = _as_grid(grid)
    if min(grid.shape) < 2:
        raise ValueError("The 2x2 readout requires at least two rows and columns")
    windows = (grid[:-1, :-1] + grid[1:, :-1]
               + grid[:-1, 1:] + grid[1:, 1:]) / 4.0
    return float(windows.max())


def top_fraction_on_448_map(grid: np.ndarray, fraction: float, power: int = 1,
                            size: int = 448, sigma: float = 4.0) -> float:
    """AnomalyDINO map readout: transform, resize, smooth, mean of top tail.

    The interpolation and Gaussian smoothing reproduce AnomalyDINO's
    ``dists2map``. With ``power=2`` and ``fraction=0.003`` this is the D8 native
    image readout applied to a 448x448 map. The count uses ``ceil``, matching
    that readout's ``ceil(448 * 448 * 0.003) == 603`` pixels.
    """
    import cv2
    from scipy.ndimage import gaussian_filter

    grid = _as_grid(grid)
    if power not in (1, 2):
        raise ValueError("power must be one or two")
    if not 0 < fraction <= 1:
        raise ValueError("fraction must lie in (0, 1]")
    if size < 1 or sigma < 0:
        raise ValueError("Size and sigma must be non-negative")
    values = np.square(grid) if power == 2 else grid
    resized = cv2.resize(values, (size, size), interpolation=cv2.INTER_LINEAR)
    smoothed = gaussian_filter(resized, sigma=sigma)
    count = max(1, int(math.ceil(smoothed.size * fraction)))
    return float(np.partition(smoothed.reshape(-1), -count)[-count:].mean())
