"""The five-page Project 2 brief's VisA reference and calibration split."""
from pathlib import Path

import numpy as np


SEEDS = (0, 1, 2)
SHOTS = (1, 2, 4, 8)
CALIBRATION_COUNT = 20


def split_references(train):
    """Reserve the first 20 filenames and draw nested reference banks."""
    filenames = train.image.map(lambda relative: Path(relative).name)
    if len(train) < CALIBRATION_COUNT + max(SHOTS) or not filenames.is_unique:
        raise ValueError("Each category needs at least 28 distinct normal training filenames")
    ordered = train.loc[filenames.sort_values(kind="stable").index].reset_index(drop=True)
    calibration = ordered.iloc[:CALIBRATION_COUNT]
    pool = ordered.iloc[CALIBRATION_COUNT:]
    banks = {
        seed: pool.iloc[np.random.default_rng(seed).permutation(len(pool))[:max(SHOTS)]]
        for seed in SEEDS
    }
    return calibration, banks
