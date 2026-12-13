"""The 8x8 handwritten digits that ship with scikit-learn (1,797 images)."""
import numpy as np
from sklearn.datasets import load_digits

N_TRAIN, N_CALIB, N_TEST = 1100, 247, 450


def load(seed):
    """Shuffle with `seed` and split into train, calibration and test.

    Images are [n, 8, 8, 1] floats in [0, 1]. The calibration images are
    never used for training or for testing.
    """
    d = load_digits()
    x = (d.images / 16.0).astype(np.float32)[..., None]
    y = d.target.astype(np.int64)
    order = np.random.default_rng(seed).permutation(len(x))
    x, y = x[order], y[order]
    a, b = N_TRAIN, N_TRAIN + N_CALIB
    return (x[:a], y[:a]), (x[a:b], y[a:b]), (x[b:], y[b:])
