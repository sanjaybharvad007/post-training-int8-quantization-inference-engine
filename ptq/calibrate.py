"""Choose the clipping threshold of an activation tensor from sample data.

Every activation here is non-negative (the input is in [0, 1]; everything
else follows a ReLU), so a quantizer is one number T: values are mapped to
integers 0..levels-1 with step T / (levels - 1) and anything above T is
clipped. A small T wastes nothing on rare large values but clips them; a
large T keeps them and makes every step coarser. The four methods differ in
how they settle that trade.
"""
import numpy as np

METHODS = ("minmax", "percentile", "mse", "entropy")
ALL_METHODS = METHODS + ("entropy-naive",)


def minmax(x, levels):
    return float(x.max())


def percentile(x, levels, q=99.9):
    return float(np.percentile(x, q))


def quantize_error(x, t, levels):
    step = t / (levels - 1)
    return float(np.mean((np.clip(np.round(x / step), 0, levels - 1) * step - x) ** 2))


def mse(x, levels, candidates=80):
    """The threshold with the smallest mean squared quantization error."""
    top = float(x.max())
    best, best_t = np.inf, top
    for f in np.linspace(0.05, 1.0, candidates):
        e = quantize_error(x, f * top, levels)
        if e < best:
            best, best_t = e, f * top
    return best_t


def entropy(x, levels, bins=2048, keep_zeros=False):
    """The threshold whose quantized histogram loses the least information.

    This is the method TensorRT's entropy calibrator made standard. Build a
    fine histogram. For each candidate threshold, P is the histogram up to
    it with everything beyond folded into the last bin (what clipping does),
    and Q is the same range merged down to `levels` bins and spread back out
    (what quantizing does). Keep the threshold with the smallest KL(P || Q).

    Exact zeros are left out of the histogram. After a ReLU about half of
    all values are exactly zero, and zero is represented exactly whatever
    the threshold. Left in, that spike is smeared over its neighbours by
    every candidate that merges bins, which makes all of them look terrible
    and pushes the choice to a very small threshold. `keep_zeros=True`
    restores that behaviour; it is the "entropy-naive" method in the
    experiments.
    """
    if not keep_zeros:
        x = x[x > 0]
        if x.size == 0:
            return 1.0
    top = float(x.max())
    if top <= 0:
        return 1.0
    hist = np.histogram(x, bins=bins, range=(0, top))[0].astype(np.float64)
    best, best_i = np.inf, bins
    for i in range(levels, bins + 1, max(1, bins // 256)):
        p = hist[:i].copy()
        p[-1] += hist[i:].sum()
        ref = hist[:i]
        edges = (np.arange(levels) * i) // levels
        sums = np.add.reduceat(ref, edges)
        counts = np.add.reduceat((ref > 0).astype(np.float64), edges)
        width = np.diff(np.append(edges, i))
        per = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
        q = np.repeat(per, width) * (ref > 0)
        p, q = p / p.sum(), q / max(q.sum(), 1e-12)
        m = p > 0
        kl = float(np.sum(p[m] * np.log(p[m] / np.maximum(q[m], 1e-12))))
        if kl < best:
            best, best_i = kl, i
    return best_i * top / bins


_F = {"minmax": minmax, "percentile": percentile, "mse": mse, "entropy": entropy,
      "entropy-naive": lambda x, levels: entropy(x, levels, keep_zeros=True)}


def threshold(x, levels, method):
    x = np.asarray(x, np.float64).ravel()
    t = _F[method](x, levels)
    return max(t, 1e-8)
