"""Convert a float layer list to integers and run it with integers only.

Scheme (the common one for convolutional networks):

  activations  unsigned, zero maps to zero, scale s_a = T / (2^bits - 1)
  weights      signed and symmetric, scale s_w = max|w| / (2^(bits-1) - 1),
               one scale per output channel or one for the whole layer
  bias         32-bit, scale s_in * s_w
  conv         acc = sum(x_q * w_q) + b_q          (exact, 32-bit)
               y_q = clamp(round(acc * s_in * s_w / s_out), 0, 2^bits - 1)

The real multiplier s_in*s_w/s_out is applied as an integer multiply and a
right shift, so inference uses no floating point after the input is
quantized. Logits come out as 32-bit integers; only their order matters.
"""
import numpy as np

from . import calibrate, graph, kernels

N_TENSORS = 4  # input and the three conv outputs
N_WEIGHTED = 4  # three convs and the fc


def _as_list(v, n):
    return list(v) if isinstance(v, (list, tuple)) else [v] * n


def find_ranges(layers, x_calib, method, abits=8):
    """Clipping threshold for each quantized tensor, from calibration images."""
    abits = _as_list(abits, N_TENSORS)
    acts = graph.forward(layers, x_calib, collect=True)
    return [calibrate.threshold(a, 2 ** b, method) for a, b in zip(acts, abits)]


def multiplier(m):
    """m > 0 as (mult, shift) with m ~= mult / 2^shift and mult < 2^31."""
    mant, exp = np.frexp(np.asarray(m, np.float64))
    mult = np.round(mant * (1 << 31)).astype(np.int64)
    shift = 31 - exp.astype(np.int64)
    over = mult == (1 << 31)
    mult[over] //= 2
    shift[over] -= 1
    if np.any(shift < 1) or np.any(shift > 62):
        raise ValueError("multiplier out of range")
    return mult.astype(np.int32), shift.astype(np.int32)


def quantize_weights(w, bits, per_channel):
    """Symmetric signed weights. Returns integers and the scale per channel."""
    lim = 2 ** (bits - 1) - 1
    flat = np.abs(w.reshape(w.shape[0], -1))
    top = flat.max(axis=1) if per_channel else np.full(w.shape[0], flat.max())
    scale = np.maximum(top, 1e-12) / lim
    wq = np.clip(np.round(w / scale.reshape(-1, *[1] * (w.ndim - 1))), -lim, lim)
    return wq.astype(np.int8), scale


def convert(layers, ranges, wbits=8, abits=8, per_channel=True):
    """Build the integer model. wbits and abits may be per layer / per tensor.

    The last layer always uses one weight scale: its outputs are compared
    with each other, so they must share a scale.
    """
    wbits, abits = _as_list(wbits, N_WEIGHTED), _as_list(abits, N_TENSORS)
    qmax = [2 ** b - 1 for b in abits]
    scales = [t / q for t, q in zip(ranges, qmax)]
    out, t, k = [], 0, 0
    for layer in layers:
        kind = layer["kind"]
        if kind == "conv":
            wq, sw = quantize_weights(layer["w"], wbits[k], per_channel)
            s_in, s_out = scales[t], scales[t + 1]
            bq = np.clip(np.round(layer["b"] / (s_in * sw)), -2 ** 31, 2 ** 31 - 1).astype(np.int32)
            mult, shift = multiplier(s_in * sw / s_out)
            out.append({"kind": "conv", "w": wq, "b": bq, "mult": mult, "shift": shift, "qmax": qmax[t + 1]})
            t, k = t + 1, k + 1
        elif kind == "fc":
            wq, sw = quantize_weights(layer["w"], wbits[k], False)
            bq = np.round(layer["b"] / (scales[t] * sw)).astype(np.int64)
            out.append({"kind": "fc", "w": wq, "b": bq})
        else:
            out.append({"kind": kind})
    return {"layers": out, "in_scale": scales[0], "in_qmax": qmax[0]}


def quantize_input(model, x):
    return np.clip(np.round(x / model["in_scale"]), 0, model["in_qmax"]).astype(np.uint8)


def requantize(acc, mult, shift, qmax):
    v = (acc.astype(np.int64) * mult.astype(np.int64) + (np.int64(1) << (shift.astype(np.int64) - 1))) >> shift.astype(np.int64)
    return np.clip(v, 0, qmax).astype(np.uint8)


def forward(model, x, mode=None):
    """Integer inference. mode None is the numpy reference; 0/1/2 use C."""
    x = quantize_input(model, x)
    for layer in model["layers"]:
        kind = layer["kind"]
        if kind == "conv":
            if mode is None:
                acc = graph.conv_ref(x.astype(np.int64), layer["w"].astype(np.int64)) + layer["b"]
                x = requantize(acc, layer["mult"], layer["shift"], layer["qmax"])
            else:
                x = kernels.conv_q(x, layer["w"], layer["b"], layer["mult"], layer["shift"], layer["qmax"], mode)
        elif kind == "pool":
            x = graph.pool(x)
        elif kind == "gap":
            hw = x.shape[1] * x.shape[2]
            x = ((x.astype(np.int64).sum(axis=(1, 2)) + hw // 2) // hw).astype(np.uint8)
        else:
            x = x.astype(np.int64) @ layer["w"].astype(np.int64).T + layer["b"]
    return x


def size_bytes(layers):
    """Bytes of parameters: weights at their stored width, bias at 4 bytes."""
    total = 0
    for layer in layers:
        if "w" in layer:
            total += layer["w"].size * layer["w"].dtype.itemsize + layer["b"].size * 4
            if "mult" in layer:
                total += layer["mult"].size * 4 + layer["shift"].size
    return total


def accuracy(logits, y):
    return float(np.mean(np.argmax(logits, axis=1) == y))
