"""Turn the trained network into a flat list of layers and run it in float.

Folding: at inference a batch-norm layer is a fixed scale and shift per
channel, so it can be multiplied into the convolution before it:

    w' = w * gamma / sqrt(var + eps)        b' = beta - mean * gamma / sqrt(var + eps)

After folding, the network is conv -> conv -> pool -> conv -> average -> fc,
with a ReLU inside each conv.
"""
import numpy as np

from . import kernels


def fold(net):
    """Return the layer list with every batch norm folded into its conv.

    Conv weights are stored as [oc, 3, 3, ic] to match the C kernels.
    """
    layers = []
    for i in (1, 2, 3):
        conv, bn = getattr(net, f"conv{i}"), getattr(net, f"bn{i}")
        w = conv.weight.detach().numpy().astype(np.float64)  # [oc, ic, 3, 3]
        g = bn.weight.detach().numpy() / np.sqrt(bn.running_var.numpy() + bn.eps)
        b = bn.bias.detach().numpy() - bn.running_mean.numpy() * g
        w = (w * g[:, None, None, None]).transpose(0, 2, 3, 1)
        layers.append({"kind": "conv", "w": np.ascontiguousarray(w, np.float32), "b": b.astype(np.float32)})
        if i == 2:
            layers.append({"kind": "pool"})
    layers.append({"kind": "gap"})
    layers.append({"kind": "fc", "w": net.fc.weight.detach().numpy().astype(np.float32),
                   "b": net.fc.bias.detach().numpy().astype(np.float32)})
    return layers


def conv_ref(x, w):
    """Reference 3x3 convolution in numpy, exact for integers. x: [n,h,w,ic]."""
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
    win = np.lib.stride_tricks.sliding_window_view(xp, (3, 3), axis=(1, 2))  # [n,h,w,ic,3,3]
    return np.einsum("nhwcij,oijc->nhwo", win, w, optimize=True)


def pool(x):
    n, h, w, c = x.shape
    return x.reshape(n, h // 2, 2, w // 2, 2, c).max(axis=(2, 4))


def forward(layers, x, mode=None, collect=False):
    """Float inference. Returns logits, or with `collect` the tensors that
    get a quantizer: the input and the output of each conv.

    mode None uses numpy; 0, 1 or 2 use the C kernel in that mode.
    """
    seen = [x]
    for layer in layers:
        k = layer["kind"]
        if k == "conv":
            if mode is None:
                x = np.maximum(conv_ref(x, layer["w"]) + layer["b"], 0).astype(np.float32)
            else:
                x = kernels.conv_f32(x, layer["w"], layer["b"], mode)
            seen.append(x)
        elif k == "pool":
            x = pool(x)
        elif k == "gap":
            x = x.mean(axis=(1, 2))
        else:
            x = x @ layer["w"].T + layer["b"]
    return seen if collect else x
