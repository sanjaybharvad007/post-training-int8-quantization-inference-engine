"""Train the networks once and keep their folded weights on disk."""
import pathlib
import numpy as np

from . import data, graph, model

DIR = pathlib.Path(__file__).resolve().parent.parent / "results" / "models"


def save(layers, path):
    arrays = {}
    for i, layer in enumerate(layers):
        arrays[f"{i}_kind"] = np.array(layer["kind"])
        if "w" in layer:
            arrays[f"{i}_w"], arrays[f"{i}_b"] = layer["w"], layer["b"]
    np.savez(path, **arrays)


def load(path):
    z = np.load(path)
    layers, i = [], 0
    while f"{i}_kind" in z:
        layer = {"kind": str(z[f"{i}_kind"])}
        if f"{i}_w" in z:
            layer["w"], layer["b"] = z[f"{i}_w"], z[f"{i}_b"]
        layers.append(layer)
        i += 1
    return layers


def get(seed, retrain=False):
    """Folded float layers for `seed`, training the network if not cached."""
    path = DIR / f"seed{seed}.npz"
    if path.exists() and not retrain:
        return load(path)
    (xtr, ytr), _, _ = data.load(seed)
    layers = graph.fold(model.train(xtr, ytr, seed))
    DIR.mkdir(parents=True, exist_ok=True)
    save(layers, path)
    return layers
