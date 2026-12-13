"""Run every experiment and write results/results.json.

    python3 scripts/run_experiments.py [--seeds 5] [--only accuracy,speed]
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ptq import calibrate, data, graph, kernels, quantize, zoo  # noqa: E402

BITS = (8, 7, 6, 5, 4, 3)
BEST = 2 if kernels.have_vnni() else 1 if kernels.have_avx2() else 0


def stat(values):
    v = [float(x) for x in values]
    return {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v)), "n": len(v)}


def setup(seed):
    _, (xc, _), (xt, yt) = data.load(seed)
    return zoo.get(seed), xc, xt, yt


def acc_of(layers, xc, xt, yt, method, wbits, abits, per_channel=True):
    ranges = quantize.find_ranges(layers, xc, method, abits)
    m = quantize.convert(layers, ranges, wbits, abits, per_channel)
    return 100 * quantize.accuracy(quantize.forward(m, xt, mode=BEST), yt)


def accuracy(seeds):
    """Test accuracy by calibration method and bit width."""
    runs = [setup(s) for s in seeds]
    out = {"float": stat(100 * quantize.accuracy(graph.forward(l, xt), yt) for l, _, xt, yt in runs), "rows": []}
    for method in calibrate.ALL_METHODS:
        for b in BITS:
            out["rows"].append({"method": method, "bits": b,
                                "accuracy": stat(acc_of(l, xc, xt, yt, method, b, b) for l, xc, xt, yt in runs)})
    return out


def granularity(seeds):
    """One weight scale per output channel against one per layer; and
    weights-only against activations-only quantization."""
    runs = [setup(s) for s in seeds]
    rows = []
    for b in BITS:
        rows.append({
            "bits": b,
            "per_channel": stat(acc_of(l, xc, xt, yt, "mse", b, b, True) for l, xc, xt, yt in runs),
            "per_layer": stat(acc_of(l, xc, xt, yt, "mse", b, b, False) for l, xc, xt, yt in runs),
            "weights_only": stat(acc_of(l, xc, xt, yt, "mse", b, 8) for l, xc, xt, yt in runs),
            "activations_only": stat(acc_of(l, xc, xt, yt, "mse", 8, b) for l, xc, xt, yt in runs),
        })
    # how unequal the channels of a folded layer are
    spread = []
    for l, *_ in runs:
        for layer in l:
            if layer["kind"] == "conv":
                top = np.abs(layer["w"]).reshape(layer["w"].shape[0], -1).max(axis=1)
                spread.append(top.max() / top.min())
    return {"rows": rows, "channel_range_ratio": stat(spread)}


def calibration_size(seeds):
    """Accuracy against the number of calibration images."""
    runs = [setup(s) for s in seeds]
    rows = []
    for b in (8, 4):
        for method in calibrate.METHODS:
            for k in (1, 2, 4, 8, 16, 32, 64, 128, 247):
                rows.append({"bits": b, "method": method, "images": k,
                             "accuracy": stat(acc_of(l, xc[:k], xt, yt, method, b, b) for l, xc, xt, yt in runs)})
    return {"rows": rows}


def sensitivity(seeds, low=3):
    """Drop one part of the network to `low` bits and keep the rest at 8."""
    runs = [setup(s) for s in seeds]
    names_w = ["conv1 weights", "conv2 weights", "conv3 weights", "fc weights"]
    names_a = ["input", "conv1 output", "conv2 output", "conv3 output"]
    rows = [{"part": "nothing (all 8-bit)", "accuracy": stat(acc_of(l, xc, xt, yt, "mse", 8, 8) for l, xc, xt, yt in runs)}]
    for i, name in enumerate(names_w):
        wb = [8] * 4
        wb[i] = low
        rows.append({"part": name, "accuracy": stat(acc_of(l, xc, xt, yt, "mse", wb, 8) for l, xc, xt, yt in runs)})
    for i, name in enumerate(names_a):
        ab = [8] * 4
        ab[i] = low
        rows.append({"part": name, "accuracy": stat(acc_of(l, xc, xt, yt, "mse", 8, ab) for l, xc, xt, yt in runs)})
    return {"low_bits": low, "rows": rows}


def exactness(seeds):
    """Does the C engine agree with the numpy integer reference, bit for bit?"""
    rows = []
    for s in seeds:
        layers, xc, xt, yt = setup(s)
        m = quantize.convert(layers, quantize.find_ranges(layers, xc, "mse", 8), 8, 8)
        ref = quantize.forward(m, xt)
        f = graph.forward(layers, xt)
        rows.append({
            "seed": s,
            "logits": int(ref.size),
            "mismatches": {kernels.MODES[k]: int(np.sum(quantize.forward(m, xt, mode=k) != ref)) for k in (0, 1, 2)},
            "float_c_max_abs_diff": {kernels.MODES[k]: float(np.abs(graph.forward(layers, xt, mode=k) - f).max()) for k in (0, 1, 2)},
            "same_prediction_as_float_percent": 100 * float(np.mean(ref.argmax(1) == f.argmax(1))),
            "float_bytes": quantize.size_bytes(layers),
            "int8_bytes": quantize.size_bytes(m["layers"]),
        })
    return {"rows": rows}


def best_time(fn, repeats=5):
    best = np.inf
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t)
    return best


def spread(values):
    v = [float(x) for x in values]
    return {"median": float(np.median(v)), "min": float(np.min(v)), "max": float(np.max(v)), "n": len(v)}


def speed(seeds, rounds=7):
    """Single-thread throughput of the float and integer conv kernels.

    The machine is shared, so every configuration is timed in `rounds`
    separate passes over the whole table (best of 5 calls each time) and
    the median and range over passes are kept.
    """
    rng = np.random.default_rng(0)
    cases = []
    for c in (16, 32, 64, 128, 256):
        h = 16
        n = max(1, 2048 // c)
        xf = rng.random((n, h, h, c), dtype=np.float32)
        wf = rng.standard_normal((c, 3, 3, c)).astype(np.float32)
        xq = rng.integers(0, 256, (n, h, h, c), dtype=np.uint8)
        wq = rng.integers(-127, 128, (c, 3, 3, c)).astype(np.int8)
        mult, shift = quantize.multiplier(np.full(c, 1e-3))
        al = kernels.aligned
        cases.append((c, n * h * h * c * 9 * c, al(xf), al(wf), np.zeros(c, np.float32), al(xq), al(wq), np.zeros(c, np.int32), mult, shift))
    # the digit network itself: time spent in its three conv layers
    layers, xc, xt, _ = setup(seeds[0])
    m = quantize.convert(layers, quantize.find_ranges(layers, xc, "mse", 8), 8, 8)
    fin, qin, x, xq = [], [], xt, quantize.quantize_input(m, xt)
    for lf, lq in zip(layers, m["layers"]):
        if lf["kind"] == "conv":
            fin.append((kernels.aligned(x), dict(lf, w=kernels.aligned(lf["w"]))))
            qin.append((kernels.aligned(xq), dict(lq, w=kernels.aligned(lq["w"]))))
            x = kernels.conv_f32(x, lf["w"], lf["b"], 0)
            xq = kernels.conv_q(xq, lq["w"], lq["b"], lq["mult"], lq["shift"], lq["qmax"], 0)
        elif lf["kind"] == "pool":
            x, xq = graph.pool(x), graph.pool(xq)

    table = {(c, mode, kind): [] for c, *_ in cases for mode in (0, 1, 2) for kind in "fq"}
    net = {(mode, kind): [] for mode in (0, 1, 2) for kind in "fq"}
    for _ in range(rounds):
        for c, macs, xf, wf, bf, xq_, wq, bq, mult, shift in cases:
            for mode in (0, 1, 2):
                table[c, mode, "f"].append(macs / best_time(lambda: kernels.conv_f32(xf, wf, bf, mode)) / 1e9)
                table[c, mode, "q"].append(macs / best_time(lambda: kernels.conv_q(xq_, wq, bq, mult, shift, 255, mode)) / 1e9)
        for mode in (0, 1, 2):
            tf = sum(best_time(lambda: kernels.conv_f32(a, l["w"], l["b"], mode)) for a, l in fin)
            tq = sum(best_time(lambda: kernels.conv_q(a, l["w"], l["b"], l["mult"], l["shift"], l["qmax"], mode)) for a, l in qin)
            net[mode, "f"].append(1e6 * tf / len(xt))
            net[mode, "q"].append(1e6 * tq / len(xt))
    rows = []
    for c, macs, *_ in cases:
        row = {"channels": c, "macs": macs, "float_weight_bytes": 4 * 9 * c * c, "int8_weight_bytes": 9 * c * c}
        for mode in (0, 1, 2):
            row[kernels.MODES[mode]] = {"float_gmacs": spread(table[c, mode, "f"]), "int8_gmacs": spread(table[c, mode, "q"]),
                                        "speedup": spread(q / f for q, f in zip(table[c, mode, "q"], table[c, mode, "f"]))}
        rows.append(row)
    network = {kernels.MODES[mode]: {"float_us_per_image": spread(net[mode, "f"]), "int8_us_per_image": spread(net[mode, "q"])}
               for mode in (0, 1, 2)}
    return {"rows": rows, "network": network, "avx2": kernels.have_avx2(), "avx512_vnni": kernels.have_vnni()}


EXPERIMENTS = {"accuracy": accuracy, "granularity": granularity, "calibration_size": calibration_size,
               "sensitivity": sensitivity, "exactness": exactness, "speed": speed}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--only", default="")
    ap.add_argument("--out", default=str(ROOT / "results" / "results.json"))
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    results = json.loads(out.read_text()) if out.exists() and args.only else {}
    seeds = list(range(1, args.seeds + 1))
    for name, fn in EXPERIMENTS.items():
        if args.only and name not in args.only.split(","):
            continue
        t = time.time()
        results[name] = fn(seeds)
        print(f"{name}: {time.time() - t:.1f}s", flush=True)
    results["seeds"] = seeds
    out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
