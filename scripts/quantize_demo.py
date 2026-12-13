"""Quantize one trained network and print what happened.

    python3 scripts/quantize_demo.py --seed 1 --bits 8 --method mse
"""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from ptq import calibrate, data, graph, kernels, quantize, zoo  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--bits", type=int, default=8)
ap.add_argument("--method", default="mse", choices=calibrate.ALL_METHODS)
ap.add_argument("--per-layer", action="store_true", help="one weight scale per layer, not per channel")
args = ap.parse_args()

_, (x_calib, _), (x_test, y_test) = data.load(args.seed)
layers = zoo.get(args.seed)
ranges = quantize.find_ranges(layers, x_calib, args.method, args.bits)
model = quantize.convert(layers, ranges, args.bits, args.bits, not args.per_layer)
mode = 2 if kernels.have_vnni() else 1 if kernels.have_avx2() else 0
f = graph.forward(layers, x_test, mode=mode)
q = quantize.forward(model, x_test, mode=mode)

print(f"kernel:              {kernels.MODES[mode]}")
print(f"clipping thresholds: {[round(float(r), 3) for r in ranges]}")
print(f"float accuracy:      {100 * quantize.accuracy(f, y_test):.1f}%")
print(f"{args.bits}-bit accuracy:      {100 * quantize.accuracy(q, y_test):.1f}%")
print(f"same prediction:     {100 * (f.argmax(1) == q.argmax(1)).mean():.1f}% of {len(y_test)} images")
print(f"parameter bytes:     {quantize.size_bytes(layers):,} -> {quantize.size_bytes(model['layers']):,}")
