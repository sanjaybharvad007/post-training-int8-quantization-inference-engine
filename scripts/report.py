"""Draw the figures and tables from results/results.json."""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
R = json.loads((ROOT / "results" / "results.json").read_text())
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID, REF = "#191919", "#666666", "#e6e6e6", "#9a9a9a"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True, "axes.titleweight": "bold",
    "axes.titlesize": 11, "axes.titlelocation": "left", "legend.frameon": False, "figure.dpi": 150,
})


def band(ax, xs, stats, color, label, mid="mean", **kw):
    ax.fill_between(xs, [s["min"] for s in stats], [s["max"] for s in stats], color=color, alpha=0.15, lw=0)
    ax.plot(xs, [s[mid] for s in stats], color=color, lw=2, marker="o", ms=5, mec="white", mew=1, label=label, **kw)


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_accuracy():
    a = R["accuracy"]
    bits = sorted({r["bits"] for r in a["rows"]}, reverse=True)
    xs = range(len(bits))
    fig, ax = plt.subplots(figsize=(7.2, 4))
    ax.axhline(a["float"]["mean"], color=REF, lw=1.5, ls=":", label="32-bit float")
    for method, color in (("minmax", BLUE), ("percentile", AQUA), ("mse", YELLOW), ("entropy", ORANGE)):
        st = [next(r["accuracy"] for r in a["rows"] if r["method"] == method and r["bits"] == b) for b in bits]
        ax.plot(xs, [s["mean"] for s in st], color=color, lw=2, marker="o", ms=5, mec="white", mew=1, label=method)
    st = [next(r["accuracy"] for r in a["rows"] if r["method"] == "entropy-naive" and r["bits"] == b) for b in bits]
    band(ax, list(xs), st, INK, "entropy, zeros left in", ls="--")
    ax.set_xticks(list(xs), [str(b) for b in bits])
    ax.set_xlabel("bits for weights and activations")
    ax.set_ylabel("test accuracy, percent")
    ax.set_ylim(0, 102)
    ax.set_title("Accuracy after quantization, by calibration method")
    ax.legend(loc="lower left", ncol=2)
    save(fig, "fig1_accuracy.png")


def fig_granularity():
    rows = sorted(R["granularity"]["rows"], key=lambda r: -r["bits"])
    xs = list(range(len(rows)))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    band(axes[0], xs, [r["per_channel"] for r in rows], BLUE, "one weight scale per output channel")
    band(axes[0], xs, [r["per_layer"] for r in rows], ORANGE, "one weight scale per layer")
    axes[0].set_title("Weight scale granularity")
    band(axes[1], xs, [r["activations_only"] for r in rows], BLUE, "only activations at this width (weights 8-bit)")
    band(axes[1], xs, [r["weights_only"] for r in rows], ORANGE, "only weights at this width (activations 8-bit)")
    axes[1].set_title("Which half is fragile")
    for ax in axes:
        ax.set_xticks(xs, [str(r["bits"]) for r in rows])
        ax.set_xlabel("bits")
        ax.legend(loc="lower left")
    axes[0].set_ylabel("test accuracy, percent")
    axes[0].set_ylim(40, 101)
    save(fig, "fig2_granularity.png")


def fig_sensitivity():
    s = R["sensitivity"]
    rows = s["rows"][1:]
    base = s["rows"][0]["accuracy"]["mean"]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ys = list(range(len(rows)))[::-1]
    vals = [r["accuracy"]["mean"] for r in rows]
    colors = [ORANGE if "weights" in r["part"] else BLUE for r in rows]
    ax.barh(ys, [base - v for v in vals], color=colors, height=0.6)
    for y, v, r in zip(ys, vals, rows):
        ax.text(base - v + 0.15, y, f"{base - v:.1f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(ys, [r["part"] for r in rows])
    ax.set_xlabel(f"accuracy lost when only this part is cut to {s['low_bits']} bits, percentage points")
    ax.set_title("Sensitivity of each part of the network")
    ax.grid(axis="y", visible=False)
    save(fig, "fig3_sensitivity.png")


def fig_speed():
    rows = R["speed"]["rows"]
    xs = list(range(len(rows)))
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for ax, mode in zip(axes, ("plain C", "AVX2", "AVX-512")):
        band(ax, xs, [r[mode]["float_gmacs"] for r in rows], ORANGE, "32-bit float", mid="median")
        band(ax, xs, [r[mode]["int8_gmacs"] for r in rows], BLUE, "8-bit integer", mid="median")
        ax.set_xticks(xs, [str(r["channels"]) for r in rows])
        ax.set_xlabel("channels in and out")
        ax.set_title({"plain C": "Plain C, compiler-vectorized", "AVX2": "AVX2 intrinsics",
                      "AVX-512": "AVX-512 intrinsics (VNNI for integers)"}[mode])
    axes[0].set_ylabel("billion multiply-adds per second, one thread")
    axes[0].legend(loc="upper left")
    save(fig, "fig4_speed.png")


def fig_calibration():
    rows = [r for r in R["calibration_size"]["rows"] if r["bits"] == 4]
    sizes = sorted({r["images"] for r in rows})
    xs = list(range(len(sizes)))
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    for method, color in (("minmax", BLUE), ("percentile", AQUA), ("mse", YELLOW), ("entropy", ORANGE)):
        st = [next(r["accuracy"] for r in rows if r["method"] == method and r["images"] == k) for k in sizes]
        ax.plot(xs, [s["mean"] for s in st], color=color, lw=2, marker="o", ms=5, mec="white", mew=1, label=method)
    ax.set_xticks(xs, [str(k) for k in sizes])
    ax.set_xlabel("calibration images")
    ax.set_ylabel("test accuracy at 4 bits, percent")
    ax.set_ylim(94, 99)
    ax.set_title("Accuracy against calibration set size")
    ax.legend(loc="lower right", ncol=2)
    save(fig, "fig5_calibration_size.png")


def f(s, mid="mean", d=1):
    return f"{s[mid]:.{d}f} ({s['min']:.{d}f}–{s['max']:.{d}f})"


def tables():
    out = ["# Result tables", "", "Generated by `scripts/report.py` from `results/results.json`. "
           "Accuracy cells are mean (lowest–highest) over the seeds; speed cells are median (lowest–highest) over timing passes.", ""]
    a = R["accuracy"]
    bits = sorted({r["bits"] for r in a["rows"]}, reverse=True)
    out += ["## Accuracy by calibration method", "", f"32-bit float: {f(a['float'])} percent.", "",
            "| Method | " + " | ".join(f"{b} bits" for b in bits) + " |", "|---|" + "---:|" * len(bits)]
    for m in ("minmax", "percentile", "mse", "entropy", "entropy-naive"):
        out.append(f"| {m} | " + " | ".join(f(next(r["accuracy"] for r in a["rows"] if r["method"] == m and r["bits"] == b)) for b in bits) + " |")
    g = R["granularity"]
    out += ["", "## Granularity", "", f"Largest / smallest per-channel weight range within a folded conv layer: {f(g['channel_range_ratio'], d=2)}.", "",
            "| Bits | Per channel | Per layer | Weights only | Activations only |", "|---:|---:|---:|---:|---:|"]
    for r in sorted(g["rows"], key=lambda r: -r["bits"]):
        out.append(f"| {r['bits']} | {f(r['per_channel'])} | {f(r['per_layer'])} | {f(r['weights_only'])} | {f(r['activations_only'])} |")
    out += ["", "## Calibration set size", ""]
    sizes = sorted({r["images"] for r in R["calibration_size"]["rows"]})
    for b in (8, 4):
        out += [f"### {b} bits", "", "| Method | " + " | ".join(str(k) for k in sizes) + " |", "|---|" + "---:|" * len(sizes)]
        for m in ("minmax", "percentile", "mse", "entropy"):
            out.append(f"| {m} | " + " | ".join(f"{next(r['accuracy'] for r in R['calibration_size']['rows'] if r['bits'] == b and r['method'] == m and r['images'] == k)['mean']:.1f}" for k in sizes) + " |")
        out.append("")
    s = R["sensitivity"]
    out += [f"## Sensitivity (one part at {s['low_bits']} bits, the rest at 8)", "", "| Part | Accuracy |", "|---|---:|"]
    out += [f"| {r['part']} | {f(r['accuracy'])} |" for r in s["rows"]]
    out += ["", "## Kernel speed (billion multiply-adds per second, one thread)", "",
            "| Channels | Float weights | Int8 weights | Kernel | Float | Int8 | Int8 / float |", "|---:|---:|---:|---|---:|---:|---:|"]
    for r in R["speed"]["rows"]:
        for mode in ("plain C", "AVX2", "AVX-512"):
            v = r[mode]
            out.append(f"| {r['channels']} | {r['float_weight_bytes'] / 1024:.0f} kB | {r['int8_weight_bytes'] / 1024:.0f} kB | {mode} | "
                       f"{f(v['float_gmacs'], 'median')} | {f(v['int8_gmacs'], 'median')} | {f(v['speedup'], 'median', 2)} |")
    out += ["", "## Digit network, time in conv layers per image (microseconds)", "", "| Kernel | Float | Int8 |", "|---|---:|---:|"]
    for mode, v in R["speed"]["network"].items():
        out.append(f"| {mode} | {f(v['float_us_per_image'], 'median')} | {f(v['int8_us_per_image'], 'median')} |")
    out += ["", "## Exactness and size", "", "| Seed | Logits compared | Mismatches (plain C / AVX2 / AVX-512) | Same prediction as float | Float bytes | Int8 bytes |", "|---:|---:|---|---:|---:|---:|"]
    for r in R["exactness"]["rows"]:
        mm = " / ".join(str(v) for v in r["mismatches"].values())
        out.append(f"| {r['seed']} | {r['logits']} | {mm} | {r['same_prediction_as_float_percent']:.1f}% | {r['float_bytes']:,} | {r['int8_bytes']:,} |")
    (ROOT / "results" / "tables.md").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    fig_accuracy(); fig_granularity(); fig_sensitivity(); fig_speed(); fig_calibration(); tables()
    print("wrote 5 figures and tables.md")
