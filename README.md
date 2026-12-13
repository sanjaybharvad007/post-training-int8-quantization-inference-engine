# Post-Training INT8 Quantization and Inference Engine

**A small TensorRT-style pipeline built from scratch: fold batch norm, calibrate, convert a trained network to 8-bit integers, and run it with hand-vectorized C kernels (AVX2 and AVX-512 VNNI) that are bit-exact against a reference. Then measure what quantization costs in accuracy and what it buys in speed.**

Running a neural network in 8-bit integers instead of 32-bit floats is how inference engines such as NVIDIA TensorRT make models smaller and faster. The idea is simple and the details decide whether it works: where to clip each tensor, how many scales the weights get, how to rescale without floating point, and whether the integer kernel is really faster than a fair float one. This repository implements each of those pieces and tests them.

There is no GPU here. The kernels are CPU SIMD, written in C, and every number below was measured on a two-core cloud machine. The quantization pipeline is the same one a GPU engine uses; the kernels are not CUDA.

![Kernel speed, float against 8-bit integer](results/figures/fig4_speed.png)

| Question | Measured answer |
|---|---|
| Does 8-bit inference keep the accuracy? | Yes: 98.5% against 98.5% in float, with 4 times fewer parameter bytes. |
| Is the C engine correct? | It matches an exact integer reference on all 22,500 logits tested, in all three kernel versions. |
| Is 8-bit arithmetic faster than float? | With equally hand-vectorized kernels, not on AVX2 (0.8–1.1×), and by 1.3–2.5× with AVX-512 VNNI once layers have 32 or more channels. |
| Then where does the big speedup come from? | Memory. Once float weights no longer fit in the L2 cache and 8-bit weights still do, the integer kernel is 7× faster. |
| What is the worst mistake available? | Entropy calibration with ReLU zeros left in the histogram: 73% accuracy at 8 bits instead of 98.4%. |
| What matters once bits get scarce? | One weight scale per channel (96.5% against 87.8% at 4 bits), and the first layers' weights. |

---

## Contents

1. [Summary of findings](#1-summary-of-findings)
2. [How it works](#2-how-it-works)
3. [Setup](#3-setup)
4. [Results](#4-results)
5. [What did not work](#5-what-did-not-work)
6. [Limitations](#6-limitations)
7. [Reproducing](#7-reproducing)
8. [Repository layout](#8-repository-layout)
9. [Testing](#9-testing)
10. [References](#10-references)

---

## 1. Summary of findings

| # | Finding | Section |
|---|---|---|
| 1 | **8 bits is free on this network.** Accuracy is 98.5% in float and 98.3–98.5% in 8-bit with any sound calibration method. The integer network gives the same answer as the float one on 99.3–100% of test images. | §4.1 |
| 2 | **A textbook entropy calibrator fails badly on ReLU outputs.** Half of all activations are exactly zero. Left in the histogram, that spike drives the threshold far too low: 73.3% at 8 bits (as low as 42.9% on one seed). Removing exact zeros restores 98.4%. | §4.1, §5 |
| 3 | **Below 5 bits, weights break before activations.** At 3 bits, quantizing only activations keeps 97.4%; quantizing only weights keeps 79.0%. | §4.2 |
| 4 | **Per-channel weight scales are worth 9 points at 4 bits** (96.5% against 87.8%) and nothing at 8 bits. Folding batch norm makes channels unequal: the widest channel of a layer has 2.5 times the range of the narrowest. | §4.2 |
| 5 | **The first two conv layers carry almost all the sensitivity.** Cutting only conv1's weights to 3 bits costs 8.8 points; only conv3's or the classifier's costs 0.1–0.2. | §4.3 |
| 6 | **One calibration image is enough here.** Accuracy does not change between 1 and 247 calibration images at 8 bits, and shows no trend at 4 bits. | §4.4 |
| 7 | **"Integer is 20× faster" is a compiler artefact.** In plain C the integer kernel is 6–24× faster than the float one, because the compiler may vectorize an integer sum and may not reorder a float sum. Against a hand-vectorized float kernel the gap is 0.8–2.5× while both fit in cache. | §4.5 |
| 8 | **The real win is bytes, not arithmetic.** At 256 channels the float weights (2.3 MB) exceed this machine's 2 MB L2 cache and float throughput halves. The 8-bit weights (576 kB) still fit, and VNNI is 7× faster. | §4.5 |
| 9 | **Rescaling was the hidden bottleneck.** Moving the per-channel multiply-shift-clamp out of the dot-product loop, so the compiler could vectorize it, sped the integer conv up by about 1.5×. Masked loads for the vector tails changed nothing. | §5 |
| 10 | **Alignment decided whether the benchmark was repeatable.** With buffers wherever numpy put them, the float kernels' speed changed by up to 2× from one process to the next. Aligning to 64 bytes removed that. | §5 |
| 11 | **On the small network itself, 8-bit is 4× smaller and not faster**: 36 µs per image against 32 µs for float. | §4.5 |

---

## 2. How it works

```
trained network        fold            calibrate            convert               run
conv + batch norm  ->  conv with   ->  one clipping     ->  int8 weights,     ->  C kernels:
+ ReLU, in float       bias, ReLU      threshold per        int32 bias,           plain C, AVX2,
                                       tensor               integer rescale       AVX-512 VNNI
```

**Fold** (`ptq/graph.py`). At inference a batch-norm layer is a fixed scale and shift per channel, so it is multiplied into the convolution before it and disappears.

**Calibrate** (`ptq/calibrate.py`). Each activation tensor needs one number, the clipping threshold T: values in [0, T] are spread over the available integers and anything larger is clipped. Four ways to choose it from sample images:

| Method | Threshold |
|---|---|
| minmax | the largest value seen |
| percentile | the 99.9th percentile |
| mse | the T with the smallest mean squared rounding-plus-clipping error |
| entropy | the T whose quantized histogram has the smallest KL divergence from the original (the approach TensorRT's entropy calibrator made standard) |

**Convert** (`ptq/quantize.py`). Activations are unsigned with zero mapped to zero. Weights are signed and symmetric, with one scale per output channel or one per layer. A convolution is then

```
acc = sum(x_q * w_q) + b_q                                  exact, 32-bit
y_q = clamp((acc * mult + 2^(shift-1)) >> shift, 0, 2^bits - 1)
```

where `mult / 2^shift` approximates `s_in * s_w / s_out` to 31 bits. The clamp at zero is the ReLU. After the input is quantized, inference uses no floating point.

**Run** (`kernel/qkernels.c`). For each output pixel the 3×3×C input patch is copied into a contiguous buffer and each output channel is one dot product of length 9·C. The float and integer kernels share that structure, so timing one against the other compares the arithmetic and the memory footprint and nothing else. Each exists in three versions:

| Version | Float | Integer |
|---|---|---|
| plain C | scalar loop, compiler's choice | scalar loop, compiler's choice |
| AVX2 | 8 fused multiply-adds per instruction, 4 accumulators | widen to 16 bits, `madd_epi16`: 16 products per instruction, exact |
| AVX-512 | 16 per instruction, 4 accumulators | VNNI `dpbusd`: 64 products per instruction, exact |

The integer kernels are checked bit for bit against a numpy reference that uses 64-bit integers.

---

## 3. Setup

- **Data**: the 1,797 handwritten digits (8×8 pixels) that ship with scikit-learn. Per seed: 1,100 for training, 247 for calibration, 450 for testing. Calibration images are used for nothing else.
- **Network**: conv(1→16) → conv(16→32) → max-pool → conv(32→64) → global average → linear(64→10), each conv followed by batch norm and ReLU. 23,946 parameters after folding.
- **Seeds**: five. Each seed is a different split and a separately trained network. Accuracy cells are the mean with the lowest and highest in brackets. One test image is 0.22 percentage points.
- **Machine**: 2 cores of an Intel Xeon at 2.3 GHz with AVX-512 and VNNI, 2 MB of L2 cache per core, gcc 13.3 with `-O3 -march=native`, one thread. The machine is shared, so speed is the median of seven timing passes with the range shown.

---
