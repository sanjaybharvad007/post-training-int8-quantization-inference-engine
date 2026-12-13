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
