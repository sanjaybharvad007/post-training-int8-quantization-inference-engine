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

## 4. Results

Full tables: [`results/tables.md`](results/tables.md).

### 4.1 Accuracy by calibration method and bit width

![Accuracy by calibration method](results/figures/fig1_accuracy.png)

Float accuracy: 98.5% (98.2–98.9).

| Method | 8 bits | 6 bits | 5 bits | 4 bits | 3 bits |
|---|---:|---:|---:|---:|---:|
| minmax | 98.4 (97.8–99.1) | 98.1 (97.8–98.4) | 98.3 (97.8–98.9) | 96.3 (93.1–98.0) | 72.8 (62.2–88.0) |
| percentile | 98.3 (97.8–98.7) | 98.0 (97.8–98.4) | 98.1 (97.3–99.3) | 96.4 (94.4–97.8) | 74.7 (63.6–90.4) |
| mse | 98.5 (97.8–99.1) | 98.1 (97.8–98.7) | 98.2 (97.6–99.3) | 96.5 (94.7–97.8) | 74.4 (61.6–89.3) |
| entropy | 98.4 (98.0–98.7) | 98.1 (97.8–98.4) | 98.3 (97.3–99.3) | 96.4 (95.1–97.6) | 73.9 (61.3–91.8) |
| entropy, zeros left in | 73.3 (42.9–95.6) | 86.4 (46.7–96.9) | 79.6 (10.7–97.3) | 77.0 (10.7–97.1) | 10.0 (8.2–11.3) |

- **Down to 5 bits nothing is lost**, whichever of the four sound methods is used. The four differ by less than their spread across seeds at every width, so this experiment cannot rank them.
- **At 4 bits about 2 points go, at 3 bits about 24.**
- **The fifth row is the same entropy algorithm with one line different**, and it is the only way I found to lose accuracy at 8 bits. See §5.

The parameter file shrinks from 95,784 to 24,872 bytes (3.85×; not quite 4× because biases stay 32-bit and each channel gains a multiplier and a shift).

### 4.2 Weight granularity, and weights against activations

![Granularity](results/figures/fig2_granularity.png)

| Bits | Scale per channel | Scale per layer | Only weights at this width | Only activations at this width |
|---:|---:|---:|---:|---:|
| 8 | 98.5 (97.8–99.1) | 98.4 (98.2–98.7) | 98.5 (97.8–99.1) | 98.5 (97.8–99.1) |
| 5 | 98.2 (97.6–99.3) | 97.6 (96.9–98.2) | 98.1 (97.6–98.9) | 98.2 (97.8–98.7) |
| 4 | 96.5 (94.7–97.8) | 87.8 (81.3–93.1) | 96.9 (95.6–98.2) | 98.1 (97.6–98.7) |
| 3 | 74.4 (61.6–89.3) | 57.0 (50.4–73.8) | 79.0 (68.7–94.9) | 97.4 (96.4–98.2) |

With one scale for a whole layer, the channel with the largest weights sets the step size for all of them, and channels with small weights are left with a handful of levels. After batch-norm folding the largest channel range in a layer is on average 2.5 times the smallest (up to 3.9). At 8 bits there are levels to spare and it does not matter. At 4 bits it costs 9 points.

Activations are far more tolerant than weights on this network: 3-bit activations with 8-bit weights still give 97.4%.

### 4.3 Which layers are sensitive

![Sensitivity](results/figures/fig3_sensitivity.png)

One part of the network at 3 bits, everything else at 8:

| Part cut to 3 bits | Accuracy | Lost |
|---|---:|---:|
| nothing | 98.5 | |
| conv1 weights | 89.7 (82.7–94.2) | 8.8 |
| conv2 weights | 92.9 (88.2–95.6) | 5.6 |
| conv3 weights | 98.4 (97.6–99.3) | 0.1 |
| classifier weights | 98.3 (98.0–98.7) | 0.2 |
| any one activation tensor | 97.9–98.2 | 0.3–0.6 |

The last conv layer holds 77% of the parameters (18,432 of 23,824 weights) and is almost indifferent to precision; the first holds 144 weights and is the most fragile. A mixed-precision assignment would spend its bits in the opposite order to where the bytes are, which is the good case.

### 4.4 Calibration set size

![Calibration set size](results/figures/fig5_calibration_size.png)

At 8 bits every method gives 98.2–98.5% with anything from 1 to 247 calibration images. At 4 bits accuracy stays between 96.0% and 96.8% with no trend. On a dataset this uniform, one image already shows the range of every tensor. I would not expect that to carry over to varied natural images.

### 4.5 Speed

The figure at the top of the page. Billions of multiply-adds per second on one thread, for a 3×3 convolution with C channels in and out on a 16×16 image; median of seven passes.

| Channels | Weights, float / int8 | Kernel | Float | Int8 | Int8 / float |
|---:|---:|---|---:|---:|---:|
| 16 | 9 kB / 2 kB | plain C | 2.8 | 16.5 | 5.9× |
| | | AVX2 | 17.6 | 13.7 | 0.78× |
| | | AVX-512 | 20.7 | 16.9 | 0.82× |
| 32 | 36 kB / 9 kB | plain C | 2.6 | 35.4 | 14× |
| | | AVX2 | 23.4 | 20.9 | 0.90× |
| | | AVX-512 | 28.3 | 37.4 | 1.32× |
| 64 | 144 kB / 36 kB | plain C | 2.2 | 48.5 | 22× |
| | | AVX2 | 21.8 | 24.7 | 1.13× |
| | | AVX-512 | 28.5 | 58.5 | 2.05× |
| 128 | 576 kB / 144 kB | plain C | 2.0 | 49.4 | 24× |
| | | AVX2 | 22.9 | 26.1 | 1.14× |
| | | AVX-512 | 30.7 | 77.6 | 2.53× |
| 256 | 2,304 kB / 576 kB | plain C | 1.9 | 43.7 | 24× |
| | | AVX2 | 14.3 (8.9–14.6) | 28.0 | 1.95× (1.91–3.17) |
| | | AVX-512 | 13.4 (13.1–15.6) | 95.7 | 7.2× (6.2–7.2) |

Three separate effects are mixed together in the usual claim that integer inference is faster.

**The compiler.** In plain C the float kernel runs at 2 to 3 billion multiply-adds per second and the integer one at up to 49. The C standard does not let the compiler reorder a floating-point sum, so the float loop stays scalar unless `-ffast-math` is given; the integer loop has no such rule and is vectorized automatically. Compare a naive float loop with an integer loop and the result is a 20× "speedup" that says nothing about integers.

**The arithmetic.** With both kernels hand-vectorized the same way, AVX2 integer is 10–22% slower than float at 16 and 32 channels and 13–14% faster at 64 and 128. AVX2 has no instruction that multiplies bytes into 32-bit sums exactly, so the kernel widens to 16 bits first and gets 16 products per instruction against float's 8, minus the widening. VNNI has that instruction and does 64 per instruction: 1.3× at 32 channels, 2.0× at 64, 2.5× at 128. At 16 channels the dot products are short (144 numbers) and integer loses on both instruction sets.

**The memory.** At 256 channels the float kernels drop from 23–31 to about 14 while the VNNI kernel rises to 96. The float weights are 2.3 MB and this machine's L2 cache is 2 MB per core; the 8-bit weights are 576 kB. That is consistent with the float kernel becoming limited by memory traffic while the integer kernel still runs from cache. I did not confirm it with hardware counters.

Notably, the compiler's own vectorization of the plain integer loop (35–49) beats my AVX2 intrinsics (21–28) from 32 channels up: with `-march=native` it is free to use the 512-bit registers that the AVX2 version by definition does not.

**On the digit network itself** the three conv layers take 32 µs per image in float (AVX-512) and 36 µs in 8-bit, so the integer version is slightly slower. The network is tiny, its first layer has one input channel (a dot product of length 9), its widest layer has 32 inputs, and everything fits in cache. Quantization made this model 4× smaller and no faster.

---

## 5. What did not work

- **Entropy calibration, first version.** Written from the published description of the algorithm, it gave 88% at 8 bits on the first network I tried and 10% at 5 bits. Printing the thresholds showed it clipping conv outputs at a quarter of their maximum. The cause: after a ReLU about half the values are exactly zero, so the first histogram bin holds half the mass. Any candidate threshold that merges neighbouring bins smears that spike across them, which scores as a huge divergence, so the search prefers the smallest threshold, where no bins are merged. Exact zeros are represented exactly at any threshold and carry no information about where to clip; leaving them out fixes it. Both versions are in the code and in the table (§4.1), and a test pins the difference.
- **Calibration methods were expected to differ.** They do not, on this network, at any width (§4.1). The task is too easy to separate them.
- **More calibration data was expected to help.** It does not (§4.4).
- **AVX2 integer was expected to be clearly faster than AVX2 float.** It is between 22% slower and 14% faster while the weights fit in cache (§4.5).
- **Masked tail loads.** The digit network's layers have dot products of length 9, 144 and 288, so I expected the scalar loop that finishes each vectorized dot product to matter and replaced it with one masked AVX-512 instruction. Throughput did not change (16 channels: 13.6 before, 12.5 after; digit network 52.1 µs before, 52.5 after, single timing runs).
- **The rescale, first version.** The multiply-shift-clamp ran inside the loop over output channels, after each dot product, with 64-bit scalar arithmetic. Collecting the 32-bit sums first and rescaling them in a second loop lets the compiler vectorize it. AVX-512 integer throughput at 64 channels went from about 35 to about 54, and the digit network from 52.5 to 38.7 µs per image. (Single timing runs, before buffers were aligned.)
- **The benchmark, first version.** Repeating the speed experiment gave different answers: the AVX-512 float kernel at 128 channels measured 31 in one process and 15 in the next, each stable within its process. numpy does not promise where an array starts, and a 64-byte load that straddles two cache lines is slower. The kernels' scratch buffers and outputs, and the benchmark's inputs, are now aligned to 64 bytes, and four fresh processes agree to within a few percent everywhere except the memory-bound 256-channel float case.

---

## 6. Limitations

- **No GPU.** Nothing here is CUDA and nothing was compared against TensorRT. The quantization pipeline matches what a GPU engine does; the kernels and all speed numbers are CPU.
- **A very small problem.** 1,797 images of 8×8 pixels, a 24k-parameter network, 450 test images per seed. Results about calibration methods and calibration set size in particular should not be assumed to hold for large models on natural images, where they are known to matter more.
- **The float baseline is my own kernel**, with the same simple structure as the integer one. Neither does cache blocking across pixels or channels, and neither is close to an optimized library such as oneDNN. The comparison is float against integer under equal effort, not against the state of the art.
- **The entropy calibrator follows the published description**, not TensorRT's source, which is not public. I have not checked it against TensorRT's output.
- **Post-training only.** No quantization-aware training, no bias correction, no cross-layer equalization.
- **Narrow operator set.** 3×3 convolutions with stride 1, ReLU, 2×2 max-pool, global average, one linear layer. Activations are unsigned with no zero-point, which is only valid after a ReLU.
- **Only the convolutions are in C.** Pooling, averaging and the classifier run in numpy, and the speed numbers cover the conv layers only.
- **Shared two-core virtual machine.** Timing varies between passes, most for float at 256 channels (8.9–14.6 on AVX2).
- **x86 only in practice.** On a machine without AVX2 the library builds and the tests pass through the plain C path, but I have not built or run it on ARM.
- **Five seeds**, ranges shown, no significance tests.

---

## 7. Reproducing

Requirements: a C compiler, Python 3.10+, and `pip install -r requirements.txt`.

```bash
make kernel                              # build kernel/libqkernels.so
make test                                # 19 tests, about 5 seconds
python3 scripts/quantize_demo.py --bits 4 --per-layer
python3 scripts/run_experiments.py       # all six experiments, about 3.5 minutes
python3 scripts/report.py                # figures and tables
```

The five trained networks are stored in `results/models/` (96 kB each) so that the experiments start from the same weights; delete that folder to retrain them (about 15 seconds each on one core). Accuracy results should reproduce exactly from the stored networks. Speed results depend on the machine.

---

## 8. Repository layout

```
kernel/
  qkernels.c         float and integer 3x3 conv: plain C, AVX2, AVX-512 VNNI
ptq/
  data.py            digits, split by seed
  model.py           the network and its training (PyTorch)
  graph.py           batch-norm folding, float inference, reference convolution
  calibrate.py       minmax, percentile, mse, entropy
  quantize.py        conversion to integers, integer-only inference
  kernels.py         ctypes bindings for the C library
  zoo.py             trained networks on disk
scripts/
  run_experiments.py six experiments -> results/results.json
  report.py          figures and tables
  quantize_demo.py   quantize one network and print the outcome
tests/               19 tests
results/             measurements, tables, figures, trained networks
docs/
  DESIGN.md          the arithmetic, and why each choice was made
  EXPERIMENT_LOG.md  what was tried, in order
```

---

## 9. Testing

- **Folding** leaves the network's output unchanged (to 1e-4) with non-trivial batch-norm statistics.
- **Float C kernels** match a numpy reference in all three versions, for channel counts that exercise every vector width and tail.
- **Integer C kernels** are bit-exact against a 64-bit integer reference with inputs at their extremes (0, 255, ±127), for ten channel counts from 1 to 100, in all three versions.
- **Fixed-point multiplier** represents the real number to 1e-8, and rescaling rounds to nearest and clamps.
- **Weight quantization** error is at most half a step.
- **Calibration** thresholds are ordered as they should be, and the naive entropy variant clips far more on half-zero data.
- **End to end**: the 8-bit network is within one point of float; the C engine equals the reference on real networks at 8, 5 and 3 bits; mixed bit widths per layer work.

---

## 10. References

- Jacob, Kligys, Chen, Zhu, Tang, Howard, Adam, Kalenichenko. *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference.* CVPR 2018. [arXiv:1712.05877](https://arxiv.org/abs/1712.05877)
- Migacz. *8-bit Inference with TensorRT.* NVIDIA GPU Technology Conference, 2017.
- Krishnamoorthi. *Quantizing Deep Convolutional Networks for Efficient Inference: A Whitepaper.* 2018. [arXiv:1806.08342](https://arxiv.org/abs/1806.08342)
- Wu, Judd, Zhang, Isaev, Micikevicius. *Integer Quantization for Deep Learning Inference: Principles and Empirical Evaluation.* NVIDIA, 2020. [arXiv:2004.09602](https://arxiv.org/abs/2004.09602)
- Nagel, Fournarakis, Amjad, Bondarenko, van Baalen, Blankevoort. *A White Paper on Neural Network Quantization.* 2021. [arXiv:2106.08295](https://arxiv.org/abs/2106.08295)

## Licence

MIT. See [LICENSE](LICENSE).
