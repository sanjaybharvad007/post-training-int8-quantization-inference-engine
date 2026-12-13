# Experiment log

What was tried, in order.

## 1. Kernels first

Wrote the float and integer 3×3 convolutions in plain C and AVX2, then added AVX-512 and VNNI after checking that the machine has them. All integer versions matched the numpy reference on the first run.

## 2. First end-to-end run

One network, 247 calibration images:

| Method | 8 bits | 6 | 5 | 4 | 3 |
|---|---:|---:|---:|---:|---:|
| minmax | 98.7 | 98.4 | 98.9 | 93.1 | 81.6 |
| percentile | 98.7 | 98.4 | 99.3 | 94.4 | 76.0 |
| mse | 98.9 | 98.7 | 99.3 | 94.7 | 75.8 |
| entropy | 88.2 | 46.7 | 10.7 | 88.2 | 10.4 |

Entropy was plainly broken.

## 3. Finding the entropy bug

Thresholds chosen at 8 bits, as a fraction of each tensor's maximum: conv1 output 0.25, conv2 output 0.25, conv3 output 0.37. About half of each tensor is exactly zero.

The divergence is computed between the clipped histogram and the same histogram merged to 256 bins and spread back. With half the mass in bin 0, every candidate that merges bin 0 with its neighbours scores badly, so the search is pushed to thresholds near 256 of 2,048 bins, where nothing is merged. Dropping exact zeros before building the histogram gave thresholds of 0.79, 0.89 and 0.95 of the maximum and 98.7% accuracy. The naive version is kept as `entropy-naive`.

## 4. Full accuracy experiments, five seeds

The four sound methods are indistinguishable. Calibration set size has no effect. Per-channel scales, weights against activations, and layer sensitivity show clear effects below 5 bits. See the README.

## 5. First speed numbers

Billions of multiply-adds per second (float, int8), single runs:

| Channels | plain C | AVX2 | AVX-512 |
|---:|---|---|---|
| 16 | 2.8, 13.2 | 14.5, 12.1 | 16.4, 13.3 |
| 64 | 2.2, 29.4 | 22.1, 22.7 | 15.0, 41.6 |
| 256 | 1.6, 28.8 | 6.8, 26.7 | 7.5, 48.3 |

On the digit network the integer conv layers were slower than float: 52 µs against 40 µs per image.

## 6. Masked tails: no effect

Hypothesis: short dot products spend their time in the scalar tail loop. Replaced the tail with one masked 512-bit instruction for both float and integer. 16 channels: 13.6 → 12.5. Digit network: 52.1 → 52.5 µs. Not the bottleneck. The change is kept because it is simpler than the scalar loop.

## 7. Vectorizing the rescale: about 1.5×

All three integer versions ran at the same speed at 16 channels, so the dot product was not what limited them. What they share is the rescale: a 64-bit multiply, shift and clamp per output, done between dot products. Collecting sums into a buffer and rescaling in a separate loop:

| | Before | After |
|---|---:|---:|
| AVX-512 int8, 64 channels | 35.1 | 53.7 |
| AVX-512 int8, 128 channels | 40.8 | 45.5 |
| plain C int8, 64 channels | 26.7 | 45.5 |
| digit network, int8 AVX-512 | 52.5 µs | 38.7 µs |

("After" values here are from before buffers were aligned; see step 9.)

Outputs stayed bit-exact.

## 8. Timing noise

Single runs of the 256-channel float kernel ranged from 7 to 16. The benchmark now makes seven passes over the whole table and reports the median and range.

## 9. The benchmark did not repeat

Re-running the whole benchmark gave AVX-512 float at 128 channels as 31, then 19; VNNI at 256 channels as 95, then 61. Each value was stable inside one process. Four processes in a row (float/int8, AVX-512):

| Channels | Run 1 | Run 2 | Run 3 | Run 4 |
|---:|---|---|---|---|
| 64 | 26/47 | 15/54 | 23/47 | 18/54 |
| 128 | 31/45 | 15/44 | 24/45 | 19/54 |
| 256 | 12/95 | 10/50 | 10/81 | 10/61 |

The AVX2 integer kernel, which loads 16 bytes at a time, never moved. That pointed at where the arrays start in memory. After aligning scratch buffers, outputs and benchmark inputs to 64 bytes:

| Channels | Run 1 | Run 2 | Run 3 | Run 4 |
|---:|---|---|---|---|
| 64 | 28/58 | 28/58 | 29/59 | 28/58 |
| 128 | 31/77 | 30/77 | 30/77 | 30/76 |
| 256 | 9/93 | 14/96 | 14/95 | 13/96 |

All README numbers are from after this change. It also made the float kernels faster on the digit network (about 40 → 32 µs), which is why the integer version no longer wins there.

## Not done

- A CUDA version, or any comparison against TensorRT.
- A larger dataset and network, where calibration choices are known to matter.
- Quantization-aware training, bias correction, cross-layer equalization.
- Automatic mixed-precision assignment from the sensitivity results.
- Cache-blocked kernels; a comparison against oneDNN.
- Hardware counters to confirm the cache explanation at 256 channels.
- ARM NEON kernels.
