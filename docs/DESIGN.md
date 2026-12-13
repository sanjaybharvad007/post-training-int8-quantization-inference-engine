# Design

The arithmetic, and the reason for each choice.

## Quantizers

A real number r is stored as an integer q with r ≈ s·q.

**Activations** are unsigned: q in [0, 2^b − 1], s = T / (2^b − 1), where T is the calibrated threshold. Every quantized tensor in this network is non-negative (the input is in [0, 1], the rest follow a ReLU), so no zero-point is needed, real zero is integer zero, and zero padding is exact.

**Weights** are signed and symmetric: q in [−(2^(b−1) − 1), 2^(b−1) − 1], s_w = max|w| / (2^(b−1) − 1). Symmetric means no weight zero-point, which keeps the convolution a plain dot product. The scale is per output channel by default.

**Bias** is 32-bit with scale s_in·s_w, the scale of the accumulator it is added to.

## One convolution

```
real:     y = relu(sum(x * w) + b)
integer:  acc = sum(x_q * w_q) + b_q            has scale s_in * s_w
          y_q = clamp(round(acc * M), 0, 2^b - 1)   with M = s_in * s_w / s_out
```

M is a real number, usually well below 1. It is stored as `mult / 2^shift` with `mult` a 31-bit integer, so the rescale is a 64-bit multiply, an add of half the divisor for rounding, and an arithmetic right shift. With per-channel weight scales there is one (mult, shift) per output channel.

Overflow: a product is at most 255·127; the largest layer here sums 9·32 of them, about 9.3 million, far inside 32 bits. A layer would need more than 66,000 inputs per output to overflow.

## The rest of the network

- **Max-pool** on integers is exact and keeps the scale.
- **Global average** is an integer sum and a rounded division; the scale is kept.
- **Classifier**: integer dot product, 32-bit logits, no rescale. Only the order of the logits matters. It uses one weight scale for the layer: with a scale per class the logits would not be comparable.

## The kernels

`conv3x3_q` and `conv3x3_f32` have the same shape: copy the 3×3×C patch for one output pixel into a contiguous buffer, then one dot product per output channel against that channel's contiguous weights. This is not the fastest way to write a convolution. It was chosen because it makes the float and integer versions structurally identical.

Integer dot products:

- **AVX2.** The one-step instruction for unsigned-byte × signed-byte (`maddubs`) adds pairs of products into 16 bits with saturation; 2·255·127 does not fit, so it can silently give wrong answers. The kernel widens both operands to 16 bits and uses `madd_epi16`, which adds pairs into 32 bits and is exact.
- **AVX-512 VNNI.** `dpbusd` multiplies 64 unsigned bytes by 64 signed bytes and adds groups of four into 32-bit lanes, without saturation.

Float dot products use fused multiply-add with four accumulators. With one accumulator each addition waits for the previous one, and the loop is limited by the latency of the instruction instead of how many the core can run at once; a single-accumulator baseline would have flattered the integer kernel.

Scratch buffers and outputs are aligned to 64 bytes so that full-width loads do not straddle cache lines.

The rescale runs as a second loop over output channels so the compiler can vectorize it (see the experiment log).

## Correctness

`ptq/quantize.py` contains a second implementation of integer inference in numpy with 64-bit integers. The C kernels must equal it exactly. Tests use inputs at the extremes of their ranges and channel counts chosen to hit every vector width and every tail length.
