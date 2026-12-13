# Post-Training INT8 Quantization and Inference Engine

A small TensorRT-style pipeline built from scratch: fold batch norm,
calibrate, convert a trained network to 8-bit integers, and run it with
hand-vectorized C kernels.

Work in progress.
