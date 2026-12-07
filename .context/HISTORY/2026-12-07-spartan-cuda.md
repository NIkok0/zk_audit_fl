# Spartan CUDA proving

Implemented a CUDA plugin for batched Ristretto MSM and used it in the
Spartan polynomial commitment path. The [Spartan runbook](../../spartan-cnn/README.md)
contains the build commands and backend selection. The RISC Zero FP32
backend is independent of this change.

The RTX 4090 ran four GPU batches over 6,619,136 scalar-point pairs for
the same previously tested MNIST image resized to 8×8. With the same
statement and witness, CUDA and CPU took 5.11 s and 14.29 s wall time,
respectively. Both 106,368-byte proofs passed CPU verification. Raw
benchmark logs are under `spartan-cnn/target/local-mnist-cuda.SpVCBw/`.
