# Spartan 0.9.0 local changes

Imported the Rust source and license from the Spartan 0.9.0 crates.io
release, built from upstream revision `2b791bd7d572433b245eba7d5e5aeba3301ec8f5`.
The local manifest builds the library and omits upstream profiling binaries
and benchmarks. The optional callback batches large polynomial commitment
MSMs with identical Ristretto bases. Dalek still computes small MSMs and
handles CPU execution. Scalar and point encodings, the transcript, and the
proof format follow upstream Spartan.
