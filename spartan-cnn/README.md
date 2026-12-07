# Spartan CNN training-step proof

This Rust CLI builds an R1CS over the Curve25519 scalar field and runs Microsoft
Spartan's transparent SNARK prover and verifier. The verifier reconstructs the
fixed circuit and its Spartan commitment. Its inputs are the proof and the
public statement, so it needs no training sample, model weights, or private
commitment openings.

The circuit proves one SGD update for one sample with a quantized
`8×8×1 → Conv(2) → ReLU → MaxPool → Conv(2) → ReLU → MaxPool → Linear(4)
→ ReLU → Linear(10)` classifier. All 144 weights and biases are trainable.
Both convolutions are 3×3 with zero padding and stride 1. Max pooling uses a 2×2
window and stride 2. The first maximum in row-major order receives the gradient
on ties. The ReLU derivative at zero is zero.

The circuit uses signed Q4 integers (real value = integer / 16), half
sum-of-squared error against a one-hot label, and plain SGD. Backpropagation
applies the usual affine, ReLU and max-pool rules with the stated Q4 rescaling.
This is the specified quantized gradient rule. It does not model the derivative
of the rounding operation. Convolutions and dense layers accumulate products
before rescaling and adding bias. The same accumulation order applies to
gradient dot products. Each rescale enforces `n = 16q + r` and `0 ≤ r < 16`,
so negative values round toward negative infinity. Updates are
`w_new = w_old - floor(lr_q4 * grad_q4 / 16)`.

Pixels and labels are range constrained, and the before/after model parameters
are signed 16-bit values. Every rescaled intermediate quotient is signed 40-bit.
Comparisons use a signed 42-bit difference. Affine dot products combine at most
32 bounded products, and backward accumulators use at most 128 bounded terms.
The integer products and sums are far below half the field modulus. The
in-circuit ranges and remainder constraints prevent field wraparound from
changing the intended signed arithmetic.

## Run the complete flow

From this directory with stable Rust and Cargo installed:

```sh
cargo build --release --locked
bin=./target/release/zk-audit-spartan
demo=$(mktemp -d)
"$bin" fixture "$demo"
"$bin" prepare --context "$demo/context.json" --witness "$demo/witness.json" \
  --statement "$demo/statement.json"
"$bin" prove --statement "$demo/statement.json" --witness "$demo/witness.json" \
  --proof "$demo/proof.bin"
"$bin" verify --statement "$demo/statement.json" --proof "$demo/proof.bin"
"$bin" r1cs --output "$demo/r1cs.json"
cargo test --release --locked
```

For your own quantized sample and initial model, put the following fields in an
input JSON file and run `"$bin" witness --input input.json --output witness.json`.
This command creates fresh private openings. A context JSON uses the fields
`round_id`, `client_id`, `sample_id` (unsigned 64-bit integers), and
`learning_rate_q4` (an integer from 1 to 16).

| Input field | Encoding |
| --- | --- |
| `pixels_q4` | 64 row-major integers in 0–16. Quantization and resizing happen outside the circuit. |
| `label` | Integer class index in 0–9. |
| `model_before_q4` | 144 signed 16-bit integers. Layer order is conv1, conv2, dense1, dense2, with each layer's weights followed by its biases. Convolutions use `[out, in, ky, kx]`; dense weights use `[out, in]`. Pool output is flattened by channel, row, column. |

Use `prepare --private-trace /secure/path/trace.json` to inspect logits,
gradients, and updated parameters locally. Treat the input, witness, trace, and
openings as private. The CLI creates witness and trace files with mode 0600 on
Unix. The public files are the statement, Spartan proof, and optional R1CS
export. The export contains sparse triples `[row, column, coefficient]`.
Coefficients are canonical 32-byte little-endian field elements, and columns
are ordered as private wires, one constant wire, and public inputs. Proof
serialization is tied to the locked Spartan dependency.

## Prefer GPU for proving

Build the CUDA plugin once on Linux with an NVIDIA GPU and the CUDA toolkit.
Set `NVCC` if the compiler is outside `PATH`.

```sh
bash cuda/build.sh
cargo build --release --locked
"$bin" prove --backend auto --statement "$demo/statement.json" \
  --witness "$demo/witness.json" --proof "$demo/cuda-proof.bin"
"$bin" verify --statement "$demo/statement.json" --proof "$demo/cuda-proof.bin"
```

`auto` is the default. It probes the plugin against dalek and uses it for
batches of large Ristretto MSMs when available. If the plugin is missing
or fails, the CLI reports CPU fallback. Use `--backend cuda` to require
successful GPU work or `--backend cpu` for a CPU-only baseline.
`SPARTAN_CUDA_LIBRARY` can point to a trusted plugin shared library.
Configure the visible GPU with `CUDA_VISIBLE_DEVICES`. Build sources for
the plugin are downloaded at pinned revisions under the ignored `target/`
directory.

The CUDA path batches polynomial commitments with common bases and leaves
the remaining proof math and verification on the CPU. The variable-time
CUDA kernel is intended for local workloads on a trusted GPU. It has no
side-channel isolation guarantee. Proofs retain the Spartan wire format. On the local RTX 4090, the default
CUDA path produced the 106,368-byte proof in 5.11 s wall time, compared with
14.29 s on CPU, using the same MNIST statement and witness. Both proofs passed
CPU verification.

## What the verifier checks

The statement supplies Poseidon commitments to the sample and label, initial
model, and updated model. A commitment absorbs a domain tag, a private random
field-element opening, its public prefix, and the packed data. Packing groups
15 biased, signed 16-bit values per field element. The sample prefix is the
client ID and sample ID. The separate model domain permits reuse of a model
commitment across chained steps if the same opening is carried forward. The
proof transcript binds all seven public inputs including the round ID and
learning rate. The sample and initial model commitments and training context
must be selected or authenticated by the verifier's application before accepting
a proof. A proof for an arbitrary client-supplied statement establishes only
that statement. Checking enrollment or preventing repeated acceptance of the
same proof requires application state.

The constraints live in [cnn.rs](src/cnn.rs) and [r1cs.rs](src/r1cs.rs).
[circuit.rs](src/circuit.rs) handles the statement, witness and commitments.
[main.rs](src/main.rs) handles Spartan and the CLI. Poseidon uses Arkworks'
Grain parameter generator with rate 2, capacity 1, exponent 5, 8 full rounds,
and 57 partial rounds. This integration and its commitment parameters have
not undergone a security audit.

## Verification scope

The circuit covers forward propagation through both convolutions and both
dense layers, backward propagation to all trainable parameters, and one SGD
update. It does not establish dataset membership, original image
preprocessing, full local epochs, or parity with the original 28×28 float
PyTorch training loop (cross-entropy, momentum, and weight decay). It does
not replace the existing FL receipt path or verify proofs on EVM.

A release-mode CPU test using an actual 28×28 MNIST sample resized to 8×8
produced a 106,368-byte proof from 50,114 constraints and 49,067 private
variables. Proving took 11.13 s and verifying took 3.99 s, including circuit
encoding in both commands. The test used a synthetic starting model.
The automated suite also checks a hand-calculated gradient, exact R1CS
agreement between proving and verification, and rejection of changed
witnesses, changed public commitments or round IDs, and malformed proofs.

## References

- [Microsoft Spartan implementation](https://github.com/microsoft/Spartan)
- [Spartan paper](https://eprint.iacr.org/2019/550)
- [Arkworks Poseidon gadget](https://docs.rs/ark-crypto-primitives/0.5.0/ark_crypto_primitives/crh/poseidon/constraints/index.html)
