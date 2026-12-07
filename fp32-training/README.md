# FP32 MNIST CNN in RISC Zero

The ordered scalar Rust implementation runs the Python project's full
206,922-parameter MNIST CNN, including its 28×28 input and MNIST normalization.
It performs mean cross-entropy, backpropagation, and one update of SGD with
coupled weight decay and optional momentum. The first batch starts without a
momentum buffer. Subsequent batches require the buffer when momentum is
enabled. This is a fixed FP32 execution contract with defined reduction order.
Use the comparison tool to measure differences against the PyTorch CPU
reference.

`zk-audit-fp32-guest` commits to the frozen training context, starting state,
ordered batch, ending state, loss, and sample count. Model and momentum
bytes are serialized as ordered little-endian FP32 values and hashed as a
single state with a version and momentum flag. The model follows
`create_mnist_cnn().named_parameters()` order. The `membership` guest also
requires paths for the same samples and binds the enrollment and ordered
slots to the batch. The enrollment must come from the verifier's registry.
The ordered digests support chaining. An epoch verifier must additionally
check the entire schedule, starting state, and final state.

## Reproduce the two-batch comparison

Use Rust 1.96 for the host, RISC Zero's guest Rust `r0.1.88.0`,
and `r0vm` 3.0.3. The dataset directory must already have the MNIST training
IDX files under `MNIST/raw/`. Install PyTorch, Torchvision and NumPy in the
Python environment.

```bash
export RISC0_RUSTC=/path/to/risc0/guest/bin/rustc
export RISC0_SERVER_PATH=/path/to/r0vm
cargo build --release --locked --manifest-path zkvm/Cargo.toml
bash tools/build_guest.sh
cli=zkvm/target/release/zk-audit-fp32-zkvm
guest=guest/target/riscv32im-risc0-zkvm-elf/release
work=$(mktemp -d)
"$cli" program "$guest/zk-audit-fp32-guest" "$work/training.bin"
"$cli" program "$guest/membership" "$work/membership.bin"
python tools/compare_mnist.py --dataset-dir /path/to/data --tool "$cli" --output "$work/two-batches"
for batch in 0 1; do
  dir="$work/two-batches/batch-$batch"
  "$cli" execute "$work/training.bin" "$dir/job.bin" "$dir/guest.json" 20
done
cargo test --release --locked
```

For a membership execution, use a registration JSON array with each sample's
`index`, `pixels` (784 row-major u8 values) and `label`. The two fixture
`samples.json` arrays may be concatenated for the four-sample example. Pass its
identity as a dataset version string, which the host hashes to 32 bytes.

```bash
"$cli" pack-member "$dir/job.bin" registered-samples.json mnist-v1 "$dir/member.bin"
"$cli" member-execute "$work/membership.bin" "$dir/member.bin" "$dir/member.json" 20
```

## Generate and verify receipts

`prove PROGRAM JOB RECEIPT PO2` generates a complete training batch receipt.
`checkpoint PROGRAM JOB WORKDIR PO2 [NEW_SEGMENT_LIMIT]` captures training
segments, verifies each seal, and resumes only with the same image, input, and
segment setting. It writes the full receipt after verifying all segments
and their authenticated journal. The checkpoint directory must exist and
should be private, as execution traces contain training state.

```bash
mkdir -m 700 "$dir/checkpoint"
"$cli" checkpoint "$work/training.bin" "$dir/job.bin" "$dir/checkpoint" 18 2
"$cli" checkpoint "$work/training.bin" "$dir/job.bin" "$dir/checkpoint" 18
"$cli" verify IMAGE_ID "$dir/native/statement.json" "$dir/checkpoint/receipt.bin"
```

For the membership guest use `member-prove` and `member-verify`. Choose the
expected image ID and statement independently for verification. A complete
receipt includes the authenticated journal and proves normal termination.
Separate segment receipts are resumable progress evidence.

The verification tools disable dev mode. Loss and commitments are public in
this prototype. An application must define a separate privacy policy before
publishing statements or proving with private client data.

## Measured status

On December 7, 2026, two consecutive batches of two MNIST training examples
passed comparison against deterministic single-thread PyTorch CPU 2.13.0.
Maximum parameter error in each batch was approximately `1.49e-8`.
The two native statements chained correctly and matched both zkVM execution
journals. Both corresponding membership guest executions matched the native
membership statements. The first batch used 868,373,973 zkVM user cycles,
and the second used 932,573,742. At segment power 18, the first two genuine
segment proofs took 54.87 s and 52.51 s with four CPU threads. A resumed
run cryptographically verified and reused both. The epoch verifier and proof-gated server entry point have test coverage
for schedule and parent-state mismatches, missing and truncated submissions,
and all-rejected rounds. Full proof receipt acceptance across two clients
and two rounds is the remaining integration test.

The independent FedAvg fixture used two model updates and sample weights
2 and 4. The Python server, native Rust and zkVM journal agreed on the
output model digest. The Python and Rust output files matched across
all 206,922 parameters.

## Epoch admission and FedAvg

Pass a trusted run ID, enrollment and server model to
[`round_plan`](../src/fl/proven_round.py) for the deterministic epoch schedule.
The registration JSON contains original indices and pixel bytes. Preserve
its order across client and server. The first client state must have the
round's model and an empty momentum buffer.

```bash
python tools/prepare_client.py --tool "$cli" --membership-program "$work/membership.bin" \
  --plan trusted-plan.json --registration registered-samples.json \
  --dataset-version mnist-v1 --initial-model round-model.f32 --output "$work/client"
"$cli" verify-epoch MEMBER_IMAGE_ID trusted-plan.json \
  "$work/client/submission.json" "$work/accepted.json"
```

The Python server entry point `execute_proven_round` accepts server-owned
plans and client submissions. The verifier checks the image, registration,
round context, the exact schedule and continuity, and the final model opening.
The server derives deltas from accepted model bytes and uses existing
sample-count-weighted FedAvg. Successive round invocations use the current
model as the starting state. Each round should be invoked by the coordinator
once in a single server process.

The independent FedAvg program consumes an accepted manifest with
`run_id`, `round_id`, `base` (the initial model file), and `clients`. Each
client entry has `client_id`, verified `sample_count`, and `final_model`.
Entries use ascending client ID, the same order used by the server.
The manifest is supplied by the verifier's audit record. The aggregation
receipt establishes weighted arithmetic over that list, and trust in the
list comes from verification of each training proof.

```bash
"$cli" program "$guest/fedavg" "$work/fedavg.bin"
"$cli" pack-fedavg accepted-manifest.json "$work/fedavg-job.bin"
"$cli" fedavg-statement "$work/fedavg-job.bin" "$work/fedavg.json" "$work/new-model.f32"
"$cli" fedavg-prove "$work/fedavg.bin" "$work/fedavg-job.bin" "$work/fedavg.receipt" 20
"$cli" fedavg-verify FEDAVG_IMAGE_ID "$work/fedavg.json" "$work/fedavg.receipt"
```
