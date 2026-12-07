# FP32 MNIST training proof groundwork

Implemented the full MNIST batch training guest, native comparison, membership
guest, and checkpoint prover on the local `spartan-cnn` branch. The [FP32 runbook](../../fp32-training/README.md)
contains the commands, numeric results, and proof boundaries.

The first batch uses MNIST training indices 0 and 1 and starts with an empty
SGD buffer. The second uses indices 2 and 3 and consumes the first batch's
result. The comparison and captured evidence are in the local build output
under `fp32-training/target/mnist-fp32/`. The standalone checkpoint smoke
used a guest that only commits a test statement, then verified the receipt
under the smoke image and rejected an alternate statement and image.

The separate membership guest ran the same two batches against the frozen
four-sample Merkle root. The epoch verifier checks exact scheduled coverage,
ordered batch proofs and the opening of the final model. The opt-in server
entry rejects missing and truncated proof lists without altering model bytes.
A separate FedAvg guest matched the native Rust result and the Python
server across all 206,922 parameters for a two-update fixture.

The CPU epoch job is `zk-audit-mnist-fp32-epoch-20261207.service`. It stores
checkpointed seals under `fp32-training/target/mnist-fp32/epoch/` and runs
the epoch verifier after both full receipts are available. Segment successes
do not establish completion of either batch or the epoch. The two-client,
two-round real-proof acceptance test and original-scale epoch still need
end-to-end evidence.
