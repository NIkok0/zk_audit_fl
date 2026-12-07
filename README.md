# ZK-Audit FL

This repository contains the federated learning and audit simulation used by the
original experiment project. The Python modules were recovered from the project's
CPython 3.9 bytecode. The recovery retains the behavior of that release and may
differ from the original source in comments, formatting, and expression layout.

## Run an experiment

From the repository root, install the Python dependencies in a virtual environment.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install torch torchvision numpy scipy pandas matplotlib seaborn tqdm
```

The following command runs G1–G4 with MNIST, one seed, one round, and two clients.
Torchvision downloads MNIST into `data/` when needed. The audited groups use the
mock ledger by default.

```sh
python run.py --dataset MNIST --num_clients 2 --num_rounds 1 \
  --batch_size 512 --malicious_ratio 0.5 --seeds 0 --device cpu \
  --experiment_name mnist-smoke
```

The batch summary is written to `results/mnist-smoke/MNIST/experiment_summary.json`.
The four groups' per-round metrics are under `results/mnist-smoke/MNIST/seed_0/`.
Run `python run.py --help` for the remaining parameters.

## Audit implementation

- [`src/fl/`](src/fl/) contains the FedAvg client, server, and model definitions.
- [`src/audit/commitment.py`](src/audit/commitment.py) implements dataset subset,
  round state, and aggregation commitments.
- [`src/audit/receipt.py`](src/audit/receipt.py) generates SHA-256-based simulated
  verifier receipts. Receipt validation checks the attached address when an expected
  address is provided.
- [`src/audit/proof_record.py`](src/audit/proof_record.py) hashes audit records and
  builds the Merkle root of accepted records.
- [`src/blockchain/`](src/blockchain/) provides mock ledger operations and an optional
  EVM transaction path for gas measurements.

## Spartan CNN training proof

The standalone [Spartan proof implementation](spartan-cnn/README.md) generates
R1CS constraints and proves a complete quantized CNN forward, backward, and SGD
step. The Python federated experiment above uses the original hash-based audit
path. The Spartan CLI verifies proofs off chain.

## FP32 MNIST training proof

[The FP32 zkVM implementation](fp32-training/README.md) runs the full 28×28 CNN
with batch cross-entropy, momentum and weight decay, and provides a separate
guest that checks the training samples against an enrolled Merkle root.
