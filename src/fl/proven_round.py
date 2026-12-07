"""Admission of proof-backed FP32 client models before FedAvg."""

import hashlib
import json
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np
import torch

PARAMETERS = 206_922
_LAYOUT = [
    (16, 1, 3, 3),
    (16,),
    (32, 16, 3, 3),
    (32,),
    (128, 1568),
    (128,),
    (10, 128),
    (10,),
]
_MODEL_DOMAIN = b"zk-audit-fl/fp32-model/v1"
_STATE_DOMAIN = b"zk-audit-fl/fp32-state/v1"


def _pack_model(model):
    tensors = list(model.parameters())
    expected_names = [
        f"{layer}.{kind}" for layer in (0, 3, 7, 9) for kind in ("weight", "bias")
    ]
    if (
        list(model.buffers())
        or [tuple(t.shape) for t in tensors] != _LAYOUT
        or [name for name, _ in model.named_parameters()] != expected_names
    ):
        raise ValueError("unsupported model topology for the MNIST FP32 proof")
    if any(t.dtype != torch.float32 or not torch.isfinite(t).all() for t in tensors):
        raise ValueError("the global model must have finite FP32 parameters")
    return b"".join(
        t.detach().cpu().contiguous().numpy().astype("<f4").tobytes() for t in tensors
    )


def _float_bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def verify_updates(server, verifier, image_id, plans, submissions):
    """Use server-owned plans and proof-verified model bytes to construct deltas."""
    old_bytes = _pack_model(server.global_model)
    initial_state = list(hashlib.sha256(_STATE_DOMAIN + b"\0" + old_bytes).digest())
    expected_round = server.current_round + 1
    if len({bytes(plan["run_id"]) for plan in plans.values()}) > 1:
        raise ValueError("plans must share one run ID")
    verified = {}
    rejected = {}
    accepted_models = []
    with tempfile.TemporaryDirectory(prefix="zk-audit-verified-") as directory:
        root = Path(directory)
        for client_id, original_plan in sorted(plans.items()):
            participant = server.client_instances[client_id]
            plan = dict(original_plan)
            if (
                plan["round_id"] != expected_round
                or plan["enrollment"]["client_id"] != client_id
                or plan["initial_state"] != initial_state
                or plan["enrollment"]["sample_count"] != len(participant.trainset)
                or len(plan["epochs"]) != server.args.local_epochs
                or plan["batch_size"] != server.args.batch_size
                or plan["learning_rate_bits"] != _float_bits(server.args.learning_rate)
                or plan["momentum_bits"] != _float_bits(server.args.momentum)
                or plan["weight_decay_bits"] != _float_bits(server.args.weight_decay)
            ):
                raise ValueError(
                    f"server plan for client {client_id} disagrees with active round"
                )
            if client_id not in submissions:
                rejected[client_id] = "missing proof submission"
                continue
            try:
                submission_path = Path(submissions[client_id]).resolve()
                submission = json.loads(submission_path.read_text())
                receipts = [
                    str((submission_path.parent / name).resolve())
                    for name in submission["receipts"]
                ]
                model_path = submission_path.parent / submission["final_model"]
                with model_path.open("rb") as file:
                    model_bytes = file.read(4 * PARAMETERS + 1)
                if len(model_bytes) != 4 * PARAMETERS:
                    raise ValueError("invalid final model length")

                # Snapshot model bytes once and aggregate the same bytes Rust verifies.
                client_dir = root / str(client_id)
                client_dir.mkdir()
                model = client_dir / "model.f32"
                model.write_bytes(model_bytes)
                plan_path = client_dir / "plan.json"
                plan_path.write_text(json.dumps(plan))
                submission = client_dir / "submission.json"
                submission.write_text(
                    json.dumps({"receipts": receipts, "final_model": str(model)})
                )
                result = client_dir / "verified.json"
                subprocess.run(
                    [
                        str(Path(verifier).resolve()),
                        "verify-epoch",
                        image_id,
                        str(plan_path),
                        str(submission),
                        str(result),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                acceptance = json.loads(result.read_text())
                digest = list(hashlib.sha256(_MODEL_DOMAIN + model_bytes).digest())
                if (
                    acceptance["final_model_digest"] != digest
                    or acceptance["sample_count"] != len(participant.trainset)
                    or acceptance["client_id"] != client_id
                    or acceptance["round_id"] != expected_round
                ):
                    raise ValueError("verified digest or weight mismatch")
                values = torch.from_numpy(
                    np.frombuffer(model_bytes, dtype="<f4").copy()
                )
                offset = 0
                update = {}
                for name, old in server.global_model.named_parameters():
                    end = offset + old.numel()
                    update[name] = (
                        values[offset:end].reshape_as(old) - old.detach().cpu()
                    )
                    if not torch.isfinite(update[name]).all():
                        raise ValueError("nonfinite model delta")
                    offset = end
                verified[client_id] = update
                accepted_models.append(
                    {
                        "client_id": client_id,
                        "sample_count": acceptance["sample_count"],
                        "final_model_digest": digest,
                    }
                )
            except subprocess.CalledProcessError:
                rejected[client_id] = "epoch verifier rejected submission"
            except (OSError, KeyError, TypeError, ValueError):
                rejected[client_id] = "invalid proof submission"
    accepted_bytes = bytearray(b"zk-audit-fl/fedavg/accepted/v1")
    accepted_bytes.extend(struct.pack("<Q", len(accepted_models)))
    for item in accepted_models:
        accepted_bytes.extend(
            struct.pack("<QI", item["client_id"], item["sample_count"])
        )
        accepted_bytes.extend(item["final_model_digest"])
    audit = {
        "run_id": next(iter(plans.values()))["run_id"] if plans else None,
        "round_id": expected_round,
        "base_digest": list(hashlib.sha256(_MODEL_DOMAIN + old_bytes).digest()),
        "accepted_digest": list(hashlib.sha256(accepted_bytes).digest()),
        "accepted_models": accepted_models,
    }
    return verified, rejected, audit


def model_digest(model):
    return list(hashlib.sha256(_MODEL_DOMAIN + _pack_model(model)).digest())


def register_dataset(client_id, version, samples):
    """Match the Rust guest's enrollment encoding and preserve input slot order."""
    version = hashlib.sha256(version.encode()).digest()
    count = len(samples)
    if not 1 <= count <= 2**20:
        raise ValueError("invalid enrollment size")
    prefix = b"zk-audit-fl/mnist-dataset/"
    leaves = []
    seen = set()
    for slot, sample in enumerate(samples):
        index, label, pixels = sample["index"], sample["label"], bytes(sample["pixels"])
        if index in seen or len(pixels) != 784 or not 0 <= label < 10:
            raise ValueError("invalid enrollment sample")
        seen.add(index)
        envelope = struct.pack("<I", slot) + struct.pack("<QB", index, label)
        leaves.append(
            hashlib.sha256(
                prefix
                + b"leaf/v1"
                + struct.pack("<Q", client_id)
                + version
                + envelope
                + pixels
            ).digest()
        )
    width = 1 << (count - 1).bit_length()
    leaves.extend([hashlib.sha256(prefix + b"padding/v1").digest()] * (width - count))
    while len(leaves) > 1:
        leaves = [
            hashlib.sha256(prefix + b"node/v1" + left + right).digest()
            for left, right in zip(leaves[::2], leaves[1::2])
        ]
    return {
        "client_id": client_id,
        "version": list(version),
        "root": list(leaves[0]),
        "sample_count": count,
    }


def round_plan(server, run_id, enrollment):
    """Build the next client plan from the trusted registration and global state."""
    import random

    if len(run_id) != 32:
        raise ValueError("run_id must contain 32 bytes")
    round_id = server.current_round + 1
    seed = hashlib.sha256(
        run_id + struct.pack("<QQ", round_id, enrollment["client_id"])
    ).digest()
    rng = random.Random(seed)
    epochs = []
    for _ in range(server.args.local_epochs):
        slots = list(range(enrollment["sample_count"]))
        rng.shuffle(slots)
        epochs.append(slots)
    initial_state = hashlib.sha256(
        _STATE_DOMAIN + b"\0" + _pack_model(server.global_model)
    ).digest()
    return {
        "run_id": list(run_id),
        "round_id": round_id,
        "enrollment": enrollment,
        "initial_state": list(initial_state),
        "epochs": epochs,
        "batch_size": server.args.batch_size,
        "learning_rate_bits": _float_bits(server.args.learning_rate),
        "momentum_bits": _float_bits(server.args.momentum),
        "weight_decay_bits": _float_bits(server.args.weight_decay),
    }
