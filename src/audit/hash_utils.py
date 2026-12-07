'''Hash utilities for ZK-Audit FL.

Provides functions for computing various hashes used in the audit system:
- Sample hashes
- Model hashes
- Update hashes
- Statement hashes
'''

import hashlib
import io
import torch
import time
from typing import Dict, Any


def generate_sample_hash(
    image_bytes: bytes, label: int, client_id: int, sample_index: int
) -> str:
    """Generate hash for a single sample.

    Hash = SHA256(image_bytes || label || client_id || sample_index)

    Args:
        image_bytes: Raw image bytes
        label: Sample label
        client_id: Client identifier
        sample_index: Index within client's dataset

    Returns:
        Hex string of the hash
    """

    data = f'{image_bytes.hex()}:{label}:{client_id}:{sample_index}'
    return hashlib.sha256(data.encode()).hexdigest()


def compute_model_hash(model_state_dict: Dict[str, torch.Tensor]) -> str:
    """Compute hash of a model's state dict.

    Args:
        model_state_dict: Model state dictionary

    Returns:
        Hex string of SHA256 hash
    """

    buffer = io.BytesIO()
    cpu_state = {k: v.detach().cpu() for k, v in model_state_dict.items()}
    torch.save(cpu_state, buffer)
    return hashlib.sha256(buffer.getvalue()).hexdigest()


def compute_update_hash(update: Dict[str, torch.Tensor]) -> str:
    '''Compute hash of model update (delta).

    Args:
        update: Dictionary of parameter updates

    Returns:
        Hex string of SHA256 hash
    '''

    buffer = io.BytesIO()
    torch.save(update, buffer)
    return hashlib.sha256(buffer.getvalue()).hexdigest()


def compute_statement_hash(
    client_id: int,
    round_id: int,
    state_commit: str,
    model_hash: str,
    dataset_root: str,
    bloom_root: str,
    subset_commit: str,
    update_hash: str,
    train_config_hash: str,
) -> str:
    """Compute statement hash binding all training evidence.

    statement_hash = SHA256(
        client_id ||
        round_id ||
        state_commit ||
        model_hash ||
        dataset_root ||
        bloom_root ||
        subset_commit ||
        update_hash ||
        train_config_hash
    )

    Args:
        client_id: Client identifier
        round_id: Training round number
        state_commit: Global state commitment
        model_hash: Hash of global model
        dataset_root: Client's dataset Merkle root
        bloom_root: Client's Bloom filter root
        subset_commit: Subset commitment for this round
        update_hash: Hash of model update
        train_config_hash: Hash of training configuration

    Returns:
        Hex string of the statement hash
    """

    data = f'{client_id}:{round_id}:{state_commit}:{model_hash}:{dataset_root}:{bloom_root}:{subset_commit}:{update_hash}:{train_config_hash}'
    return hashlib.sha256(data.encode()).hexdigest()


def compute_proof_record(
    client_id: int,
    round_id: int,
    statement_hash: str,
    update_hash: str,
    subset_commit: str,
    receipt: str,
) -> str:
    '''Compute proof record.

    proof_record = SHA256(
        client_id ||
        round_id ||
        statement_hash ||
        update_hash ||
        subset_commit ||
        receipt
    )

    Args:
        client_id: Client identifier
        round_id: Training round number
        statement_hash: Statement hash
        update_hash: Update hash
        subset_commit: Subset commitment
        receipt: Verifier receipt (signature)

    Returns:
        Hex string of the proof record
    '''

    data = f'{client_id}:{round_id}:{statement_hash}:{update_hash}:{subset_commit}:{receipt}'
    return hashlib.sha256(data.encode()).hexdigest()


def compute_train_config_hash(
    learning_rate: float,
    batch_size: int,
    epochs: int,
    optimizer: str,
    additional_params: Dict[str, Any] = None,
) -> str:
    '''Compute hash of training configuration.

    Args:
        learning_rate: Learning rate
        batch_size: Batch size
        epochs: Number of epochs
        optimizer: Optimizer name
        additional_params: Additional hyperparameters

    Returns:
        Hex string of the config hash
    '''

    config_str = f'lr={learning_rate}:bs={batch_size}:ep={epochs}:opt={optimizer}'
    if additional_params:
        config_str += ':' + ':'.join(
            [f'{k}={v}' for k, v in sorted(additional_params.items())]
        )
    return hashlib.sha256(config_str.encode()).hexdigest()


def verify_update_consistency(
    update: Dict[str, torch.Tensor], claimed_hash: str
) -> bool:
    '''Verify that an update matches its claimed hash.

    Args:
        update: Model update dictionary
        claimed_hash: Claimed hash value

    Returns:
        True if hash matches, False otherwise
    '''

    actual_hash = compute_update_hash(update)
    return actual_hash == claimed_hash


def compute_aggregation_certificate_proof(
    accepted_proof_records: list,
    update_root: str,
    old_model_hash: str,
    new_model_hash: str,
) -> str:
    '''Compute proof for aggregation certificate.

    This creates a hash binding all accepted proof records and the aggregation result.

    Args:
        accepted_proof_records: List of accepted proof record hashes
        update_root: Merkle root of all accepted updates
        old_model_hash: Hash of model before aggregation
        new_model_hash: Hash of model after aggregation

    Returns:
        Hex string of the certificate proof
    '''

    sorted_proofs = sorted(accepted_proof_records)
    data = f'{":".join(sorted_proofs)}:{update_root}:{old_model_hash}:{new_model_hash}:{int(time.time())}'
    return hashlib.sha256(data.encode()).hexdigest()


def hash_to_int(hash_hex: str, bit_length: int = 256) -> int:
    '''Convert a hex hash to integer (for cryptographic operations).

    Args:
        hash_hex: Hexadecimal hash string
        bit_length: Desired bit length

    Returns:
        Integer representation
    '''

    hash_int = int(hash_hex, 16)
    return hash_int & (1 << bit_length) - 1
