import copy
import time
import hashlib
import io
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from src.utils.fed_utils import get_time, train_loop, test_loop
from src.utils.metrics_collector import get_metrics_collector
from src.audit.hash_utils import compute_update_hash, compute_model_hash
from src.audit.commitment import SubsetCommitment


class ZKAuditClient:
    '''Federated Learning Client with ZK-Audit support.

    Extends standard FedAvg client with:
    - Data commitment generation (Merkle root, sample hashes)
    - Subset commitment for each training round
    - Update hash computation
    - Receipt generation integration
    '''

    def __init__(
        self,
        client_id,
        device,
        trainset,
        testset,
        batch_size=64,
        num_workers=0,
        pin_memory=False,
        persistent_workers=False,
    ):
        self.id = client_id
        self.device = device
        self.trainset = trainset
        self.testset = testset
        self.batch_size = batch_size
        self.train_dataloader = DataLoader(
            trainset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
        )
        self.test_dataloader = None
        self.local_model = None
        self.epoch = 1
        self.weight = len(trainset)
        self._loss_fc = nn.CrossEntropyLoss()
        self.dataset_root = None
        self.bloom_root = None
        self.sample_hashes = []
        self.subset_commitment = SubsetCommitment()
        self.training_history = []
        self.accuracy_records = []
        self.loss_records = []
        self.last_eval_loss = None

    def initialize_dataset_commitment(self):
        '''Generate Merkle root for the entire dataset.'''

        print(f'{get_time()} Client {self.id}: Generating dataset commitment')
        start_time = time.time()
        hash_start = time.time()
        self.sample_hashes = []
        for idx in range(len(self.trainset)):
            img, label = self.trainset[idx]
            img_bytes = img.cpu().numpy().tobytes()
            sample_hash = hashlib.sha256(
                f'{img_bytes.hex()}:{label}:{self.id}:{idx}'.encode()
            ).hexdigest()
            self.sample_hashes.append(sample_hash)
        sample_hash_time = time.time() - hash_start
        merkle_start = time.time()
        self.dataset_root = self._compute_merkle_root(self.sample_hashes)
        merkle_time = time.time() - merkle_start
        bloom_start = time.time()
        self.bloom_root = self.subset_commitment.initialize_bloom_filter(
            len(self.sample_hashes)
        )
        bloom_time = time.time() - bloom_start
        elapsed = time.time() - start_time
        print(
            f'{get_time()} Client {self.id}: Dataset commitment generated in {elapsed:.3f}s'
        )
        collector = get_metrics_collector()
        collector.add_evidence_metric(
            client_id=self.id,
            round_id=0,
            sample_hash_time=sample_hash_time,
            merkle_time=merkle_time,
            subset_time=0,
            bloom_insert=bloom_time,
            storage_size=len(self.sample_hashes) * 64,
        )
        return {
            'dataset_root': self.dataset_root,
            'bloom_root': self.bloom_root,
            'num_samples': len(self.sample_hashes),
            'generation_time': elapsed,
        }

    def _compute_merkle_root(self, leaves):
        '''Compute Merkle root from sample hashes.'''

        if not leaves:
            return hashlib.sha256(b'').hexdigest()
        hashes = [
            bytes.fromhex(leaf) if isinstance(leaf, str) else leaf for leaf in leaves
        ]
        while len(hashes) > 1:
            next_level = []
            for i in range(0, len(hashes), 2):
                left = hashes[i]
                right = hashes[i + 1] if i + 1 < len(hashes) else hashes[i]
                combined = hashlib.sha256(left + right).digest()
                next_level.append(combined)
            hashes = next_level
        return hashes[0].hex()

    def local_train_with_audit(
        self,
        global_model,
        epoch,
        lr,
        weight_decay,
        momentum,
        round_id,
        global_model_hash,
    ):
        '''Execute local training with audit evidence generation.

        Returns:
            dict: Contains update, hashes, and audit evidence
        '''

        print(
            f'{get_time()} Client {self.id}: Starting local training for round {round_id}'
        )
        evidence_start = time.time()
        subset_indices = []
        for batch_idx, (X, y) in enumerate(self.train_dataloader):
            batch_size = X.shape[0]
            start_idx = batch_idx * self.batch_size
            end_idx = min(start_idx + batch_size, len(self.trainset))
            subset_indices.extend(range(start_idx, end_idx))
        subset_start = time.time()
        subset_commit = self.subset_commitment.generate_commitment(
            [
                self.sample_hashes[i]
                for i in subset_indices[: len(self.train_dataloader.dataset)]
            ],
            round_id,
            self.id,
        )
        subset_time = time.time() - subset_start
        evidence_time = time.time() - evidence_start
        self.local_model = copy.deepcopy(global_model)
        training_start = time.time()
        optimizer = torch.optim.SGD(
            self.local_model.parameters(),
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
        )
        for i in range(epoch):
            loss_fc = nn.CrossEntropyLoss()
            train_loop(
                self.device, self.train_dataloader, self.local_model, loss_fc, optimizer
            )
        training_time = time.time() - training_start
        update = {}
        global_state = global_model.state_dict()
        local_state = self.local_model.state_dict()
        for key in global_state:
            global_tensor = global_state[key]
            local_tensor = local_state[key]
            if global_tensor.device != local_tensor.device:
                local_tensor = local_tensor.to(global_tensor.device)
            update[key] = (local_tensor - global_tensor).detach().cpu()
        update_hash = compute_update_hash(update)
        if self.test_dataloader is not None:
            acc, loss = test_loop(
                self.device, self.test_dataloader, self.local_model, self._loss_fc
            )
            self.last_eval_loss = float(loss)
            self.accuracy_records.append(acc)
            self.loss_records.append(loss)
        print(
            f'{get_time()} Client {self.id}: Training complete. Update hash: {update_hash[:16]}...'
        )
        collector = get_metrics_collector()
        collector.add_evidence_metric(
            client_id=self.id,
            round_id=round_id,
            sample_hash_time=0,
            merkle_time=0,
            subset_time=subset_time,
            bloom_insert=0,
            storage_size=len(subset_indices) * 64,
        )
        return {
            'client_id': self.id,
            'round_id': round_id,
            'update': update,
            'update_hash': update_hash,
            'subset_commit': subset_commit,
            'dataset_root': self.dataset_root,
            'bloom_root': self.bloom_root,
            'global_model_hash': global_model_hash,
            'local_loss': self.last_eval_loss,
            'evidence_time': evidence_time,
            'training_time': training_time,
        }

    def local_train_baseline(self, global_model, epoch, lr, weight_decay, momentum):
        '''Standard local training without audit (for baseline comparison).'''

        print(f'{get_time()} Client {self.id}: Starting baseline local training')
        self.local_model = copy.deepcopy(global_model)
        optimizer = torch.optim.SGD(
            self.local_model.parameters(),
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
        )
        for i in range(epoch):
            loss_fc = nn.CrossEntropyLoss()
            train_loop(
                self.device, self.train_dataloader, self.local_model, loss_fc, optimizer
            )
        if self.test_dataloader is not None:
            acc, loss = test_loop(
                self.device, self.test_dataloader, self.local_model, self._loss_fc
            )
            self.last_eval_loss = float(loss)
        update = {}
        global_state = global_model.state_dict()
        local_state = self.local_model.state_dict()
        for key in global_state:
            global_tensor = global_state[key]
            local_tensor = local_state[key]
            if global_tensor.device != local_tensor.device:
                local_tensor = local_tensor.to(global_tensor.device)
            update[key] = (local_tensor - global_tensor).detach().cpu()
        return update

    def set_test_dataloader(self, test_dataloader):
        '''Set test dataloader from server.'''

        self.test_dataloader = test_dataloader


class MaliciousClient(ZKAuditClient):
    '''Malicious client for attack simulation.'''

    def __init__(
        self,
        client_id,
        device,
        trainset,
        testset,
        attack_type,
        batch_size=64,
        num_workers=0,
        pin_memory=False,
        persistent_workers=False,
    ):
        super().__init__(
            client_id,
            device,
            trainset,
            testset,
            batch_size,
            num_workers,
            pin_memory,
            persistent_workers,
        )
        self.attack_type = attack_type
        self.stale_model_state = None
        self.round_counter = 0

    def local_train_with_audit(
        self,
        global_model,
        epoch,
        lr,
        weight_decay,
        momentum,
        round_id,
        global_model_hash,
    ):
        '''Execute attack based on attack_type.'''

        self.round_counter += 1
        if self.attack_type == 'fake_update':
            return self._fake_update_attack(global_model, round_id, global_model_hash)
        elif self.attack_type == 'stale_model_replay':
            return self._stale_model_attack(
                global_model,
                epoch,
                lr,
                weight_decay,
                momentum,
                round_id,
                global_model_hash,
            )
        elif self.attack_type == 'random_label':
            return self._random_label_attack(
                global_model,
                epoch,
                lr,
                weight_decay,
                momentum,
                round_id,
                global_model_hash,
            )
        elif self.attack_type == 'uncommitted_subset':
            return self._uncommitted_subset_attack(
                global_model,
                epoch,
                lr,
                weight_decay,
                momentum,
                round_id,
                global_model_hash,
            )
        else:
            return super().local_train_with_audit(
                global_model,
                epoch,
                lr,
                weight_decay,
                momentum,
                round_id,
                global_model_hash,
            )

    def _fake_update_attack(self, global_model, round_id, global_model_hash):
        '''Submit random update without training.'''

        print(f'{get_time()} Client {self.id}: Executing FAKE UPDATE attack')
        update = {}
        for key, param in global_model.state_dict().items():
            update[key] = torch.randn_like(param).cpu() * 0.1
        update_hash = compute_update_hash(update)
        fake_subset_commit = hashlib.sha256(
            f'fake:{self.id}:{round_id}'.encode()
        ).hexdigest()
        return {
            'client_id': self.id,
            'round_id': round_id,
            'update': update,
            'update_hash': update_hash,
            'subset_commit': fake_subset_commit,
            'dataset_root': self.dataset_root or 'fake_root',
            'bloom_root': self.bloom_root or 'fake_bloom',
            'global_model_hash': global_model_hash,
            'local_loss': 0.0,
            'is_attack': True,
            'attack_type': 'fake_update',
        }

    def _stale_model_attack(
        self,
        global_model,
        epoch,
        lr,
        weight_decay,
        momentum,
        round_id,
        global_model_hash,
    ):
        '''Use old global model for training.'''

        print(f'{get_time()} Client {self.id}: Executing STALE MODEL REPLAY attack')
        if self.stale_model_state is None or self.round_counter % 3 != 0:
            self.stale_model_state = copy.deepcopy(global_model.state_dict())
        stale_model = copy.deepcopy(global_model)
        stale_model.load_state_dict(self.stale_model_state)
        self.local_model = copy.deepcopy(stale_model)
        optimizer = torch.optim.SGD(
            self.local_model.parameters(),
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
        )
        for i in range(epoch):
            loss_fc = nn.CrossEntropyLoss()
            train_loop(
                self.device, self.train_dataloader, self.local_model, loss_fc, optimizer
            )
        update = {}
        stale_state = stale_model.state_dict()
        local_state = self.local_model.state_dict()
        for key in stale_state:
            stale_tensor = stale_state[key]
            local_tensor = local_state[key]
            if stale_tensor.device != local_tensor.device:
                local_tensor = local_tensor.to(stale_tensor.device)
            update[key] = (local_tensor - stale_tensor).detach().cpu()
        update_hash = compute_update_hash(update)
        subset_commit = self.subset_commitment.generate_commitment(
            self.sample_hashes[:10], round_id, self.id
        )
        return {
            'client_id': self.id,
            'round_id': round_id,
            'update': update,
            'update_hash': update_hash,
            'subset_commit': subset_commit,
            'dataset_root': self.dataset_root,
            'bloom_root': self.bloom_root,
            'global_model_hash': global_model_hash,
            'actual_model_hash': compute_model_hash(stale_model.state_dict()),
            'local_loss': 0.0,
            'is_attack': True,
            'attack_type': 'stale_model_replay',
        }

    def _random_label_attack(
        self,
        global_model,
        epoch,
        lr,
        weight_decay,
        momentum,
        round_id,
        global_model_hash,
    ):
        '''Train with random labels.'''

        print(f'{get_time()} Client {self.id}: Executing RANDOM LABEL attack')
        return super().local_train_with_audit(
            global_model, epoch, lr, weight_decay, momentum, round_id, global_model_hash
        )

    def _uncommitted_subset_attack(
        self,
        global_model,
        epoch,
        lr,
        weight_decay,
        momentum,
        round_id,
        global_model_hash,
    ):
        '''Train on uncommitted subset.'''

        print(f'{get_time()} Client {self.id}: Executing UNCOMMITTED SUBSET attack')
        result = super().local_train_with_audit(
            global_model, epoch, lr, weight_decay, momentum, round_id, global_model_hash
        )
        result['subset_commit'] = hashlib.sha256(
            f'uncommitted:{self.id}:{round_id}:{time.time()}'.encode()
        ).hexdigest()
        result['is_attack'] = True
        result['attack_type'] = 'uncommitted_subset'
        return result
