'''Federated Learning Server with ZK-Audit support.

Extends standard FedAvg server with audit and blockchain integration.
'''

import argparse
import copy
import random
import time
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from src.fl.models import init_model
from src.utils.fed_utils import get_dataset, get_time, TensorDataset
from src.utils.metrics_collector import get_metrics_collector
from src.audit.hash_utils import compute_model_hash, compute_train_config_hash
from src.audit.commitment import StateCommitment, AggregationCommitment
from src.audit.proof_record import ProofRecordManager
from src.audit.receipt import Verifier
from src.blockchain.ledger_client import MockLedgerClient

try:
    from src.blockchain.real_ledger_client import RealLedgerClient, HAS_WEB3
except ImportError:
    HAS_WEB3 = False
    RealLedgerClient = None


class ZKAuditServer:
    '''Federated Learning Server with ZK-Audit support.'''

    def __init__(self, args):
        '''Initialize ZK-Audit FL server.

        Args:
            args: Configuration arguments
        '''

        self.args = args
        self.device = args.device
        self.dataset = args.dataset
        self._load_dataset()
        self.global_model = init_model(
            args.model, self.channel, self.num_classes, self.im_size
        ).to(self.device)
        self.current_round = 0
        self.client_instances = {}
        self.round_history = []
        self.state_commitment = StateCommitment()
        self.aggregation_commitment = AggregationCommitment()
        self.proof_record_manager = ProofRecordManager()
        self.verifier = None
        self.ledger = None
        self.accuracy_records = []
        self.loss_records = []
        self.malicious_clients = set()
        print(f'{get_time()} ZK-Audit Server initialized')
        print(f'{get_time()} Device: {self.device}')
        print(f'{get_time()} Model: {args.model}')
        print(f'{get_time()} Dataset: {self.dataset}')

    def _load_dataset(self):
        '''Load and prepare dataset.'''

        channel, im_size, num_classes, class_names, mean, std, dst_train, dst_test = (
            get_dataset(self.dataset, data_path=self.args.data_path)
        )
        self.channel = channel
        self.im_size = im_size
        self.num_classes = num_classes
        self.class_names = class_names
        self.dst_train = dst_train
        self.dst_test = dst_test
        self.test_loader = DataLoader(
            dst_test,
            batch_size=self.args.batch_size,
            shuffle=False,
            num_workers=self.args.num_workers,
            pin_memory=self.args.pin_memory,
        )

    def initialize_audit(
        self,
        verifier_private_key: Optional[str] = None,
        use_blockchain: bool = True,
        blockchain_url: str = 'http://localhost:8545',
    ):
        '''Initialize audit components.

        Args:
            verifier_private_key: Private key for verifier
            use_blockchain: Whether to use real blockchain
            blockchain_url: Blockchain node URL
        '''

        self.verifier = Verifier(verifier_private_key)
        print(f'{get_time()} Verifier initialized: {self.verifier.get_address()}')
        if use_blockchain:
            if not HAS_WEB3:
                print(
                    f'{get_time()} WARNING: Real blockchain requested but web3 not installed.'
                )
                print(f'{get_time()} Install: pip install web3 eth-account')
                print(f'{get_time()} Falling back to mock ledger')
                self.ledger = MockLedgerClient()
            else:
                try:
                    self.ledger = RealLedgerClient(provider_url=blockchain_url)
                    print(f'{get_time()} Blockchain connected: {blockchain_url}')
                    print(f'{get_time()} Using REAL EVM for gas measurement')
                except Exception as e:
                    print(f'{get_time()} Blockchain connection failed: {e}')
                    print(f'{get_time()} Using mock ledger')
                    self.ledger = MockLedgerClient()
        else:
            self.ledger = MockLedgerClient()
            print(f'{get_time()} Using mock ledger (simulated gas)')

    def register_clients(self, clients: List):
        '''Register clients and their dataset commitments.

        Args:
            clients: List of client instances
        '''

        collector = get_metrics_collector()
        for client in clients:
            self.client_instances[client.id] = client
            commitment_info = client.initialize_dataset_commitment()
            if self.ledger:
                result = self.ledger.register_participant(
                    client.id,
                    commitment_info['dataset_root'],
                    commitment_info['bloom_root'],
                )
                if result and result.get('success'):
                    collector.add_gas_metric(
                        operation='register_participant',
                        gas_used=result.get('gas_used', 0),
                        cost_eth=result.get('cost_eth', 0.0),
                        client_id=client.id,
                    )
        print(f'{get_time()} {len(clients)} clients registered')

    def set_malicious_clients(self, client_ids: List[int], attack_type: str):
        '''Mark clients as malicious for attack simulation.

        Args:
            client_ids: List of malicious client IDs
            attack_type: Type of attack to simulate
        '''

        self.malicious_clients = set(client_ids)
        for client_id in client_ids:
            if client_id in self.client_instances:
                client = self.client_instances[client_id]
                from src.fl.client import MaliciousClient

                malicious = MaliciousClient(
                    client.id,
                    client.device,
                    client.trainset,
                    client.testset,
                    attack_type,
                    client.batch_size,
                )
                malicious.dataset_root = client.dataset_root
                malicious.bloom_root = client.bloom_root
                malicious.sample_hashes = client.sample_hashes
                malicious.subset_commitment = client.subset_commitment
                self.client_instances[client_id] = malicious
        print(
            f'{get_time()} Malicious clients set: {client_ids} with {attack_type} attack'
        )

    def publish_round(self) -> str:
        '''Publish new round with current model hash.

        Returns:
            State commitment hash
        '''

        self.current_round += 1
        model_hash = compute_model_hash(self.global_model.state_dict())
        config_hash = compute_train_config_hash(
            self.args.learning_rate, self.args.batch_size, self.args.local_epochs, 'SGD'
        )
        state_commit = self.state_commitment.create_state_commit(
            self.current_round, model_hash, len(self.client_instances), 0
        )
        if self.ledger:
            result = self.ledger.publish_round(
                self.current_round, model_hash, config_hash, state_commit
            )
            if result and result.get('success'):
                collector = get_metrics_collector()
                collector.add_gas_metric(
                    operation='publish_round',
                    gas_used=result.get('gas_used', 0),
                    cost_eth=result.get('cost_eth', 0.0),
                    round_id=self.current_round,
                )
        print(f'{get_time()} Round {self.current_round} published')
        print(f'{get_time()} Model hash: {model_hash[:16]}...')
        return state_commit

    def execute_round(
        self, participant_ids: List[int], enable_audit: bool = True
    ) -> Dict:
        '''Execute one FL round with optional audit.

        Args:
            participant_ids: List of participant client IDs
            enable_audit: Whether to enable audit features

        Returns:
            Round results dictionary
        '''

        print(
            f'{get_time()} Round {self.current_round}: {len(participant_ids)} participants'
        )
        state_commit = self.publish_round()
        model_hash = compute_model_hash(self.global_model.state_dict())
        client_updates = {}
        accepted_clients = []
        rejected_clients = []
        for client_id in participant_ids:
            client = self.client_instances[client_id]
            if enable_audit and self.verifier:
                result = client.local_train_with_audit(
                    self.global_model,
                    self.args.local_epochs,
                    self.args.learning_rate,
                    self.args.weight_decay,
                    self.args.momentum,
                    self.current_round,
                    model_hash,
                )
                is_valid, rejection_reason = self._verify_client_update(
                    result, client_id
                )
                if is_valid:
                    statement_hash = result.get('statement_hash', '')
                    receipt_start = time.time()
                    receipt = self.verifier.generate_receipt(
                        statement_hash,
                        result['update_hash'],
                        result['subset_commit'],
                        state_commit,
                        self.current_round,
                    )
                    receipt_gen_time = time.time() - receipt_start
                    collector = get_metrics_collector()
                    collector.add_receipt_metric(
                        client_id=client_id,
                        round_id=self.current_round,
                        gen_time=receipt_gen_time,
                        verify_time=0,
                        proof_record_time=0,
                    )
                    proof_start = time.time()
                    proof_record = self.proof_record_manager.generate_proof_record(
                        client_id,
                        self.current_round,
                        statement_hash,
                        result['update_hash'],
                        result['subset_commit'],
                        receipt,
                    )
                    proof_time = time.time() - proof_start
                    collector.add_receipt_metric(
                        client_id=client_id,
                        round_id=self.current_round,
                        gen_time=0,
                        verify_time=0,
                        proof_record_time=proof_time,
                    )
                    if proof_record.get('status') == 'duplicate':
                        rejected_clients.append(
                            {'client_id': client_id, 'reason': 'duplicate_proof_record'}
                        )
                        continue
                    if self.ledger:
                        ledger_start = time.time()
                        ledger_result = self.ledger.submit_proof_record(
                            self.current_round,
                            client_id,
                            statement_hash,
                            result['update_hash'],
                            result['subset_commit'],
                            receipt,
                        )
                        ledger_time = time.time() - ledger_start
                        if ledger_result and ledger_result.get('success'):
                            collector = get_metrics_collector()
                            collector.add_gas_metric(
                                operation='submit_proof_record',
                                gas_used=ledger_result.get('gas_used', 0),
                                cost_eth=ledger_result.get('cost_eth', 0.0),
                                round_id=self.current_round,
                                client_id=client_id,
                            )
                            collector.add_time_breakdown(
                                round_id=self.current_round,
                                training_time=result.get('training_time', 0),
                                evidence_time=result.get('evidence_time', 0),
                                receipt_time=receipt_gen_time + proof_time,
                                ledger_time=ledger_time,
                            )
                        if ledger_result['success']:
                            self.proof_record_manager.mark_accepted(
                                proof_record['hash'], self.current_round, client_id
                            )
                            client_updates[client_id] = result['update']
                            accepted_clients.append(client_id)
                        else:
                            rejected_clients.append(
                                {
                                    'client_id': client_id,
                                    'reason': ledger_result.get(
                                        'error', 'ledger_rejection'
                                    ),
                                }
                            )
                    else:
                        client_updates[client_id] = result['update']
                        accepted_clients.append(client_id)
                else:
                    self.proof_record_manager.mark_rejected(
                        result.get('update_hash', ''),
                        self.current_round,
                        rejection_reason,
                    )
                    rejected_clients.append(
                        {'client_id': client_id, 'reason': rejection_reason}
                    )
            else:
                update = client.local_train_baseline(
                    self.global_model,
                    self.args.local_epochs,
                    self.args.learning_rate,
                    self.args.weight_decay,
                    self.args.momentum,
                )
                client_updates[client_id] = update
                accepted_clients.append(client_id)
        if client_updates:
            self._aggregate_updates(client_updates, accepted_clients, model_hash)
        if self.ledger and enable_audit:
            self._finalize_round(accepted_clients)
        test_acc, test_loss = self._test_global_model()
        self.accuracy_records.append(test_acc)
        self.loss_records.append(test_loss)
        round_result = {
            'round': self.current_round,
            'accuracy': test_acc,
            'loss': test_loss,
            'accepted': len(accepted_clients),
            'rejected': len(rejected_clients),
            'participants': participant_ids,
        }
        self.round_history.append(round_result)
        print(
            f'{get_time()} Round {self.current_round} complete: Acc={test_acc:.4f}, Accepted={len(accepted_clients)}, Rejected={len(rejected_clients)}'
        )
        return round_result

    def execute_proven_round(self, verifier, image_id, plans, submissions):
        """Aggregate only client models proven against server-owned epoch plans."""
        from src.fl.proven_round import model_digest, verify_updates

        updates, rejected, audit = verify_updates(self, verifier, image_id, plans, submissions)
        old_model_hash = compute_model_hash(self.global_model.state_dict())
        self.publish_round()
        accepted = list(updates)
        if accepted:
            self._aggregate_updates(updates, accepted, old_model_hash)
        audit['result_digest'] = model_digest(self.global_model)
        return {'round': self.current_round, 'accepted': accepted, 'rejected': rejected, 'audit': audit}

    def _verify_client_update(self, result: Dict, client_id: int) -> Tuple[bool, str]:
        '''Verify client update against various attacks.

        Args:
            result: Client update result
            client_id: Client identifier

        Returns:
            Tuple of (is_valid, rejection_reason)
        '''

        collector = get_metrics_collector()
        if result.get('is_attack') and result.get('attack_type') == 'fake_update':
            from src.audit.bloom import BloomFilter

            bloom_query = self.client_instances[
                client_id
            ].subset_commitment.bloom_filter.query(result['subset_commit'])
            if not bloom_query[0]:
                collector.add_attack_detection(
                    round_id=self.current_round,
                    client_id=client_id,
                    attack_type='fake_update',
                    detected=True,
                    rejection_reason='subset not in Bloom filter',
                )
                collector.add_slash_reward_event(
                    round_id=self.current_round,
                    client_id=client_id,
                    event_type='slash',
                    reason='fake_update detected',
                )
                return (False, 'fake_update: subset not in Bloom filter')
        current_model_hash = compute_model_hash(self.global_model.state_dict())
        if (
            result.get('actual_model_hash')
            and result['actual_model_hash'] != current_model_hash
        ):
            collector.add_attack_detection(
                round_id=self.current_round,
                client_id=client_id,
                attack_type='stale_model_replay',
                detected=True,
                rejection_reason='model hash mismatch',
            )
            collector.add_slash_reward_event(
                round_id=self.current_round,
                client_id=client_id,
                event_type='slash',
                reason='stale_model_replay detected',
            )
            return (False, 'stale_model_replay: model hash mismatch')
        bloom_check = self.client_instances[
            client_id
        ].subset_commitment.bloom_filter.query(result['subset_commit'])
        if not bloom_check[0]:
            collector.add_attack_detection(
                round_id=self.current_round,
                client_id=client_id,
                attack_type='uncommitted_subset',
                detected=True,
                rejection_reason='Bloom filter check failed',
            )
            collector.add_slash_reward_event(
                round_id=self.current_round,
                client_id=client_id,
                event_type='slash',
                reason='uncommitted_subset detected',
            )
            return (False, 'uncommitted_subset: Bloom filter check failed')
        if self.proof_record_manager.check_duplicate(client_id, self.current_round):
            collector.add_attack_detection(
                round_id=self.current_round,
                client_id=client_id,
                attack_type='duplicate_proof_record',
                detected=True,
                rejection_reason='already submitted',
            )
            return (False, 'duplicate_proof_record: already submitted')
        if result.get('is_attack'):
            collector.add_attack_detection(
                round_id=self.current_round,
                client_id=client_id,
                attack_type=result.get('attack_type', 'unknown'),
                detected=False,
                rejection_reason='passed verification',
            )
        return (True, '')

    def _aggregate_updates(
        self,
        client_updates: Dict[int, Dict],
        accepted_clients: List[int],
        old_model_hash: str,
    ):
        '''Aggregate client updates.

        Args:
            client_updates: Dictionary of client updates
            accepted_clients: List of accepted client IDs
            old_model_hash: Hash of model before aggregation
        '''

        weights = torch.tensor(
            [len(self.client_instances[cid].trainset) for cid in accepted_clients],
            dtype=torch.float32,
        )
        weights = weights / weights.sum()
        avg_state_dict = copy.deepcopy(list(client_updates.values())[0])
        for key in avg_state_dict:
            avg_state_dict[key] = 0
            for i, cid in enumerate(accepted_clients):
                avg_state_dict[key] += client_updates[cid][key] * weights[i]
        global_state = self.global_model.state_dict()
        for key in global_state:
            global_state[key] = global_state[key] + avg_state_dict[key].to(
                global_state[key].device, dtype=global_state[key].dtype
            )
        self.global_model.load_state_dict(global_state)
        new_model_hash = compute_model_hash(self.global_model.state_dict())
        update_hashes = [
            compute_model_hash(client_updates[cid]) for cid in accepted_clients
        ]
        accepted_root = self.proof_record_manager.compute_accepted_root(
            self.current_round
        )
        agg_cert = self.aggregation_commitment.create_aggregation_commit(
            self.current_round,
            accepted_clients,
            update_hashes,
            old_model_hash,
            new_model_hash,
        )
        if self.ledger:
            result = self.ledger.submit_aggregation_certificate(
                self.current_round,
                accepted_root or bytes(32).hex(),
                self._compute_update_root(update_hashes),
                old_model_hash,
                new_model_hash,
                agg_cert,
            )
            if result and result.get('success'):
                collector = get_metrics_collector()
                collector.add_gas_metric(
                    operation='submit_aggregation_certificate',
                    gas_used=result.get('gas_used', 0),
                    cost_eth=result.get('cost_eth', 0.0),
                    round_id=self.current_round,
                )

    def _compute_update_root(self, update_hashes: List[str]) -> str:
        '''Compute Merkle root of updates.'''

        if not update_hashes:
            return bytes(32).hex()
        import hashlib

        hashes = [bytes.fromhex(h.replace('0x', '')) for h in update_hashes]
        while len(hashes) > 1:
            next_level = []
            for i in range(0, len(hashes), 2):
                left = hashes[i]
                right = hashes[i + 1] if i + 1 < len(hashes) else left
                combined = hashlib.sha256(left + right).digest()
                next_level.append(combined)
            hashes = next_level
        return hashes[0].hex()

    def _finalize_round(self, accepted_clients: List[int]):
        '''Finalize round on blockchain.'''

        collector = get_metrics_collector()
        if self.ledger:
            result = self.ledger.finalize_round(self.current_round)
            if result and result.get('success'):
                collector.add_gas_metric(
                    operation='finalize_round',
                    gas_used=result.get('gas_used', 0),
                    cost_eth=result.get('cost_eth', 0.0),
                    round_id=self.current_round,
                )
        for client_id in accepted_clients:
            collector.add_slash_reward_event(
                round_id=self.current_round,
                client_id=client_id,
                event_type='reward',
                reason='valid update accepted',
            )

    def _test_global_model(self) -> Tuple[float, float]:
        '''Test global model on test set.

        Returns:
            Tuple of (accuracy, loss)
        '''

        self.global_model.eval()
        correct = 0
        total_loss = 0
        num_batches = 0
        loss_fn = torch.nn.CrossEntropyLoss()
        with torch.no_grad():
            for X, y in self.test_loader:
                X, y = X.to(self.device), y.to(self.device)
                pred = self.global_model(X)
                loss = loss_fn(pred, y)
                total_loss += loss.item()
                correct += (pred.argmax(1) == y).sum().item()
                num_batches += 1
        accuracy = correct / len(self.test_loader.dataset)
        avg_loss = total_loss / num_batches
        return accuracy, avg_loss

    def get_audit_stats(self) -> Dict:
        '''Get audit statistics.'''

        stats = {
            'proof_record_stats': self.proof_record_manager.get_stats(),
            'gas_summary': self.ledger.get_gas_summary() if self.ledger else {},
        }
        return stats

    def save_results(self, output_dir: str = 'results'):
        '''Save experiment results.

        Args:
            output_dir: Output directory path
        '''

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        results_df = pd.DataFrame(
            {
                'round': range(1, len(self.accuracy_records) + 1),
                'accuracy': self.accuracy_records,
                'loss': self.loss_records,
            }
        )
        results_df.to_csv(
            output_path / f'training_{self.args.dataset}.csv', index=False
        )
        audit_stats = self.get_audit_stats()
        with open(output_path / f'audit_stats_{self.args.dataset}.json', 'w') as f:
            import json

            json.dump(audit_stats, f, indent=2)
        print(f'{get_time()} Results saved to {output_path}')


def parse_args():
    '''Parse command line arguments.'''

    parser = argparse.ArgumentParser(description='ZK-Audit FL Server')
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument(
        '--gpu_ids', type=str, default='0', help='Comma-separated GPU IDs'
    )
    parser.add_argument('--data_path', type=str, default='data')
    parser.add_argument(
        '--dataset',
        type=str,
        default='MNIST',
        choices=['MNIST', 'FashionMNIST', 'CIFAR10'],
    )
    parser.add_argument(
        '--model', type=str, default='MNIST_CNN', help='Model architecture'
    )
    parser.add_argument('--num_clients', type=int, default=20)
    parser.add_argument('--rounds', type=int, default=30)
    parser.add_argument('--local_epochs', type=int, default=1)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--learning_rate', type=float, default=0.01)
    parser.add_argument('--weight_decay', type=float, default=0.001)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument(
        '--enable_audit', action='store_true', help='Enable audit features'
    )
    parser.add_argument('--blockchain_url', type=str, default='http://localhost:8545')
    parser.add_argument(
        '--use_mock_ledger',
        action='store_true',
        help='Use mock ledger instead of real blockchain',
    )
    parser.add_argument(
        '--attack_type',
        type=str,
        default=None,
        help='Attack type for malicious clients',
    )
    parser.add_argument(
        '--malicious_ratio', type=float, default=0.0, help='Ratio of malicious clients'
    )
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--pin_memory', action='store_true')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    server = ZKAuditServer(args)
    if args.enable_audit:
        server.initialize_audit(
            use_blockchain=not args.use_mock_ledger, blockchain_url=args.blockchain_url
        )
    print('Server setup complete')
