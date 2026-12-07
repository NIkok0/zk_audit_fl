'''Blockchain ledger client for ZK-Audit FL.

Provides interface to Ethereum blockchain for proof record submission and verification.
'''

import json
import time
from typing import Dict, List, Optional, Callable
from dataclasses import dataclass


@dataclass
class GasMetrics:
    '''Gas metrics for a transaction.'''

    gas_used: int
    gas_price: int
    tx_hash: str
    function_name: str
    block_number: int
    timestamp: float

    def cost_eth(self) -> float:
        '''Calculate transaction cost in ETH.'''

        return self.gas_used * self.gas_price / 1e18


class LedgerClient:
    '''Client for interacting with the ZK-Audit FL smart contract.

    This is a placeholder for real blockchain integration.
    Install web3 and eth-account to use: pip install web3 eth-account
    '''

    def __init__(
        self,
        provider_url: str = 'http://localhost:8545',
        private_key: Optional[str] = None,
        contract_address: Optional[str] = None,
        contract_abi_path: Optional[str] = None,
    ):
        '''Initialize ledger client.

        Args:
            provider_url: Ethereum node URL
            private_key: Private key for signing transactions
            contract_address: Deployed contract address
            contract_abi_path: Path to contract ABI JSON file
        '''

        raise NotImplementedError(
            'Real blockchain client requires web3 and eth-account. Please install: pip install web3 eth-account'
        )


class MockLedgerClient:
    '''Mock ledger client for testing without blockchain.

    Simulates all blockchain operations locally without external dependencies.
    '''

    def __init__(self):
        '''Initialize mock client.'''

        self.participants = {}
        self.rounds = {}
        self.proof_records = {}
        self.gas_metrics = []
        self.tx_counter = 0
        print(
            f'{self._get_time()} MockLedgerClient initialized (no blockchain connection needed)'
        )

    def _get_time(self) -> str:
        '''Get formatted timestamp.'''

        return time.strftime('[%Y-%m-%d %H:%M:%S]', time.localtime())

    def register_participant(
        self, client_id: int, dataset_root: str, bloom_root: str
    ) -> Dict:
        '''Mock register participant.'''

        self.tx_counter += 1
        self.participants[client_id] = {
            'dataset_root': dataset_root,
            'bloom_root': bloom_root,
            'address': f'0x{client_id:040x}',
        }
        metric = {
            'function': 'registerParticipant',
            'gas_used': 50000,
            'gas_price': 20000000000,
            'tx_hash': f'0xmock{self.tx_counter:064x}',
            'block_number': self.tx_counter,
            'timestamp': time.time(),
        }
        self.gas_metrics.append(metric)
        print(f'{self._get_time()} [MOCK] Participant {client_id} registered')
        return {
            'success': True,
            'tx_hash': metric['tx_hash'],
            'gas_used': metric['gas_used'],
            'cost_eth': 0.0,
        }

    def publish_round(
        self, round_id: int, model_hash: str, train_config_hash: str, state_commit: str
    ) -> Dict:
        '''Mock publish round.'''

        self.tx_counter += 1
        self.rounds[round_id] = {
            'model_hash': model_hash,
            'state_commit': state_commit,
            'finalized': False,
            'accepted_records': set(),
        }
        metric = {
            'function': 'publishRound',
            'gas_used': 60000,
            'gas_price': 20000000000,
            'tx_hash': f'0xmock{self.tx_counter:064x}',
            'block_number': self.tx_counter,
            'timestamp': time.time(),
        }
        self.gas_metrics.append(metric)
        print(f'{self._get_time()} [MOCK] Round {round_id} published')
        return {
            'success': True,
            'tx_hash': metric['tx_hash'],
            'gas_used': metric['gas_used'],
            'cost_eth': 0.0,
        }

    def submit_proof_record(
        self,
        round_id: int,
        client_id: int,
        statement_hash: str,
        update_hash: str,
        subset_commit: str,
        receipt: str,
    ) -> Dict:
        '''Mock submit proof record.'''

        self.tx_counter += 1
        if round_id not in self.proof_records:
            self.proof_records[round_id] = {}
        for record in self.proof_records[round_id].values():
            if record['client_id'] == client_id:
                return {
                    'success': False,
                    'error': 'Duplicate submission',
                    'gas_used': 30000,
                }
        record_hash = f'record_{round_id}_{client_id}'
        self.proof_records[round_id][record_hash] = {
            'client_id': client_id,
            'statement_hash': statement_hash,
            'update_hash': update_hash,
            'subset_commit': subset_commit,
        }
        if round_id in self.rounds:
            self.rounds[round_id]['accepted_records'].add(client_id)
        metric = {
            'function': 'submitProofRecord',
            'gas_used': 80000,
            'gas_price': 20000000000,
            'tx_hash': f'0xmock{self.tx_counter:064x}',
            'block_number': self.tx_counter,
            'timestamp': time.time(),
        }
        self.gas_metrics.append(metric)
        print(
            f'{self._get_time()} [MOCK] Proof record submitted for client {client_id}, round {round_id}'
        )
        return {
            'success': True,
            'tx_hash': metric['tx_hash'],
            'gas_used': metric['gas_used'],
            'cost_eth': 0.0,
        }

    def submit_aggregation_certificate(
        self,
        round_id: int,
        accepted_proof_root: str,
        update_root: str,
        old_model_hash: str,
        new_model_hash: str,
        agg_signature: str,
    ) -> Dict:
        '''Mock submit aggregation certificate.'''

        self.tx_counter += 1
        metric = {
            'function': 'submitAggregationCertificate',
            'gas_used': 70000,
            'gas_price': 20000000000,
            'tx_hash': f'0xmock{self.tx_counter:064x}',
            'block_number': self.tx_counter,
            'timestamp': time.time(),
        }
        self.gas_metrics.append(metric)
        print(
            f'{self._get_time()} [MOCK] Aggregation certificate submitted for round {round_id}'
        )
        return {
            'success': True,
            'tx_hash': metric['tx_hash'],
            'gas_used': metric['gas_used'],
            'cost_eth': 0.0,
        }

    def finalize_round(self, round_id: int) -> Dict:
        '''Mock finalize round.'''

        self.tx_counter += 1
        if round_id in self.rounds:
            self.rounds[round_id]['finalized'] = True
        metric = {
            'function': 'finalizeRound',
            'gas_used': 50000,
            'gas_price': 20000000000,
            'tx_hash': f'0xmock{self.tx_counter:064x}',
            'block_number': self.tx_counter,
            'timestamp': time.time(),
        }
        self.gas_metrics.append(metric)
        print(f'{self._get_time()} [MOCK] Round {round_id} finalized')
        return {
            'success': True,
            'tx_hash': metric['tx_hash'],
            'gas_used': metric['gas_used'],
            'cost_eth': 0.0,
        }

    def get_gas_metrics(self) -> List[Dict]:
        '''Get mock gas metrics.'''

        return self.gas_metrics

    def get_gas_summary(self) -> Dict:
        '''Get mock gas summary.'''

        from collections import defaultdict

        summary = defaultdict((lambda: {'count': 0, 'total_gas': 0}))
        for m in self.gas_metrics:
            summary[m['function']]['count'] += 1
            summary[m['function']]['total_gas'] += m['gas_used']
        return {
            func: {
                'count': data['count'],
                'avg_gas': data['total_gas'] / data['count'],
                'total_gas': data['total_gas'],
            }
            for func, data in summary.items()
        }

    def is_connected(self) -> bool:
        '''Always connected.'''

        return True
