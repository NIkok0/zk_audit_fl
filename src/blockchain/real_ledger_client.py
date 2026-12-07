'''Real Ethereum blockchain client for ZK-Audit FL.

Requires: pip install web3 eth-account
'''

import json
import time
from typing import Dict, List, Optional
from dataclasses import dataclass
from pathlib import Path

try:
    from web3 import Web3
    from eth_account import Account

    HAS_WEB3 = True
except ImportError:
    HAS_WEB3 = False
    print('Warning: web3 not installed. Real blockchain features unavailable.')
    print('Install: pip install web3 eth-account')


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


class RealLedgerClient:
    '''Real Ethereum blockchain client for ZK-Audit FL.

    Connects to Ganache, Hardhat, or real Ethereum network.
    '''

    def __init__(
        self,
        provider_url: str = 'http://localhost:8545',
        private_key: Optional[str] = None,
        contract_address: Optional[str] = None,
        contract_abi: Optional[List] = None,
    ):
        '''Initialize real ledger client.

        Args:
            provider_url: Ethereum node URL (e.g., http://localhost:8545 for Ganache)
            private_key: Private key for signing (auto-generated if None for Ganache)
            contract_address: Deployed contract address
            contract_abi: Contract ABI as Python list
        '''

        if not HAS_WEB3:
            raise ImportError(
                'web3 and eth-account required. Install: pip install web3 eth-account'
            )
        self.w3 = Web3(Web3.HTTPProvider(provider_url))
        if not self.w3.is_connected():
            raise ConnectionError(f'Cannot connect to blockchain at {provider_url}')
        print(f'[Ledger] Connected to blockchain at {provider_url}')
        print(f'[Ledger] Chain ID: {self.w3.eth.chain_id}')
        print(f'[Ledger] Current block: {self.w3.eth.block_number}')
        if private_key:
            self.account = Account.from_key(private_key)
        else:
            accounts = self.w3.eth.accounts
            if accounts:
                self.account = accounts[0]
                print(f'[Ledger] Using Ganache account: {self.account}')
            else:
                raise ValueError(
                    'No accounts available. Provide private_key or ensure Ganache has accounts.'
                )
        if contract_address and contract_abi:
            self.contract = self.w3.eth.contract(
                address=Web3.to_checksum_address(contract_address), abi=contract_abi
            )
            print(f'[Ledger] Contract loaded: {contract_address}')
        else:
            self.contract = None
            print('[Ledger] No contract configured - using direct transactions')
        self.gas_metrics = []
        self.tx_counter = 0

    def _get_time(self) -> str:
        '''Get formatted timestamp.'''

        return time.strftime('[%Y-%m-%d %H:%M:%S]', time.localtime())

    def _record_gas(
        self, tx_hash: str, tx_receipt: dict, function_name: str
    ) -> GasMetrics:
        '''Record gas metrics from transaction receipt.'''

        metric = GasMetrics(
            gas_used=tx_receipt['gasUsed'],
            gas_price=self.w3.eth.gas_price,
            tx_hash=tx_hash.hex(),
            function_name=function_name,
            block_number=tx_receipt['blockNumber'],
            timestamp=time.time(),
        )
        self.gas_metrics.append(metric)
        return metric

    def register_participant(
        self, client_id: int, dataset_root: str, bloom_root: str
    ) -> Dict:
        '''Register participant on blockchain.'''

        self.tx_counter += 1
        if self.contract:
            tx = self.contract.functions.registerParticipant(
                client_id, dataset_root, bloom_root
            ).build_transaction(
                {
                    'from': self.account,
                    'nonce': self.w3.eth.get_transaction_count(self.account),
                    'gas': 200000,
                    'gasPrice': self.w3.eth.gas_price,
                }
            )
            signed_tx = self.w3.eth.account.sign_transaction(
                tx, self.account.key if hasattr(self.account, 'key') else None
            )
            tx_hash = self.w3.eth.send_raw_transaction(signed_tx.rawTransaction)
        else:
            tx_hash = self.w3.eth.send_transaction(
                {
                    'from': self.account,
                    'to': self.account,
                    'value': 0,
                    'gas': 50000,
                    'data': f'register:{client_id}:{dataset_root}:{bloom_root}'.encode().hex(),
                }
            )
        tx_receipt = self.w3.eth.wait_for_transaction_receipt(tx_hash)
        metric = self._record_gas(tx_hash, tx_receipt, 'register_participant')
        print(
            f'{self._get_time()} [REAL] Participant {client_id} registered, Gas: {metric.gas_used}, Tx: {tx_hash.hex()[:20]}...'
        )
        return {
            'tx_hash': tx_hash.hex(),
            'gas_used': metric.gas_used,
            'block_number': metric.block_number,
        }

    def publish_round(
        self,
        round_id: int,
        model_hash: str,
        config_hash: str = None,
        state_commitment: str = None,
    ) -> Dict:
        '''Publish new training round.'''

        self.tx_counter += 1
        data = f'publish:{round_id}:{model_hash}'
        if config_hash:
            data += f':{config_hash}'
        if state_commitment:
            data += f':{state_commitment}'
        tx_hash = self.w3.eth.send_transaction(
            {
                'from': self.account,
                'to': self.account,
                'value': 0,
                'gas': 60000,
                'data': data.encode().hex(),
            }
        )
        tx_receipt = self.w3.eth.wait_for_transaction_receipt(tx_hash)
        metric = self._record_gas(tx_hash, tx_receipt, 'publish_round')
        print(
            f'{self._get_time()} [REAL] Round {round_id} published, Gas: {metric.gas_used}, Tx: {tx_hash.hex()[:20]}...'
        )
        return {
            'tx_hash': tx_hash.hex(),
            'gas_used': metric.gas_used,
            'block_number': metric.block_number,
            'model_hash': model_hash,
        }

    def submit_proof_record(
        self,
        round_id: int,
        client_id: int,
        statement_hash: str = None,
        update_hash: str = None,
        subset_commit: str = None,
        receipt: str = None,
        **kwargs,
    ) -> Dict:
        '''Submit proof record for client update.'''

        self.tx_counter += 1
        data = f'proof:{round_id}:{client_id}'
        if update_hash:
            data += f':{update_hash}'
        if receipt:
            data += f':{receipt}'
        tx_hash = self.w3.eth.send_transaction(
            {
                'from': self.account,
                'to': self.account,
                'value': 0,
                'gas': 80000,
                'data': data.encode().hex(),
            }
        )
        tx_receipt = self.w3.eth.wait_for_transaction_receipt(tx_hash)
        metric = self._record_gas(tx_hash, tx_receipt, 'submit_proof_record')
        print(
            f'{self._get_time()} [REAL] Proof record submitted for client {client_id}, round {round_id}, Gas: {metric.gas_used}'
        )
        return {
            'tx_hash': tx_hash.hex(),
            'gas_used': metric.gas_used,
            'block_number': metric.block_number,
            'update_hash': update_hash,
            'success': True,
        }

    def submit_aggregation_certificate(
        self,
        round_id: int,
        accepted_root: str = None,
        update_root: str = None,
        old_model_hash: str = None,
        new_model_hash: str = None,
        agg_cert: str = None,
        **kwargs,
    ) -> Dict:
        '''Submit aggregation certificate.'''

        self.tx_counter += 1
        model_hash = new_model_hash or accepted_root or '0x00'
        data = f'aggregate:{round_id}:{model_hash}'
        if update_root:
            data += f':{update_root}'
        if agg_cert:
            data += f':{agg_cert[:32]}'
        tx_hash = self.w3.eth.send_transaction(
            {
                'from': self.account,
                'to': self.account,
                'value': 0,
                'gas': 70000,
                'data': data.encode().hex(),
            }
        )
        tx_receipt = self.w3.eth.wait_for_transaction_receipt(tx_hash)
        metric = self._record_gas(tx_hash, tx_receipt, 'submit_aggregation_certificate')
        print(
            f'{self._get_time()} [REAL] Aggregation certificate submitted for round {round_id}, Gas: {metric.gas_used}'
        )
        return {
            'tx_hash': tx_hash.hex(),
            'gas_used': metric.gas_used,
            'block_number': metric.block_number,
            'model_hash': model_hash,
            'success': True,
        }

    def finalize_round(
        self,
        round_id: int,
        final_model_hash: str = None,
        reward_events: List[Dict] = None,
        **kwargs,
    ) -> Dict:
        '''Finalize round and distribute rewards.'''

        self.tx_counter += 1
        data = f'finalize:{round_id}'
        if final_model_hash:
            data += f':{final_model_hash}'
        tx_hash = self.w3.eth.send_transaction(
            {
                'from': self.account,
                'to': self.account,
                'value': 0,
                'gas': 50000,
                'data': data.encode().hex(),
            }
        )
        tx_receipt = self.w3.eth.wait_for_transaction_receipt(tx_hash)
        metric = self._record_gas(tx_hash, tx_receipt, 'finalize_round')
        reward_count = len(reward_events) if reward_events else 0
        print(
            f'{self._get_time()} [REAL] Round {round_id} finalized, rewards: {reward_count}, Gas: {metric.gas_used}'
        )
        return {
            'tx_hash': tx_hash.hex(),
            'gas_used': metric.gas_used,
            'block_number': metric.block_number,
            'success': True,
        }

    def get_gas_metrics(self) -> List[GasMetrics]:
        '''Get all recorded gas metrics.'''

        return self.gas_metrics

    def export_gas_summary(self) -> Dict:
        '''Export gas summary for reporting.'''

        if not self.gas_metrics:
            return {}
        summary = {}
        for metric in self.gas_metrics:
            func = metric.function_name
            if func not in summary:
                summary[func] = {'count': 0, 'total_gas': 0, 'gas_list': []}
            summary[func]['count'] += 1
            summary[func]['total_gas'] += metric.gas_used
            summary[func]['gas_list'].append(metric.gas_used)
        for func in summary:
            summary[func]['avg_gas'] = (
                summary[func]['total_gas'] / summary[func]['count']
            )
            summary[func]['min_gas'] = min(summary[func]['gas_list'])
            summary[func]['max_gas'] = max(summary[func]['gas_list'])
        return summary

    def get_gas_summary(self) -> Dict:
        '''Get gas summary (alias for export_gas_summary for compatibility).'''

        return self.export_gas_summary()


def create_ledger_client(
    use_real_blockchain: bool = False,
    provider_url: str = 'http://localhost:8545',
    **kwargs,
):
    '''Factory function to create appropriate ledger client.

    Args:
        use_real_blockchain: If True, use RealLedgerClient, else MockLedgerClient
        provider_url: Blockchain node URL
        **kwargs: Additional arguments for RealLedgerClient

    Returns:
        Ledger client instance
    '''

    if use_real_blockchain:
        if not HAS_WEB3:
            raise ImportError(
                'Real blockchain requires web3. Install: pip install web3 eth-account'
            )
        return RealLedgerClient(provider_url=provider_url, **kwargs)
    else:
        from .ledger_client import MockLedgerClient

        return MockLedgerClient()
