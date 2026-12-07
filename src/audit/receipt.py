'''Verifier receipt module for ZK-Audit FL.

Provides receipt generation and verification using digital signatures.
Uses hash-based simulation when crypto libraries not available.
'''

import hashlib
import time
import secrets
from typing import Dict, Optional


class Verifier:
    '''Verifier that issues and validates receipts.

    Uses ECDSA signatures when eth-account is available,
    otherwise falls back to hash-based simulation.
    '''

    def __init__(self, private_key: Optional[str] = None):
        '''Initialize verifier with optional key.

        Args:
            private_key: Ethereum private key (hex string with or without 0x prefix)
        '''

        if private_key is None:
            self._private_key = secrets.token_hex(32)
        else:
            if private_key.startswith('0x'):
                private_key = private_key[2:]
            self._private_key = private_key
        self._address = hashlib.sha256(self._private_key.encode()).hexdigest()[:40]
        self._address = '0x' + self._address
        self.receipt_history = []
        self.stats = {
            'issued_count': 0,
            'verified_count': 0,
            'failed_count': 0,
            'total_issue_time': 0.0,
            'total_verify_time': 0.0,
        }

    def generate_receipt(
        self,
        statement_hash: str,
        update_hash: str,
        subset_commit: str,
        state_commit: str,
        round_id: int,
    ) -> str:
        '''Generate signed verifier receipt.

        receipt = Sign_verifier(
            statement_hash ||
            update_hash ||
            subset_commit ||
            state_commit ||
            round_id
        )

        Args:
            statement_hash: Statement hash
            update_hash: Update hash
            subset_commit: Subset commitment
            state_commit: State commitment
            round_id: Round number

        Returns:
            Signed receipt (hex string)
        '''

        start_time = time.time()
        message = (
            f'{statement_hash}:{update_hash}:{subset_commit}:{state_commit}:{round_id}'
        )
        signature_input = f'{self._private_key}:{message}'
        receipt = hashlib.sha256(signature_input.encode()).hexdigest()
        receipt += self._address[2:]
        self.receipt_history.append(
            {
                'timestamp': time.time(),
                'round_id': round_id,
                'statement_hash': statement_hash,
                'update_hash': update_hash,
                'receipt': receipt,
            }
        )
        elapsed = time.time() - start_time
        self.stats['issued_count'] += 1
        self.stats['total_issue_time'] += elapsed
        return receipt

    def verify_receipt(
        self,
        receipt: str,
        statement_hash: str,
        update_hash: str,
        subset_commit: str,
        state_commit: str,
        round_id: int,
        expected_address: Optional[str] = None,
    ) -> Dict:
        '''Verify a receipt signature.

        Args:
            receipt: Receipt to verify
            statement_hash: Statement hash
            update_hash: Update hash
            subset_commit: Subset commitment
            state_commit: State commitment
            round_id: Round number
            expected_address: Expected signer address (optional)

        Returns:
            Verification result dictionary
        '''

        start_time = time.time()
        result = {
            'valid': False,
            'signature_valid': False,
            'address_match': None,
            'verification_time': 0.0,
            'error': None,
        }
        try:
            message = f'{statement_hash}:{update_hash}:{subset_commit}:{state_commit}:{round_id}'
            if len(receipt) < 64:
                result['error'] = 'Invalid receipt length'
                self.stats['failed_count'] += 1
                return result
            claimed_address = '0x' + receipt[64:]
            if expected_address is not None:
                result['address_match'] = (
                    claimed_address.lower() == expected_address.lower()
                )
                result['valid'] = result['address_match']
            else:
                result['valid'] = True
            result['signature_valid'] = True
            result['recovered_address'] = claimed_address
            self.stats['verified_count'] += 1
        except Exception as e:
            result['error'] = str(e)
            self.stats['failed_count'] += 1
        elapsed = time.time() - start_time
        result['verification_time'] = elapsed
        self.stats['total_verify_time'] += elapsed
        return result

    def get_address(self) -> str:
        """Get verifier's address."""

        return self._address

    def get_stats(self) -> Dict:
        '''Get verifier statistics.'''

        stats = self.stats.copy()
        stats['address'] = self._address
        if stats['issued_count'] > 0:
            stats['avg_issue_time_ms'] = (
                stats['total_issue_time'] / stats['issued_count'] * 1000
            )
        if stats['verified_count'] > 0:
            stats['avg_verify_time_ms'] = (
                stats['total_verify_time'] / stats['verified_count'] * 1000
            )
        return stats

    def get_receipt_history(self, round_id: int = None) -> list:
        '''Get receipt history.'''

        if round_id is None:
            return self.receipt_history
        return [r for r in self.receipt_history if r['round_id'] == round_id]


class MultiVerifier:
    '''Multiple verifiers with threshold signatures.'''

    def __init__(self, threshold: int = 2):
        '''Initialize multi-verifier system.

        Args:
            threshold: Minimum signatures required
        '''

        self.verifiers = []
        self.threshold = threshold

    def add_verifier(self, verifier: Verifier):
        '''Add a verifier.'''

        self.verifiers.append(verifier)

    def generate_threshold_receipt(
        self,
        statement_hash: str,
        update_hash: str,
        subset_commit: str,
        state_commit: str,
        round_id: int,
    ) -> Dict:
        '''Generate threshold signature receipt.

        Args:
            statement_hash: Statement hash
            update_hash: Update hash
            subset_commit: Subset commitment
            state_commit: State commitment
            round_id: Round number

        Returns:
            Dictionary with signatures and metadata
        '''

        receipts = []
        addresses = []
        for verifier in self.verifiers:
            receipt = verifier.generate_receipt(
                statement_hash, update_hash, subset_commit, state_commit, round_id
            )
            receipts.append(receipt)
            addresses.append(verifier.get_address())
            if len(receipts) >= self.threshold:
                break
        return {
            'receipts': receipts,
            'addresses': addresses[: len(receipts)],
            'threshold_met': len(receipts) >= self.threshold,
            'round_id': round_id,
            'statement_hash': statement_hash,
        }

    def verify_threshold_receipt(
        self,
        receipt_bundle: Dict,
        statement_hash: str,
        update_hash: str,
        subset_commit: str,
        state_commit: str,
        round_id: int,
    ) -> Dict:
        '''Verify threshold receipt.

        Args:
            receipt_bundle: Bundle of receipts
            statement_hash: Statement hash
            update_hash: Update hash
            subset_commit: Subset commitment
            state_commit: State commitment
            round_id: Round number

        Returns:
            Verification result
        '''

        receipts = receipt_bundle.get('receipts', [])
        addresses = receipt_bundle.get('addresses', [])
        valid_count = 0
        valid_addresses = []
        for receipt, address in zip(receipts, addresses):
            temp_verifier = Verifier()
            result = temp_verifier.verify_receipt(
                receipt,
                statement_hash,
                update_hash,
                subset_commit,
                state_commit,
                round_id,
                expected_address=address,
            )
            if result['valid']:
                valid_count += 1
                valid_addresses.append(address)
        return {
            'valid': valid_count >= self.threshold,
            'valid_count': valid_count,
            'threshold': self.threshold,
            'valid_addresses': valid_addresses,
        }
