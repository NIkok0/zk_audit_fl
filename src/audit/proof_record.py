'''Proof record module for ZK-Audit FL.

Manages generation and tracking of proof records for blockchain submission.
'''

import hashlib
import time
from typing import Dict, List, Optional
from src.audit.hash_utils import compute_proof_record


class ProofRecordManager:
    '''Manages proof records for training rounds.'''

    def __init__(self):
        self.records = {}
        self.accepted_records = {}
        self.rejected_records = {}
        self.submission_history = []
        self.stats = {
            'generated_count': 0,
            'accepted_count': 0,
            'rejected_count': 0,
            'duplicate_count': 0,
            'total_generation_time': 0.0,
        }

    def generate_proof_record(
        self,
        client_id: int,
        round_id: int,
        statement_hash: str,
        update_hash: str,
        subset_commit: str,
        receipt: str,
    ) -> Dict:
        '''Generate and track a proof record.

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
            round_id: Training round
            statement_hash: Statement hash
            update_hash: Update hash
            subset_commit: Subset commitment
            receipt: Verifier receipt

        Returns:
            Proof record dictionary
        '''

        start_time = time.time()
        record_hash = compute_proof_record(
            client_id, round_id, statement_hash, update_hash, subset_commit, receipt
        )
        if (
            round_id in self.accepted_records
            and record_hash in self.accepted_records[round_id]
        ):
            self.stats['duplicate_count'] += 1
            return {
                'hash': record_hash,
                'client_id': client_id,
                'round_id': round_id,
                'status': 'duplicate',
                'error': 'Duplicate proof record',
            }
        record = {
            'hash': record_hash,
            'client_id': client_id,
            'round_id': round_id,
            'statement_hash': statement_hash,
            'update_hash': update_hash,
            'subset_commit': subset_commit,
            'receipt': receipt,
            'timestamp': time.time(),
            'status': 'generated',
        }
        if round_id not in self.records:
            self.records[round_id] = []
        self.records[round_id].append(record)
        elapsed = time.time() - start_time
        self.stats['generated_count'] += 1
        self.stats['total_generation_time'] += elapsed
        return record

    def mark_accepted(self, record_hash: str, round_id: int, client_id: int) -> bool:
        '''Mark a proof record as accepted.

        Args:
            record_hash: Hash of the record
            round_id: Training round
            client_id: Client identifier

        Returns:
            True if successfully marked
        '''

        if round_id not in self.accepted_records:
            self.accepted_records[round_id] = set()
        if record_hash in self.accepted_records[round_id]:
            return False
        self.accepted_records[round_id].add(record_hash)
        self.stats['accepted_count'] += 1
        if round_id in self.records:
            for record in self.records[round_id]:
                if record['hash'] == record_hash:
                    record['status'] = 'accepted'
                    break
        return True

    def mark_rejected(self, record_hash: str, round_id: int, reason: str) -> None:
        '''Mark a proof record as rejected.

        Args:
            record_hash: Hash of the record
            round_id: Training round
            reason: Rejection reason
        '''

        if round_id not in self.rejected_records:
            self.rejected_records[round_id] = []
        self.rejected_records[round_id].append(
            {
                'hash': record_hash,
                'round_id': round_id,
                'reason': reason,
                'timestamp': time.time(),
            }
        )
        self.stats['rejected_count'] += 1
        if round_id in self.records:
            for record in self.records[round_id]:
                if record['hash'] == record_hash:
                    record['status'] = 'rejected'
                    record['rejection_reason'] = reason
                    break

    def compute_accepted_root(self, round_id: int) -> Optional[str]:
        '''Compute Merkle root of accepted proof records for a round.

        Args:
            round_id: Training round

        Returns:
            Merkle root hash or None if no accepted records
        '''

        if round_id not in self.accepted_records:
            return
        accepted = sorted(self.accepted_records[round_id])
        if not accepted:
            return
        hashes = [bytes.fromhex(h) for h in accepted]
        while len(hashes) > 1:
            next_level = []
            for i in range(0, len(hashes), 2):
                left = hashes[i]
                right = hashes[i + 1] if i + 1 < len(hashes) else left
                combined = hashlib.sha256(left + right).digest()
                next_level.append(combined)
            hashes = next_level
        return hashes[0].hex()

    def get_records_by_round(self, round_id: int, status: str = None) -> List[Dict]:
        '''Get proof records for a round.

        Args:
            round_id: Training round
            status: Filter by status (optional)

        Returns:
            List of proof records
        '''

        if round_id not in self.records:
            return []
        records = self.records[round_id]
        if status:
            records = [r for r in records if r['status'] == status]
        return records

    def get_accepted_count(self, round_id: int = None) -> int:
        '''Get count of accepted records.

        Args:
            round_id: Specific round or all rounds

        Returns:
            Count of accepted records
        '''

        if round_id is not None:
            return len(self.accepted_records.get(round_id, set()))
        return sum((len(s) for s in self.accepted_records.values()))

    def get_rejected_count(self, round_id: int = None) -> int:
        '''Get count of rejected records.'''

        if round_id is not None:
            return len(self.rejected_records.get(round_id, []))
        return sum((len(r) for r in self.rejected_records.values()))

    def get_stats(self) -> Dict:
        '''Get proof record statistics.'''

        stats = self.stats.copy()
        stats['rounds_tracked'] = len(self.records)
        stats['total_accepted_by_round'] = {
            rid: len(s) for rid, s in self.accepted_records.items()
        }
        stats['total_rejected_by_round'] = {
            rid: len(r) for rid, r in self.rejected_records.items()
        }
        if stats['generated_count'] > 0:
            stats['avg_generation_time_ms'] = (
                stats['total_generation_time'] / stats['generated_count'] * 1000
            )
        return stats

    def create_submission_package(
        self, client_id: int, round_id: int, record_hash: str
    ) -> Dict:
        '''Create package for blockchain submission.

        Args:
            client_id: Client identifier
            round_id: Training round
            record_hash: Hash of the proof record

        Returns:
            Submission package
        '''

        record = None
        if round_id in self.records:
            for r in self.records[round_id]:
                if r['hash'] == record_hash:
                    record = r
                    break
        if record is None:
            return {'error': 'Record not found'}
        package = {
            'round_id': round_id,
            'client_id': client_id,
            'statement_hash': record['statement_hash'],
            'update_hash': record['update_hash'],
            'subset_commit': record['subset_commit'],
            'receipt': record['receipt'],
            'proof_record_hash': record_hash,
            'timestamp': record['timestamp'],
        }
        self.submission_history.append({**package, 'submission_time': time.time()})
        return package

    def check_duplicate(self, client_id: int, round_id: int) -> bool:
        '''Check if client already submitted for this round.

        Args:
            client_id: Client identifier
            round_id: Training round

        Returns:
            True if already submitted (duplicate)
        '''

        if round_id not in self.records:
            return False
        for record in self.records[round_id]:
            if record['client_id'] == client_id:
                return True
        return False
