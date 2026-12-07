'''Subset commitment module for ZK-Audit FL.

Handles generation and verification of training subset commitments.
'''

import hashlib
import time
from typing import List, Dict
from src.audit.bloom import BloomFilter


class SubsetCommitment:
    '''Manages subset commitments for training rounds.'''

    def __init__(self):
        self.bloom_filter = None
        self.registered_commits = set()
        self.stats = {
            'generation_count': 0,
            'total_generation_time': 0.0,
            'verification_count': 0,
            'total_verification_time': 0.0,
        }

    def initialize_bloom_filter(self, capacity: int, fpr: float = 0.01) -> str:
        '''Initialize Bloom filter for subset tracking.

        Args:
            capacity: Expected number of subset commitments
            fpr: Target false positive rate

        Returns:
            Bloom filter root hash
        '''

        self.bloom_filter = BloomFilter(capacity, fpr)
        return self.bloom_filter.get_root()

    def generate_commitment(
        self, sample_hashes: List[str], round_id: int, client_id: int
    ) -> str:
        '''Generate subset commitment for a training round.

        subset_commit = SHA256(sample_hash_1 || sample_hash_2 || ... || sample_hash_B || round_id)

        Args:
            sample_hashes: List of sample hashes used in this round
            round_id: Training round number
            client_id: Client identifier

        Returns:
            Hex string of subset commitment
        '''

        start_time = time.time()
        sorted_hashes = sorted(sample_hashes)
        data = f'{":".join(sorted_hashes)}:{round_id}:{client_id}'
        commitment = hashlib.sha256(data.encode()).hexdigest()
        if self.bloom_filter is not None:
            self.bloom_filter.insert(commitment)
        self.registered_commits.add(commitment)
        elapsed = time.time() - start_time
        self.stats['generation_count'] += 1
        self.stats['total_generation_time'] += elapsed
        return commitment

    def verify_commitment(
        self, commitment: str, sample_hashes: List[str], round_id: int, client_id: int
    ) -> bool:
        '''Verify if a commitment matches the given samples.

        Args:
            commitment: Claimed commitment
            sample_hashes: Sample hashes to verify against
            round_id: Training round number
            client_id: Client identifier

        Returns:
            True if commitment is valid
        '''

        start_time = time.time()
        sorted_hashes = sorted(sample_hashes)
        data = f'{":".join(sorted_hashes)}:{round_id}:{client_id}'
        computed = hashlib.sha256(data.encode()).hexdigest()
        result = computed == commitment
        elapsed = time.time() - start_time
        self.stats['verification_count'] += 1
        self.stats['total_verification_time'] += elapsed
        return result

    def check_membership(self, commitment: str) -> tuple:
        '''Check if commitment is in the registered set (Bloom filter).

        Args:
            commitment: Commitment to check

        Returns:
            Tuple of (might_be_member, stats)
        '''

        if self.bloom_filter is None:
            return False, {'error': 'Bloom filter not initialized'}
        return self.bloom_filter.query(commitment)

    def get_stats(self) -> Dict:
        '''Get commitment statistics.'''

        stats = self.stats.copy()
        stats['registered_count'] = len(self.registered_commits)
        if self.bloom_filter is not None:
            stats['bloom_stats'] = self.bloom_filter.get_stats()
        return stats


class StateCommitment:
    '''Global state commitment management.'''

    def __init__(self):
        self.state_history = []
        self.current_state = None

    def create_state_commit(
        self,
        round_id: int,
        model_hash: str,
        participant_count: int,
        accepted_updates: int,
    ) -> str:
        '''Create global state commitment for a round.

        Args:
            round_id: Training round number
            model_hash: Hash of global model
            participant_count: Number of participants
            accepted_updates: Number of accepted updates

        Returns:
            State commitment hash
        '''

        data = f'{round_id}:{model_hash}:{participant_count}:{accepted_updates}:{int(time.time())}'
        commit = hashlib.sha256(data.encode()).hexdigest()
        self.state_history.append(
            {
                'round_id': round_id,
                'commit': commit,
                'model_hash': model_hash,
                'participant_count': participant_count,
                'accepted_updates': accepted_updates,
            }
        )
        self.current_state = commit
        return commit

    def verify_state_transition(
        self, prev_commit: str, new_commit: str, round_id: int, update_info: Dict
    ) -> bool:
        '''Verify state transition validity.

        Args:
            prev_commit: Previous state commitment
            new_commit: New state commitment
            round_id: Current round
            update_info: Update information

        Returns:
            True if transition is valid
        '''

        prev_in_history = any((s['commit'] == prev_commit for s in self.state_history))
        if not prev_in_history:
            return False
        expected = hashlib.sha256(
            f'{round_id}:{update_info.get("model_hash")}:{update_info.get("participant_count")}:{update_info.get("accepted_updates")}'
        ).hexdigest()
        return expected == new_commit

    def get_current_state(self) -> str:
        '''Get current state commitment.'''

        return self.current_state

    def get_state_by_round(self, round_id: int) -> Dict:
        '''Get state info for a specific round.'''

        for state in self.state_history:
            if state['round_id'] == round_id:
                return state


class AggregationCommitment:
    '''Commitment for the aggregation process.'''

    def __init__(self):
        self.aggregation_history = []

    def create_aggregation_commit(
        self,
        round_id: int,
        accepted_client_ids: List[int],
        update_hashes: List[str],
        old_model_hash: str,
        new_model_hash: str,
    ) -> str:
        '''Create commitment for aggregation.

        Args:
            round_id: Training round
            accepted_client_ids: List of accepted client IDs
            update_hashes: List of update hashes included
            old_model_hash: Hash of model before aggregation
            new_model_hash: Hash of model after aggregation

        Returns:
            Aggregation commitment hash
        '''

        sorted_clients = sorted(accepted_client_ids)
        sorted_hashes = sorted(update_hashes)
        data = f'{round_id}:{":".join(map(str, sorted_clients))}:{":".join(sorted_hashes)}:{old_model_hash}:{new_model_hash}'
        commit = hashlib.sha256(data.encode()).hexdigest()
        self.aggregation_history.append(
            {
                'round_id': round_id,
                'commit': commit,
                'client_ids': sorted_clients,
                'update_count': len(update_hashes),
                'old_model_hash': old_model_hash,
                'new_model_hash': new_model_hash,
            }
        )
        return commit

    def verify_aggregation(
        self,
        commit: str,
        round_id: int,
        client_ids: List[int],
        update_hashes: List[str],
        old_model_hash: str,
        new_model_hash: str,
    ) -> bool:
        '''Verify aggregation commitment.

        Args:
            commit: Claimed commitment
            round_id: Training round
            client_ids: Client IDs
            update_hashes: Update hashes
            old_model_hash: Previous model hash
            new_model_hash: New model hash

        Returns:
            True if valid
        '''

        sorted_clients = sorted(client_ids)
        sorted_hashes = sorted(update_hashes)
        expected = f'{round_id}:{":".join(map(str, sorted_clients))}:{":".join(sorted_hashes)}:{old_model_hash}:{new_model_hash}'
        expected_hash = hashlib.sha256(expected.encode()).hexdigest()
        return expected_hash == commit

    def get_history(self, round_id: int = None) -> List[Dict]:
        '''Get aggregation history.'''

        if round_id is None:
            return self.aggregation_history
        return [h for h in self.aggregation_history if h['round_id'] == round_id]
