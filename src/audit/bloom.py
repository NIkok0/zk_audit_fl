'''Bloom Filter implementation for subset commitment verification.

Provides space-efficient probabilistic data structure for membership testing.
'''

import hashlib
import math
import time
from typing import List, Optional


class BloomFilter:
    '''Bloom filter for efficient subset membership verification.

    Uses Python bytearray instead of bitarray for portability.
    '''

    def __init__(self, capacity: int, false_positive_rate: float = 0.01):
        '''Initialize Bloom filter.

        Args:
            capacity: Expected number of elements
            false_positive_rate: Target false positive rate
        '''

        self.capacity = capacity
        self.false_positive_rate = false_positive_rate
        self.size = int(-capacity * math.log(false_positive_rate) / math.log(2) ** 2)
        self.num_hash_functions = int(self.size / capacity * math.log(2))
        self.size = max(self.size, 100)
        self.num_hash_functions = max(self.num_hash_functions, 1)
        self.num_hash_functions = min(self.num_hash_functions, 20)
        self.byte_array = bytearray((self.size + 7) // 8)
        self.insert_count = 0
        self.insert_time_total = 0.0
        self.query_time_total = 0.0
        self.query_count = 0

    def _set_bit(self, index: int):
        '''Set bit at index.'''

        byte_index = index // 8
        bit_index = index % 8
        self.byte_array[byte_index] |= 1 << bit_index

    def _get_bit(self, index: int) -> bool:
        '''Get bit at index.'''

        byte_index = index // 8
        bit_index = index % 8
        return self.byte_array[byte_index] & 1 << bit_index != 0

    def _hash(self, item: str, seed: int) -> int:
        '''Compute hash for item with given seed.

        Args:
            item: Item to hash
            seed: Hash seed

        Returns:
            Hash value
        '''

        data = f'{item}:{seed}'.encode()
        hash_value = hashlib.sha256(data).hexdigest()
        return int(hash_value, 16) % self.size

    def insert(self, item: str) -> dict:
        '''Insert item into Bloom filter.

        Args:
            item: Item to insert (hex string)

        Returns:
            Dictionary with operation metrics
        '''

        start_time = time.time()
        for i in range(self.num_hash_functions):
            index = self._hash(item, i)
            self._set_bit(index)
        elapsed = time.time() - start_time
        self.insert_count += 1
        self.insert_time_total += elapsed
        return {
            'insert_time': elapsed,
            'bit_array_size': self.size,
            'num_hash_functions': self.num_hash_functions,
        }

    def query(self, item: str) -> tuple:
        '''Query if item might be in the set.

        Args:
            item: Item to query

        Returns:
            Tuple of (might_be_present: bool, metrics: dict)
        '''

        start_time = time.time()
        for i in range(self.num_hash_functions):
            index = self._hash(item, i)
            if not self._get_bit(index):
                elapsed = time.time() - start_time
                self.query_count += 1
                self.query_time_total += elapsed
                return False, {'query_time': elapsed, 'definite_no': True}
        elapsed = time.time() - start_time
        self.query_count += 1
        self.query_time_total += elapsed
        return True, {'query_time': elapsed, 'definite_no': False}

    def get_root(self) -> str:
        '''Get Bloom filter root (hash of byte array).

        Returns:
            Hex string of the hash
        '''

        return hashlib.sha256(bytes(self.byte_array)).hexdigest()

    def get_stats(self) -> dict:
        '''Get Bloom filter statistics.

        Returns:
            Dictionary with statistics
        '''

        set_bits = 0
        for byte in self.byte_array:
            set_bits += bin(byte).count('1')
        return {
            'size_bits': self.size,
            'size_bytes': len(self.byte_array),
            'num_hash_functions': self.num_hash_functions,
            'configured_fpr': self.false_positive_rate,
            'set_bits': set_bits,
            'fill_rate': set_bits / self.size,
            'insert_count': self.insert_count,
            'avg_insert_time_ms': self.insert_time_total
            / max(self.insert_count, 1)
            * 1000,
            'query_count': self.query_count,
            'avg_query_time_ms': self.query_time_total
            / max(self.query_count, 1)
            * 1000,
            'current_root': self.get_root(),
        }

    def to_bytes(self) -> bytes:
        '''Serialize Bloom filter to bytes.'''

        return bytes(self.byte_array)

    @classmethod
    def from_bytes(cls, data: bytes, capacity: int, fpr: float = 0.01):
        '''Deserialize Bloom filter from bytes.

        Args:
            data: Serialized data
            capacity: Original capacity
            fpr: Original false positive rate

        Returns:
            BloomFilter instance
        '''

        bf = cls(capacity, fpr)
        bf.byte_array = bytearray(data)
        return bf


class CountingBloomFilter:
    '''Counting Bloom filter supporting deletions.

    Uses counters (integers) instead of bits to allow deletion.
    '''

    def __init__(
        self, capacity: int, false_positive_rate: float = 0.01, counter_size: int = 4
    ):
        '''Initialize counting Bloom filter.

        Args:
            capacity: Expected number of elements
            false_positive_rate: Target false positive rate
            counter_size: Bits per counter (default 4, max 15)
        '''

        self.capacity = capacity
        self.false_positive_rate = false_positive_rate
        self.counter_size = counter_size
        self.max_count = (1 << counter_size) - 1
        self.size = int(-capacity * math.log(false_positive_rate) / math.log(2) ** 2)
        self.num_hash_functions = int(self.size / capacity * math.log(2))
        self.num_hash_functions = max(self.num_hash_functions, 1)
        self.num_hash_functions = min(self.num_hash_functions, 20)
        self.counters = [0] * self.size
        self.insert_count = 0
        self.delete_count = 0

    def _hash(self, item: str, seed: int) -> int:
        '''Compute hash for item.'''

        data = f'{item}:{seed}'.encode()
        hash_value = hashlib.sha256(data).hexdigest()
        return int(hash_value, 16) % self.size

    def insert(self, item: str) -> bool:
        '''Insert item into filter.

        Returns:
            True if successful, False if counter overflow
        '''

        for i in range(self.num_hash_functions):
            index = self._hash(item, i)
            if self.counters[index] < self.max_count:
                self.counters[index] += 1
            else:
                return False
        self.insert_count += 1
        return True

    def delete(self, item: str) -> bool:
        '''Delete item from filter.

        Returns:
            True if successful, False if underflow
        '''

        if not self.query(item):
            return False
        for i in range(self.num_hash_functions):
            index = self._hash(item, i)
            if self.counters[index] > 0:
                self.counters[index] -= 1
            else:
                return False
        self.delete_count += 1
        return True

    def query(self, item: str) -> bool:
        '''Query if item might be in the set.'''

        for i in range(self.num_hash_functions):
            index = self._hash(item, i)
            if self.counters[index] == 0:
                return False
        return True

    def get_root(self) -> str:
        '''Get filter root.'''

        data = bytearray()
        for i in range(0, len(self.counters), 2):
            byte = self.counters[i] & 15
            if i + 1 < len(self.counters):
                byte |= (self.counters[i + 1] & 15) << 4
            data.append(byte)
        return hashlib.sha256(bytes(data)).hex()

    def get_stats(self) -> dict:
        '''Get filter statistics.'''

        non_zero = sum((1 for c in self.counters if c > 0))
        return {
            'size': self.size,
            'num_hash_functions': self.num_hash_functions,
            'counter_size_bits': self.counter_size,
            'insert_count': self.insert_count,
            'delete_count': self.delete_count,
            'non_zero_counters': non_zero,
            'fill_rate': non_zero / self.size,
        }
