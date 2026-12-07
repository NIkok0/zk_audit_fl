'''Merkle Tree implementation for dataset commitment.

Provides Merkle tree construction and verification for dataset integrity.
'''

import hashlib
from typing import List, Optional, Tuple


class MerkleTree:
    '''Merkle Tree for efficient dataset commitment verification.'''

    def __init__(self, leaves: List[bytes]):
        '''Initialize Merkle tree from leaves.

        Args:
            leaves: List of leaf values (as bytes or hex strings)
        '''

        self.leaves = self._normalize_leaves(leaves)
        self.layers = self._build_tree()
        self.root = self.layers[0][0] if self.layers else None

    def _normalize_leaves(self, leaves: List) -> List[bytes]:
        '''Convert all leaves to bytes.'''

        normalized = []
        for leaf in leaves:
            if isinstance(leaf, str):
                normalized.append(bytes.fromhex(leaf))
            elif isinstance(leaf, bytes):
                normalized.append(leaf)
            else:
                raise ValueError(f'Leaf must be bytes or hex string, got {type(leaf)}')
        return normalized

    def _build_tree(self) -> List[List[bytes]]:
        '''Build Merkle tree layers bottom-up.

        Returns:
            List of layers from root to leaves
        '''

        if not self.leaves:
            return []
        layers = [self.leaves.copy()]
        current_layer = self.leaves.copy()
        while len(current_layer) > 1:
            next_layer = []
            for i in range(0, len(current_layer), 2):
                left = current_layer[i]
                right = current_layer[i + 1] if i + 1 < len(current_layer) else left
                parent = hashlib.sha256(left + right).digest()
                next_layer.append(parent)
            current_layer = next_layer
            layers.insert(0, current_layer)
        return layers

    def get_root(self) -> str:
        '''Get Merkle root as hex string.'''

        if self.root is None:
            return hashlib.sha256(b'').hexdigest()
        return self.root.hex()

    def get_proof(self, index: int) -> List[Tuple[bytes, str]]:
        """Get Merkle proof for a leaf at given index.

        Args:
            index: Leaf index

        Returns:
            List of (sibling_hash, direction) tuples
            direction is 'left' or 'right' indicating sibling's position
        """

        if index < 0 or index >= len(self.leaves):
            raise IndexError(f'Index {index} out of range')
        proof = []
        current_index = index
        for layer_idx in range(len(self.layers) - 1, 0, -1):
            layer = self.layers[layer_idx]
            if current_index % 2 == 0:
                sibling_index = current_index + 1
                if sibling_index < len(layer):
                    sibling = layer[sibling_index]
                    direction = 'right'
                else:
                    sibling = layer[current_index]
                    direction = 'right'
            else:
                sibling_index = current_index - 1
                sibling = layer[sibling_index]
                direction = 'left'
            proof.append((sibling, direction))
            current_index //= 2
        return proof

    def verify_proof(
        self, leaf: bytes, index: int, proof: List[Tuple[bytes, str]], root: str
    ) -> bool:
        '''Verify a Merkle proof.

        Args:
            leaf: Leaf value
            index: Leaf index
            proof: Merkle proof
            root: Expected Merkle root

        Returns:
            True if proof is valid
        '''

        if isinstance(leaf, str):
            leaf = bytes.fromhex(leaf)
        current_hash = leaf
        for sibling, direction in proof:
            if direction == 'left':
                current_hash = hashlib.sha256(sibling + current_hash).digest()
            else:
                current_hash = hashlib.sha256(current_hash + sibling).digest()
        computed_root = current_hash.hex()
        return computed_root == root

    def get_leaf_count(self) -> int:
        '''Get number of leaves.'''

        return len(self.leaves)


class IncrementalMerkleTree:
    '''Incremental Merkle tree that can grow dynamically.'''

    def __init__(self, max_depth: int = 20):
        '''Initialize empty incremental tree.

        Args:
            max_depth: Maximum tree depth
        '''

        self.max_depth = max_depth
        self.leaves = []
        self.zeros = [self._hash(b'')]
        for i in range(max_depth):
            self.zeros.append(self._hash(self.zeros[-1] + self.zeros[-1]))
        self.filled_subtrees = [None] * max_depth
        self.root = self.zeros[max_depth]
        self.leaf_count = 0

    @staticmethod
    def _hash(data: bytes) -> bytes:
        '''Hash data using SHA256.'''

        return hashlib.sha256(data).digest()

    def append(self, leaf: bytes):
        '''Append a new leaf to the tree.

        Args:
            leaf: Leaf value (bytes or hex string)
        '''

        if isinstance(leaf, str):
            leaf = bytes.fromhex(leaf)
        self.leaves.append(leaf)
        current_index = self.leaf_count
        current_level_hash = leaf
        for depth in range(self.max_depth):
            if current_index % 2 == 0:
                self.filled_subtrees[depth] = current_level_hash
                current_level_hash = self._hash(current_level_hash + self.zeros[depth])
            else:
                left_sibling = self.filled_subtrees[depth]
                current_level_hash = self._hash(left_sibling + current_level_hash)
            current_index //= 2
        self.root = current_level_hash
        self.leaf_count += 1

    def get_root(self) -> str:
        '''Get current Merkle root.'''

        return self.root.hex()

    def get_leaf_count(self) -> int:
        '''Get current leaf count.'''

        return self.leaf_count
