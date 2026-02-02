"""
GPU Hash Table for FireCompress

Implements a GPU-accelerated hash table for LZ77 match finding.
Each thread computes the hash for its position and updates the table atomically.

Key Features:
- 65536 entries (16-bit hash)
- Parallel construction on GPU
- Atomic updates for thread safety
- Rolling hash on 3-byte sequences
"""

import numpy as np
from typing import Optional

try:
    import cupy as cp
    from numba import cuda
    from numba.cuda import atomic
    GPU_AVAILABLE = True
except ImportError:
    GPU_AVAILABLE = False
    cp = None
    cuda = None


# Hash table parameters
HASH_SIZE = 65536  # 2^16 entries
HASH_MASK = HASH_SIZE - 1


if GPU_AVAILABLE:
    @cuda.jit
    def _build_hash_table_kernel(data, hash_table, data_size):
        """
        CUDA kernel to build hash table from input data.
        
        Each thread:
        1. Computes position based on thread/block IDs
        2. Computes hash for 3-byte sequence at position
        3. Atomically writes position to hash table
        
        Args:
            data: Input data array (uint8)
            hash_table: Hash table array (int32), size=65536
            data_size: Size of input data
        """
        idx = cuda.grid(1)
        
        # Need at least 3 bytes for hash
        if idx >= data_size - 2:
            return
        
        # Compute hash for 3-byte sequence
        # Using a simple but fast hash function
        b0 = int(data[idx])
        b1 = int(data[idx + 1])
        b2 = int(data[idx + 2])
        
        # Hash: combine 3 bytes with bit shifts and XOR
        hash_val = (b0 << 10) ^ (b1 << 5) ^ b2
        hash_val = hash_val & HASH_MASK
        
        # Atomic write to handle collisions (last writer wins)
        # This is intentional - we want the most recent position
        cuda.atomic.exch(hash_table, hash_val, idx)


class GPUHashTable:
    """
    GPU-accelerated hash table for LZ77 matching.
    
    The hash table maps 3-byte sequences to their positions in the input.
    Building is parallelized across all GPU threads.
    
    Usage:
        hash_table = GPUHashTable()
        
        # Build from GPU data
        hash_table.build(data_gpu)
        
        # Get table for matching
        table = hash_table.get_table()
    """
    
    def __init__(self, size: int = HASH_SIZE):
        """
        Initialize GPU hash table.
        
        Args:
            size: Number of entries (default: 65536)
        """
        if not GPU_AVAILABLE:
            raise RuntimeError("GPU not available for hash table")
        
        self.size = size
        self._table: Optional[cp.ndarray] = None
        self._threads_per_block = 256  # Optimal for most GPUs
    
    def build(self, data_gpu: "cp.ndarray") -> None:
        """
        Build hash table from data on GPU.
        
        Args:
            data_gpu: Input data as CuPy array (uint8)
        """
        data_size = len(data_gpu)
        
        if data_size < 3:
            # Not enough data for hashing
            self._table = cp.full(self.size, -1, dtype=cp.int32)
            return
        
        # Initialize table with -1 (no entry)
        self._table = cp.full(self.size, -1, dtype=cp.int32)
        
        # Calculate grid dimensions
        blocks = (data_size + self._threads_per_block - 1) // self._threads_per_block
        
        # Launch kernel
        _build_hash_table_kernel[blocks, self._threads_per_block](
            data_gpu,
            self._table,
            data_size
        )
        
        # Synchronize
        cp.cuda.Stream.null.synchronize()
    
    def get_table(self) -> "cp.ndarray":
        """
        Get the hash table array.
        
        Returns:
            CuPy array with hash table entries
        """
        if self._table is None:
            raise RuntimeError("Hash table not built yet")
        return self._table
    
    def lookup(self, hash_value: int) -> int:
        """
        Look up a hash value in the table.
        
        Args:
            hash_value: Hash value to look up
        
        Returns:
            Position stored at hash, or -1 if empty
        """
        if self._table is None:
            return -1
        return int(self._table[hash_value & HASH_MASK].get())
    
    def reset(self) -> None:
        """Reset the hash table to empty."""
        if self._table is not None:
            self._table.fill(-1)
    
    def to_cpu(self) -> np.ndarray:
        """
        Transfer hash table to CPU.
        
        Returns:
            NumPy array with table contents
        """
        if self._table is None:
            return np.full(self.size, -1, dtype=np.int32)
        return cp.asnumpy(self._table)
    
    @staticmethod
    def compute_hash(b0: int, b1: int, b2: int) -> int:
        """
        Compute hash for 3 bytes (CPU version for testing).
        
        Args:
            b0, b1, b2: Three consecutive bytes
        
        Returns:
            16-bit hash value
        """
        hash_val = (b0 << 10) ^ (b1 << 5) ^ b2
        return hash_val & HASH_MASK
