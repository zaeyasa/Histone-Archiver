"""
GPU Match Finding for FireCompress

Implements GPU-accelerated LZ77 match finding using CUDA kernels.
Each thread finds the best match for its position by searching backwards.

Key Features:
- Parallel match finding across all positions
- Configurable window size (default: 32KB)
- Direct backward search (no hash table race conditions)
- Coalesced memory access patterns
"""

import numpy as np
from typing import Tuple

try:
    import cupy as cp
    from numba import cuda
    GPU_AVAILABLE = True
except ImportError:
    GPU_AVAILABLE = False
    cp = None
    cuda = None


# Match parameters
MIN_MATCH = 4
MAX_MATCH = 258
DEFAULT_WINDOW = 32768  # 32KB
SEARCH_LIMIT = 2048  # Limit backward search for performance (but check enough to find matches)


if GPU_AVAILABLE:
    @cuda.jit
    def _find_matches_direct_kernel(
        data,
        matches,
        data_size,
        window_size,
        min_match,
        max_match,
        search_limit
    ):
        """
        CUDA kernel to find LZ77 matches by hash-filtered backward search.
        
        Each thread:
        1. Computes a hash for the current position's 3-byte prefix
        2. Searches backwards, only checking positions with matching hash
        3. Finds the longest match
        4. Stores packed result (distance << 16) | length
        
        Args:
            data: Input data array (uint8)
            matches: Output array for matches (uint32)
            data_size: Size of input data
            window_size: Maximum lookback distance
            min_match: Minimum match length
            max_match: Maximum match length
            search_limit: Maximum positions to check (for performance)
        """
        idx = cuda.grid(1)
        
        # Need at least min_match bytes for matching
        if idx >= data_size - 2:
            if idx < data_size:
                matches[idx] = 0
            return
        
        # Can't match at position 0
        if idx < min_match:
            matches[idx] = 0
            return
        
        # Get first 3 bytes and compute hash for quick filtering
        b0 = int(data[idx])
        b1 = int(data[idx + 1])
        b2 = int(data[idx + 2])
        
        # Simple hash for first 3 bytes
        cur_hash = (b0 << 16) | (b1 << 8) | b2
        
        best_len = 0
        best_dist = 0
        
        # Calculate search range
        search_start = max(0, idx - window_size)
        checks_done = 0
        
        # Search backwards for matches
        for ref_pos in range(idx - 1, search_start - 1, -1):
            if ref_pos + 2 >= data_size:
                continue
            
            # Quick rejection: check first byte only
            if data[ref_pos] != b0:
                continue
            
            # Check second byte
            if data[ref_pos + 1] != b1:
                continue
            
            # Check third byte  
            if data[ref_pos + 2] != b2:
                continue
            
            # First 3 bytes match - extend the match
            match_len = 3
            max_possible = min(max_match, data_size - idx, data_size - ref_pos)
            
            while match_len < max_possible:
                if data[ref_pos + match_len] != data[idx + match_len]:
                    break
                match_len += 1
            
            # Update best match
            if match_len > best_len and match_len >= min_match:
                best_len = match_len
                best_dist = idx - ref_pos
                
                # Early exit if we found a great match
                if match_len >= 64:  # Good enough match, stop searching
                    break
            
            # Limit total comparisons
            checks_done += 1
            if checks_done >= search_limit:
                break
        
        # Pack result: (distance << 16) | length
        if best_len >= min_match:
            matches[idx] = (best_dist << 16) | best_len
        else:
            matches[idx] = 0


    @cuda.jit
    def _find_matches_hash_kernel(
        data,
        matches,
        data_size,
        window_size,
        min_match,
        max_match,
        hash_size
    ):
        """
        Alternative kernel using per-thread local hash table simulation.
        
        For each position, we search backwards but use hash-based pruning
        to skip positions that definitely won't match.
        """
        idx = cuda.grid(1)
        
        if idx >= data_size - min_match + 1 or idx < min_match:
            if idx < data_size:
                matches[idx] = 0
            return
        
        # Compute hash for current position
        b0 = int(data[idx])
        b1 = int(data[idx + 1])
        b2 = int(data[idx + 2])
        cur_hash = ((b0 << 5) ^ b1)
        cur_hash = ((cur_hash << 5) ^ b2) & 0xFFFF
        
        best_len = 0
        best_dist = 0
        
        # Search backwards
        search_start = max(0, idx - window_size)
        
        for ref_pos in range(idx - 1, search_start - 1, -1):
            if ref_pos + 2 >= data_size:
                continue
                
            # Compute hash at ref_pos
            rb0 = int(data[ref_pos])
            rb1 = int(data[ref_pos + 1])
            rb2 = int(data[ref_pos + 2])
            ref_hash = ((rb0 << 5) ^ rb1)
            ref_hash = ((ref_hash << 5) ^ rb2) & 0xFFFF
            
            # Hash must match for first 3 bytes to match
            if ref_hash != cur_hash:
                continue
            
            # Verify and extend match
            match_len = 0
            max_possible = min(max_match, data_size - idx)
            
            while match_len < max_possible:
                if data[ref_pos + match_len] != data[idx + match_len]:
                    break
                match_len += 1
            
            if match_len > best_len and match_len >= min_match:
                best_len = match_len
                best_dist = idx - ref_pos
                
                if match_len >= max_match:
                    break
        
        matches[idx] = (best_dist << 16) | best_len


class GPUMatcher:
    """
    GPU-accelerated LZ77 match finder.
    
    Uses direct backward search to find matches in parallel.
    Each thread independently searches its window for the best match.
    
    Usage:
        matcher = GPUMatcher(window_size=32768)
        
        # Simple matching
        matches = matcher.find_matches(data_gpu)
        
        # Or with custom parameters
        matches = matcher.find_matches(
            data_gpu, 
            min_match=4,
            max_match=258
        )
    """
    
    def __init__(
        self,
        window_size: int = DEFAULT_WINDOW,
        search_limit: int = SEARCH_LIMIT,
        threads_per_block: int = 256
    ):
        """
        Initialize GPU matcher.
        
        Args:
            window_size: Maximum lookback distance (default: 32KB)
            search_limit: Max positions to search per thread (default: 256)
            threads_per_block: CUDA threads per block (default: 256)
        """
        if not GPU_AVAILABLE:
            raise RuntimeError("GPU not available for matching")
        
        self.window_size = window_size
        self.search_limit = search_limit
        self.threads_per_block = threads_per_block
    
    def find_matches(
        self,
        data_gpu: "cp.ndarray",
        hash_table: "cp.ndarray" = None,  # Not used anymore, kept for API compat
        min_match: int = MIN_MATCH,
        max_match: int = MAX_MATCH
    ) -> "cp.ndarray":
        """
        Find all matches in the input data.
        
        Args:
            data_gpu: Input data on GPU (uint8)
            hash_table: Ignored (kept for API compatibility)
            min_match: Minimum match length
            max_match: Maximum match length
        
        Returns:
            CuPy array of packed matches: (distance << 16) | length
        """
        data_size = len(data_gpu)
        
        # Allocate output array
        matches = cp.zeros(data_size, dtype=cp.uint32)
        
        if data_size < min_match:
            return matches
        
        # Calculate grid dimensions
        blocks = (data_size + self.threads_per_block - 1) // self.threads_per_block
        
        # Launch kernel
        _find_matches_direct_kernel[blocks, self.threads_per_block](
            data_gpu,
            matches,
            data_size,
            self.window_size,
            min_match,
            max_match,
            self.search_limit
        )
        
        # Synchronize
        cp.cuda.Stream.null.synchronize()
        
        return matches
    
    def find_matches_cpu(self, matches_gpu: "cp.ndarray") -> np.ndarray:
        """
        Transfer matches to CPU.
        
        Args:
            matches_gpu: Matches array on GPU
        
        Returns:
            NumPy array of matches
        """
        return cp.asnumpy(matches_gpu)
    
    @staticmethod
    def unpack_match(packed: int) -> Tuple[int, int]:
        """
        Unpack a match into distance and length.
        
        Args:
            packed: Packed match value
        
        Returns:
            Tuple of (distance, length)
        """
        distance = packed >> 16
        length = packed & 0xFFFF
        return distance, length
    
    @staticmethod
    def pack_match(distance: int, length: int) -> int:
        """
        Pack distance and length into single value.
        
        Args:
            distance: Match distance
            length: Match length
        
        Returns:
            Packed value
        """
        return (distance << 16) | length
