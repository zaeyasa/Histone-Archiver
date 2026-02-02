"""
CPU-based LZ77 Compression Implementation

This is the reference implementation and CPU fallback for when GPU is unavailable.
Uses a sliding window approach with hash-based match finding.

Algorithm:
    1. Build hash table from 3-byte sequences
    2. For each position, look up potential match in hash table
    3. Extend match as far as possible
    4. Encode as match token (distance, length) or literal

Parameters:
    - Window size: 32KB (maximum lookback distance)
    - Minimum match: 4 bytes
    - Maximum match: 258 bytes
    - Hash size: 64K entries (16-bit hash)
"""

from typing import List, Tuple, Optional
import numpy as np
from dataclasses import dataclass


@dataclass
class Match:
    """Represents a match found during compression."""
    position: int  # Position in input
    distance: int  # Distance back to match
    length: int    # Match length
    
    def is_valid(self) -> bool:
        return self.length >= 4


class LZ77Compressor:
    """
    LZ77 compression using sliding window with hash table.
    
    This is the CPU reference implementation. The GPU version will
    parallelize the hash table building and match finding.
    
    Usage:
        compressor = LZ77Compressor()
        matches = compressor.find_matches(data)
        # Then encode using TokenEncoder
    """
    
    def __init__(
        self,
        window_size: int = 32768,  # 32KB
        min_match: int = 4,
        max_match: int = 258,
        hash_bits: int = 16,
    ):
        """
        Initialize LZ77 compressor.
        
        Args:
            window_size: Maximum lookback distance (default: 32KB)
            min_match: Minimum match length (default: 4)
            max_match: Maximum match length (default: 258)
            hash_bits: Hash table size as power of 2 (default: 16 = 64K entries)
        """
        self.window_size = window_size
        self.min_match = min_match
        self.max_match = max_match
        self.hash_size = 1 << hash_bits
        self.hash_mask = self.hash_size - 1
        
        # Hash table: stores position of last occurrence of each hash
        self._hash_table: np.ndarray = np.full(self.hash_size, -1, dtype=np.int32)
        # Chain table: for hash collisions, stores previous position with same hash
        self._chain: Optional[np.ndarray] = None
    
    def _compute_hash(self, data: bytes, pos: int) -> int:
        """
        Compute hash for 3-byte sequence at position.
        
        Uses a simple but fast multiplicative hash.
        """
        if pos + 2 >= len(data):
            return 0
        
        # Simple hash: combine 3 bytes
        h = data[pos]
        h = (h << 5) ^ data[pos + 1]
        h = (h << 5) ^ data[pos + 2]
        return h & self.hash_mask
    
    def find_matches(self, data: bytes) -> np.ndarray:
        """
        Find all matches in the input data.
        
        Args:
            data: Input bytes to compress
        
        Returns:
            Array of packed matches: (distance << 16) | length
            Index corresponds to position in input.
            Value of 0 means no match (literal).
        """
        n = len(data)
        if n < self.min_match:
            return np.zeros(n, dtype=np.uint32)
        
        # Reset hash table
        self._hash_table.fill(-1)
        
        # Output: packed (distance << 16) | length
        matches = np.zeros(n, dtype=np.uint32)
        
        pos = 0
        while pos < n - 2:
            # Compute hash for current position
            h = self._compute_hash(data, pos)
            
            # Look up previous position with same hash
            ref_pos = self._hash_table[h]
            
            # Update hash table with current position
            self._hash_table[h] = pos
            
            # Check if we have a valid match
            if ref_pos >= 0 and (pos - ref_pos) <= self.window_size:
                # Verify match and extend
                match_len = self._extend_match(data, ref_pos, pos)
                
                if match_len >= self.min_match:
                    distance = pos - ref_pos
                    matches[pos] = (distance << 16) | match_len
                    
                    # Update hash table for skipped positions
                    for skip in range(1, match_len):
                        if pos + skip < n - 2:
                            skip_hash = self._compute_hash(data, pos + skip)
                            self._hash_table[skip_hash] = pos + skip
                    
                    pos += match_len
                    continue
            
            pos += 1
        
        return matches
    
    def _extend_match(self, data: bytes, ref_pos: int, cur_pos: int) -> int:
        """
        Extend a match as far as possible.
        
        Args:
            data: Input data
            ref_pos: Reference position (earlier in data)
            cur_pos: Current position
        
        Returns:
            Match length
        """
        n = len(data)
        max_len = min(self.max_match, n - cur_pos)
        
        length = 0
        while length < max_len and data[ref_pos + length] == data[cur_pos + length]:
            length += 1
        
        return length
    
    def get_literals_and_matches(
        self,
        data: bytes,
        matches: np.ndarray
    ) -> List[Tuple[str, ...]]:
        """
        Convert matches array to a list of tokens.
        
        Args:
            data: Original input data
            matches: Packed matches array from find_matches()
        
        Returns:
            List of tuples: ('literal', byte) or ('match', distance, length)
        """
        tokens = []
        pos = 0
        
        while pos < len(data):
            match_info = matches[pos]
            distance = match_info >> 16
            length = match_info & 0xFFFF
            
            if length >= self.min_match:
                tokens.append(('match', distance, length))
                pos += length
            else:
                tokens.append(('literal', data[pos]))
                pos += 1
        
        return tokens


class LZ77Decompressor:
    """
    LZ77 decompression.
    
    Reconstructs original data from match tokens.
    """
    
    def decompress_tokens(
        self,
        tokens: List[Tuple[str, ...]],
    ) -> bytes:
        """
        Decompress a list of tokens.
        
        Args:
            tokens: List of ('literal', byte) or ('match', distance, length)
        
        Returns:
            Decompressed bytes
        """
        output = bytearray()
        
        for token in tokens:
            if token[0] == 'literal':
                output.append(token[1])
            elif token[0] == 'match':
                distance = token[1]
                length = token[2]
                
                # Copy from history
                start = len(output) - distance
                for i in range(length):
                    # Handle overlapping copies (RLE-like)
                    output.append(output[start + i])
        
        return bytes(output)
