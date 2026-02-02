"""
Token Encoder for FireCompress

Encodes LZ77 matches and literals into a compressed byte stream.

Token Format:
    - Literals: bytes 0x00-0xFE are passed through directly
    - Match flag: 0xFF followed by:
        - Distance: 2 bytes (little-endian, uint16)
        - Length: 2 bytes (little-endian, uint16)
    - Escaped 0xFF: 0xFF 0x00 0x00 0x00 0x00 (match with distance=0 means literal 0xFF)

Note: We use distance=0 as escape for literal 0xFF since distance=0 is never valid.
"""

import struct
from typing import Tuple
import numpy as np


# Constants
MATCH_FLAG = 0xFF
MIN_MATCH_LENGTH = 4
MAX_MATCH_LENGTH = 258
MAX_DISTANCE = 32768  # 32KB window


class TokenEncoder:
    """
    Encodes matched/literal data into compressed format.
    
    Usage:
        encoder = TokenEncoder()
        compressed = encoder.encode(original_data, matches_array)
        
        # Or for decompression:
        decompressed = encoder.decode(compressed)
    """
    
    def encode(self, data: bytes, matches: np.ndarray) -> bytes:
        """
        Encode data using match information.
        
        Args:
            data: Original input data
            matches: Array of (distance << 16) | length from LZ77
        
        Returns:
            Compressed byte stream
        """
        output = bytearray()
        i = 0
        n = len(data)
        
        while i < n:
            match_info = matches[i] if i < len(matches) else 0
            distance = match_info >> 16
            length = match_info & 0xFFFF
            
            if length >= MIN_MATCH_LENGTH and distance > 0:
                # Encode match: FLAG + DISTANCE + LENGTH
                output.append(MATCH_FLAG)
                output.extend(struct.pack("<HH", distance, length))
                i += length
            else:
                # Encode literal
                byte = data[i]
                if byte == MATCH_FLAG:
                    # Escape 0xFF: write as match with distance=0
                    output.append(MATCH_FLAG)
                    output.extend(struct.pack("<HH", 0, 0))
                else:
                    output.append(byte)
                i += 1
        
        return bytes(output)
    
    def decode(self, compressed: bytes) -> bytes:
        """
        Decode compressed data back to original.
        
        Args:
            compressed: Compressed byte stream
        
        Returns:
            Decompressed bytes
        """
        output = bytearray()
        i = 0
        n = len(compressed)
        
        while i < n:
            byte = compressed[i]
            
            if byte == MATCH_FLAG:
                # Check if we have enough bytes for match data
                if i + 4 >= n:
                    # Not enough data, treat as error or end
                    break
                
                # Read distance and length
                distance, length = struct.unpack("<HH", compressed[i+1:i+5])
                
                if distance == 0 and length == 0:
                    # Escaped 0xFF literal
                    output.append(MATCH_FLAG)
                else:
                    # Copy from history
                    if distance > len(output):
                        raise ValueError(
                            f"Invalid match: distance {distance} > "
                            f"output length {len(output)}"
                        )
                    
                    start = len(output) - distance
                    for j in range(length):
                        # Handle overlapping copies
                        output.append(output[start + j])
                
                i += 5  # FLAG + 2 bytes distance + 2 bytes length
            else:
                # Literal byte
                output.append(byte)
                i += 1
        
        return bytes(output)
    
    def get_stats(self, data: bytes, matches: np.ndarray) -> dict:
        """
        Get encoding statistics without actually encoding.
        
        Args:
            data: Original input data
            matches: Match array from LZ77
        
        Returns:
            Dictionary with statistics
        """
        literal_count = 0
        match_count = 0
        total_match_length = 0
        
        i = 0
        n = len(data)
        
        while i < n:
            match_info = matches[i] if i < len(matches) else 0
            length = match_info & 0xFFFF
            
            if length >= MIN_MATCH_LENGTH:
                match_count += 1
                total_match_length += length
                i += length
            else:
                literal_count += 1
                i += 1
        
        # Estimate compressed size
        # Literals: 1 byte each (plus 4 bytes extra for 0xFF escape)
        # Matches: 5 bytes each (flag + distance + length)
        ff_count = sum(1 for b in data if b == MATCH_FLAG)
        literal_size = literal_count + (ff_count * 4)  # Extra bytes for escapes
        match_size = match_count * 5
        estimated_size = literal_size + match_size
        
        return {
            "original_size": len(data),
            "estimated_size": estimated_size,
            "literal_count": literal_count,
            "match_count": match_count,
            "avg_match_length": total_match_length / match_count if match_count > 0 else 0,
            "compression_ratio": len(data) / estimated_size if estimated_size > 0 else 1.0,
        }


def create_encoder() -> TokenEncoder:
    """Factory function to create a TokenEncoder."""
    return TokenEncoder()
