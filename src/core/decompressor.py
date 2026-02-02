"""
HistoneDecompressor - Decompression Engine

Handles decompression of .hst files created by HistoneCompressor.
Decompression is primarily CPU-based as it's inherently sequential.

Usage:
    from histone import HistoneDecompressor
    
    dc = HistoneDecompressor()
    dc.decompress_file('compressed.hst', 'restored.txt')
"""

import os
import time
from typing import Optional, Callable

from .format import FileFormat, CompressionStats
from cpu.encoder import TokenEncoder


class HistoneDecompressor:
    """
    Decompression engine for Histone archive files.
    
    Unwraps data from histone-like packaging back to its original form.
    Decompression is CPU-based because LZ77 decompression is
    inherently sequential (each output depends on previous outputs).
    
    Usage:
        decompressor = HistoneDecompressor()
        decompressor.decompress_file('input.hst', 'output.txt')
    """
    
    def __init__(self, progress: bool = False):
        """
        Initialize decompressor.
        
        Args:
            progress: Show progress output
        """
        self.progress = progress
        self._encoder = TokenEncoder()
    
    def decompress_file(
        self,
        input_path: str,
        output_path: str,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        verify: bool = True
    ) -> CompressionStats:
        """
        Decompress a .hst file.
        
        Args:
            input_path: Path to .hst file
            output_path: Path to output file
            progress_callback: Optional callback(bytes_processed, total_bytes)
            verify: Verify CRC checksum (default: True)
        
        Returns:
            CompressionStats with decompression information
        
        Raises:
            FormatError: If file format is invalid
            ValueError: If CRC check fails
        """
        start_time = time.time()
        
        compressed_size = os.path.getsize(input_path)
        total_decompressed = 0
        chunk_count = 0
        
        with open(input_path, "rb") as in_file:
            # Create format reader
            reader = FileFormat.create_reader(in_file)
            header = reader.get_header()
            
            original_size = header.original_size
            
            with open(output_path, "wb") as out_file:
                # Process blocks
                for compressed_block, uncompressed_size in reader.read_blocks():
                    # Decompress block
                    decompressed = self._encoder.decode(compressed_block)
                    
                    # Verify size
                    if len(decompressed) != uncompressed_size:
                        raise ValueError(
                            f"Decompressed size mismatch: "
                            f"{len(decompressed)} != {uncompressed_size}"
                        )
                    
                    # Write to output
                    out_file.write(decompressed)
                    
                    total_decompressed += len(decompressed)
                    chunk_count += 1
                    
                    if progress_callback:
                        progress_callback(total_decompressed, original_size)
                    
                    if self.progress:
                        pct = (total_decompressed / original_size) * 100
                        print(f"\r🧬 Decompressing: {pct:.1f}%", end="", flush=True)
            
            # Verify CRC
            if verify:
                if not reader.verify_crc():
                    raise ValueError("CRC checksum verification failed - data may be corrupted")
        
        if self.progress:
            print()  # Newline after progress
        
        # Calculate stats
        elapsed = time.time() - start_time
        
        return CompressionStats(
            original_size=total_decompressed,
            compressed_size=compressed_size,
            compression_ratio=total_decompressed / compressed_size if compressed_size > 0 else 1.0,
            elapsed_time=elapsed,
            throughput=(total_decompressed / 1024 / 1024) / elapsed if elapsed > 0 else 0,
            chunk_count=chunk_count,
            used_gpu=False  # Decompression is CPU-only
        )
    
    def decompress_bytes(self, compressed: bytes) -> bytes:
        """
        Decompress raw bytes.
        
        Args:
            compressed: Compressed bytes (without file format header)
        
        Returns:
            Decompressed bytes
        """
        return self._encoder.decode(compressed)
    
    def get_file_info(self, input_path: str) -> dict:
        """
        Get information about a .hst file without decompressing.
        
        Args:
            input_path: Path to .hst file
        
        Returns:
            Dictionary with file information
        """
        with open(input_path, "rb") as f:
            reader = FileFormat.create_reader(f)
            header = reader.get_header()
            
            return {
                "version": f"{header.version_major}.{header.version_minor}",
                "algorithm": header.algorithm.name,
                "chunk_size": header.chunk_size,
                "original_size": header.original_size,
                "compressed_size": os.path.getsize(input_path),
                "compression_ratio": header.original_size / os.path.getsize(input_path),
            }
