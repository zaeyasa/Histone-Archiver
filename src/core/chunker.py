"""
File Chunker for FireCompress

Splits input files into fixed-size chunks for parallel processing.
Default chunk size is 64KB, which fits well in GPU shared memory.
"""

from typing import Iterator, BinaryIO, Callable, Optional
from dataclasses import dataclass
import os


@dataclass
class Chunk:
    """Represents a chunk of data."""
    index: int
    data: bytes
    offset: int  # Byte offset in original file
    is_last: bool
    
    @property
    def size(self) -> int:
        return len(self.data)


class Chunker:
    """
    Splits files or byte streams into fixed-size chunks.
    
    Usage:
        chunker = Chunker(chunk_size=65536)
        
        # From file
        for chunk in chunker.chunk_file("input.txt"):
            process(chunk)
        
        # From bytes
        for chunk in chunker.chunk_bytes(data):
            process(chunk)
    """
    
    def __init__(self, chunk_size: int = 65536):
        """
        Initialize chunker.
        
        Args:
            chunk_size: Size of each chunk in bytes (default: 64KB)
        """
        if chunk_size <= 0:
            raise ValueError("Chunk size must be positive")
        if chunk_size > 256 * 1024 * 1024:  # 256MB max
            raise ValueError("Chunk size too large (max 256MB)")
        
        self.chunk_size = chunk_size
    
    def chunk_file(
        self,
        filepath: str,
        progress_callback: Optional[Callable[[int, int], None]] = None
    ) -> Iterator[Chunk]:
        """
        Read a file and yield chunks.
        
        Args:
            filepath: Path to input file
            progress_callback: Optional callback(bytes_read, total_bytes)
        
        Yields:
            Chunk objects
        """
        file_size = os.path.getsize(filepath)
        
        with open(filepath, "rb") as f:
            yield from self._chunk_stream(f, file_size, progress_callback)
    
    def chunk_bytes(
        self,
        data: bytes,
        progress_callback: Optional[Callable[[int, int], None]] = None
    ) -> Iterator[Chunk]:
        """
        Split bytes into chunks.
        
        Args:
            data: Input bytes
            progress_callback: Optional callback(bytes_read, total_bytes)
        
        Yields:
            Chunk objects
        """
        total_size = len(data)
        offset = 0
        index = 0
        
        while offset < total_size:
            end = min(offset + self.chunk_size, total_size)
            chunk_data = data[offset:end]
            is_last = end >= total_size
            
            yield Chunk(
                index=index,
                data=chunk_data,
                offset=offset,
                is_last=is_last,
            )
            
            offset = end
            index += 1
            
            if progress_callback:
                progress_callback(offset, total_size)
    
    def _chunk_stream(
        self,
        stream: BinaryIO,
        total_size: int,
        progress_callback: Optional[Callable[[int, int], None]] = None
    ) -> Iterator[Chunk]:
        """
        Read a stream and yield chunks.
        
        Args:
            stream: Input binary stream
            total_size: Total size of data (for progress tracking)
            progress_callback: Optional callback(bytes_read, total_bytes)
        
        Yields:
            Chunk objects
        """
        offset = 0
        index = 0
        
        while True:
            chunk_data = stream.read(self.chunk_size)
            if not chunk_data:
                break
            
            bytes_remaining = total_size - offset - len(chunk_data)
            is_last = bytes_remaining <= 0
            
            yield Chunk(
                index=index,
                data=chunk_data,
                offset=offset,
                is_last=is_last,
            )
            
            offset += len(chunk_data)
            index += 1
            
            if progress_callback:
                progress_callback(offset, total_size)
    
    def count_chunks(self, size: int) -> int:
        """
        Calculate how many chunks a given size will produce.
        
        Args:
            size: Total size in bytes
        
        Returns:
            Number of chunks
        """
        if size <= 0:
            return 0
        return (size + self.chunk_size - 1) // self.chunk_size
    
    def merge_chunks(self, chunks: Iterator[Chunk]) -> bytes:
        """
        Merge chunks back into a single bytes object.
        
        Args:
            chunks: Iterator of Chunk objects
        
        Returns:
            Merged bytes
        """
        result = bytearray()
        for chunk in sorted(chunks, key=lambda c: c.index):
            result.extend(chunk.data)
        return bytes(result)
