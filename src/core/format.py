"""
File Format Handler for Histone Archiver (.hst files)

File Format Specification:
    Header (20 bytes):
    ├── Magic Number: "HS" (2 bytes) - Histone Signature
    ├── Version Major: uint8 (1 byte)
    ├── Version Minor: uint8 (1 byte)
    ├── Algorithm: uint8 (1 byte)
    ├── Flags: uint8 (1 byte)
    ├── Chunk Size: uint32 (4 bytes)
    ├── Original Size: uint64 (8 bytes)
    └── Reserved: 2 bytes
    
    Data Blocks (variable):
    ├── Block Header (8 bytes):
    │   ├── Compressed Size: uint32 (4 bytes)
    │   └── Uncompressed Size: uint32 (4 bytes)
    └── Compressed Data: (variable)
    
    Footer (4 bytes):
    └── CRC32 Checksum
"""

import struct
from dataclasses import dataclass
from typing import BinaryIO, Optional
from enum import IntEnum
import zlib


class Algorithm(IntEnum):
    """Compression algorithm identifiers."""
    LZ77 = 1
    LZ77_GPU = 2  # GPU-accelerated variant


class CompressionMode(IntEnum):
    """Compression mode identifiers based on chromatin states."""
    EUCHROMATIN = 1      # Fast, loose compression (levels 1-3)
    NUCLEOSOME = 2       # Balanced compression (levels 4-6)
    HETEROCHROMATIN = 3  # Maximum compression (levels 7-9)


class FormatError(Exception):
    """Raised when file format is invalid."""
    pass


@dataclass
class CompressionStats:
    """Statistics from a compression operation."""
    original_size: int
    compressed_size: int
    compression_ratio: float
    elapsed_time: float  # seconds
    throughput: float  # MB/s
    chunk_count: int
    used_gpu: bool
    mode: str = "nucleosome"
    
    def __str__(self) -> str:
        mode_emoji = {"euchromatin": "🟢", "nucleosome": "🟡", "heterochromatin": "🔴"}
        emoji = mode_emoji.get(self.mode, "🧬")
        return (
            f"CompressionStats(\n"
            f"  Mode: {emoji} {self.mode.title()}\n"
            f"  Original: {self.original_size:,} bytes\n"
            f"  Compressed: {self.compressed_size:,} bytes\n"
            f"  Ratio: {self.compression_ratio:.2f}x\n"
            f"  Time: {self.elapsed_time:.3f}s\n"
            f"  Throughput: {self.throughput:.2f} MB/s\n"
            f"  Chunks: {self.chunk_count}\n"
            f"  GPU: {self.used_gpu}\n"
            f")"
        )


@dataclass
class FileHeader:
    """Histone file header."""
    magic: bytes = b"HS"  # Histone Signature
    version_major: int = 1
    version_minor: int = 0
    algorithm: Algorithm = Algorithm.LZ77
    flags: int = 0
    chunk_size: int = 65536  # 64KB default
    original_size: int = 0
    
    HEADER_SIZE = 20  # Total header size in bytes
    MAGIC = b"HS"  # Histone Signature
    
    def to_bytes(self) -> bytes:
        """Serialize header to bytes."""
        return struct.pack(
            "<2sBBBBIQxx",  # Little-endian, 2 extra bytes for alignment
            self.magic,
            self.version_major,
            self.version_minor,
            self.algorithm,
            self.flags,
            self.chunk_size,
            self.original_size,
        )
    
    @classmethod
    def from_bytes(cls, data: bytes) -> "FileHeader":
        """Deserialize header from bytes."""
        if len(data) < cls.HEADER_SIZE:
            raise FormatError(f"Header too short: {len(data)} < {cls.HEADER_SIZE}")
        
        try:
            magic, ver_major, ver_minor, algo, flags, chunk_size, orig_size = struct.unpack(
                "<2sBBBBIQ",
                data[:18]
            )
        except struct.error as e:
            raise FormatError(f"Failed to parse header: {e}")
        
        if magic != cls.MAGIC:
            raise FormatError(f"Invalid magic number: {magic!r} (expected {cls.MAGIC!r})")
        
        return cls(
            magic=magic,
            version_major=ver_major,
            version_minor=ver_minor,
            algorithm=Algorithm(algo),
            flags=flags,
            chunk_size=chunk_size,
            original_size=orig_size,
        )


@dataclass
class BlockHeader:
    """Compressed block header."""
    compressed_size: int
    uncompressed_size: int
    
    SIZE = 8  # bytes
    
    def to_bytes(self) -> bytes:
        """Serialize block header to bytes."""
        return struct.pack("<II", self.compressed_size, self.uncompressed_size)
    
    @classmethod
    def from_bytes(cls, data: bytes) -> "BlockHeader":
        """Deserialize block header from bytes."""
        if len(data) < cls.SIZE:
            raise FormatError(f"Block header too short: {len(data)} < {cls.SIZE}")
        
        comp_size, uncomp_size = struct.unpack("<II", data[:cls.SIZE])
        return cls(compressed_size=comp_size, uncompressed_size=uncomp_size)


class FileFormat:
    """
    Handles reading and writing Histone (.hst) files.
    
    Usage:
        # Writing
        with open("output.hst", "wb") as f:
            writer = FileFormat.create_writer(f, original_size=len(data))
            for chunk in chunks:
                writer.write_block(compressed_chunk, len(original_chunk))
            writer.finalize()
        
        # Reading
        with open("input.hst", "rb") as f:
            reader = FileFormat.create_reader(f)
            header = reader.get_header()
            for block_data, uncompressed_size in reader.read_blocks():
                # decompress block_data
    """
    
    def __init__(self, file: BinaryIO, mode: str = "r"):
        """Initialize file format handler."""
        self.file = file
        self.mode = mode
        self.header: Optional[FileHeader] = None
        self._crc = 0
        self._block_count = 0
        self._pending_crc_data: Optional[bytes] = None  # Store partial read for CRC
    
    @classmethod
    def create_writer(
        cls,
        file: BinaryIO,
        original_size: int,
        chunk_size: int = 65536,
        algorithm: Algorithm = Algorithm.LZ77,
    ) -> "FileFormat":
        """Create a writer for a new .hst file."""
        handler = cls(file, mode="w")
        handler.header = FileHeader(
            original_size=original_size,
            chunk_size=chunk_size,
            algorithm=algorithm,
        )
        # Write header
        file.write(handler.header.to_bytes())
        handler._crc = 0
        return handler
    
    @classmethod
    def create_reader(cls, file: BinaryIO) -> "FileFormat":
        """Create a reader for an existing .hst file."""
        handler = cls(file, mode="r")
        # Read header
        header_data = file.read(FileHeader.HEADER_SIZE)
        handler.header = FileHeader.from_bytes(header_data)
        handler._crc = 0
        return handler
    
    def get_header(self) -> FileHeader:
        """Get the file header."""
        if self.header is None:
            raise FormatError("Header not initialized")
        return self.header
    
    def write_block(self, compressed_data: bytes, uncompressed_size: int) -> None:
        """Write a compressed block to the file."""
        if self.mode != "w":
            raise FormatError("File not opened for writing")
        
        # Write block header
        block_header = BlockHeader(
            compressed_size=len(compressed_data),
            uncompressed_size=uncompressed_size,
        )
        self.file.write(block_header.to_bytes())
        
        # Write compressed data
        self.file.write(compressed_data)
        
        # Update CRC
        self._crc = zlib.crc32(compressed_data, self._crc)
        self._block_count += 1
    
    def read_blocks(self):
        """
        Generator that yields (compressed_data, uncompressed_size) for each block.
        """
        if self.mode != "r":
            raise FormatError("File not opened for reading")
        
        while True:
            # Try to read block header
            block_header_data = self.file.read(BlockHeader.SIZE)
            if len(block_header_data) == 0:
                break  # End of blocks
            if len(block_header_data) == 4:
                # This is the CRC footer - save it for verification
                self._pending_crc_data = block_header_data
                break
            if len(block_header_data) < BlockHeader.SIZE:
                # Partial read - could be CRC at end
                self._pending_crc_data = block_header_data
                break
            
            block_header = BlockHeader.from_bytes(block_header_data)
            
            # Read compressed data
            compressed_data = self.file.read(block_header.compressed_size)
            if len(compressed_data) < block_header.compressed_size:
                raise FormatError("Unexpected end of file in block data")
            
            # Update CRC
            self._crc = zlib.crc32(compressed_data, self._crc)
            self._block_count += 1
            
            yield compressed_data, block_header.uncompressed_size
    
    def finalize(self) -> None:
        """Finalize the file by writing the CRC footer."""
        if self.mode != "w":
            raise FormatError("File not opened for writing")
        
        # Write CRC32 footer
        self.file.write(struct.pack("<I", self._crc & 0xFFFFFFFF))
    
    def verify_crc(self) -> bool:
        """Verify the CRC checksum (call after reading all blocks)."""
        if self.mode != "r":
            raise FormatError("File not opened for reading")
        
        # Use pending CRC data if we already read it during block reading
        if self._pending_crc_data and len(self._pending_crc_data) >= 4:
            stored_crc_data = self._pending_crc_data[:4]
        else:
            # Read stored CRC from file
            stored_crc_data = self.file.read(4)
            if len(stored_crc_data) < 4:
                raise FormatError("Missing CRC footer")
        
        stored_crc = struct.unpack("<I", stored_crc_data)[0]
        return stored_crc == (self._crc & 0xFFFFFFFF)
    
    @property
    def block_count(self) -> int:
        """Get the number of blocks processed."""
        return self._block_count


def get_compression_mode(level: int) -> str:
    """Get the compression mode name for a given level."""
    if level <= 3:
        return "euchromatin"
    elif level <= 6:
        return "nucleosome"
    else:
        return "heterochromatin"
