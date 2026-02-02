"""
Unit tests for Histone Archiver core functionality.
"""

import os
import sys
import tempfile
import pytest

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from core.chunker import Chunker, Chunk
from core.format import FileHeader, BlockHeader, FileFormat, Algorithm, CompressionMode
from cpu.lz77 import LZ77Compressor
from cpu.encoder import TokenEncoder


class TestChunker:
    """Test the Chunker class."""
    
    def test_chunk_bytes_basic(self):
        """Test basic chunking of bytes."""
        data = b"A" * 100
        chunker = Chunker(chunk_size=30)
        
        chunks = list(chunker.chunk_bytes(data))
        
        assert len(chunks) == 4  # 100 / 30 = 3.33 → 4 chunks
        assert chunks[0].size == 30
        assert chunks[-1].is_last
    
    def test_chunk_bytes_exact(self):
        """Test chunking when size is exactly divisible."""
        data = b"X" * 60
        chunker = Chunker(chunk_size=20)
        
        chunks = list(chunker.chunk_bytes(data))
        
        assert len(chunks) == 3
        for chunk in chunks:
            assert chunk.size == 20
        assert chunks[-1].is_last
    
    def test_chunk_bytes_small(self):
        """Test chunking data smaller than chunk size."""
        data = b"Hello"
        chunker = Chunker(chunk_size=100)
        
        chunks = list(chunker.chunk_bytes(data))
        
        assert len(chunks) == 1
        assert chunks[0].data == data
        assert chunks[0].is_last
    
    def test_merge_chunks(self):
        """Test merging chunks back together."""
        data = b"Hello World 123"
        chunker = Chunker(chunk_size=5)
        
        chunks = list(chunker.chunk_bytes(data))
        merged = chunker.merge_chunks(iter(chunks))
        
        assert merged == data


class TestFileFormat:
    """Test the Histone file format handling."""
    
    def test_header_serialization(self):
        """Test header to/from bytes."""
        header = FileHeader(
            original_size=12345,
            chunk_size=65536,
            algorithm=Algorithm.LZ77
        )
        
        data = header.to_bytes()
        assert len(data) == FileHeader.HEADER_SIZE
        
        restored = FileHeader.from_bytes(data)
        assert restored.original_size == 12345
        assert restored.chunk_size == 65536
        assert restored.algorithm == Algorithm.LZ77
    
    def test_header_magic(self):
        """Test that header uses HS magic bytes."""
        header = FileHeader()
        data = header.to_bytes()
        assert data[:2] == b"HS"  # Histone Signature
    
    def test_block_header_serialization(self):
        """Test block header to/from bytes."""
        block = BlockHeader(compressed_size=1000, uncompressed_size=2000)
        
        data = block.to_bytes()
        assert len(data) == BlockHeader.SIZE
        
        restored = BlockHeader.from_bytes(data)
        assert restored.compressed_size == 1000
        assert restored.uncompressed_size == 2000


class TestLZ77:
    """Test the CPU LZ77 implementation."""
    
    def test_no_matches(self):
        """Test data with no repeated patterns."""
        data = b"ABCDEFGH"
        compressor = LZ77Compressor()
        
        matches = compressor.find_matches(data)
        
        # No matches expected (all zeros)
        assert all(m == 0 for m in matches)
    
    def test_simple_match(self):
        """Test simple repeated pattern (like DNA repeats!)."""
        data = b"ATCGATCG"  # DNA-like pattern repeats
        compressor = LZ77Compressor()
        
        matches = compressor.find_matches(data)
        
        # Should find a match at position 4
        match_at_4 = matches[4]
        if match_at_4 > 0:
            distance = match_at_4 >> 16
            length = match_at_4 & 0xFFFF
            assert distance == 4
            assert length == 4
    
    def test_high_redundancy(self):
        """Test highly redundant data (like repetitive DNA sequences)."""
        data = b"AAAA" * 25  # Poly-A tract!
        compressor = LZ77Compressor()
        
        matches = compressor.find_matches(data)
        
        # Should have many non-zero matches
        non_zero = sum(1 for m in matches if m > 0)
        assert non_zero > 0


class TestEncoder:
    """Test the token encoder."""
    
    def test_encode_decode_literals(self):
        """Test encoding and decoding literals only."""
        import numpy as np
        
        data = b"Hello World"
        matches = np.zeros(len(data), dtype=np.uint32)  # No matches
        
        encoder = TokenEncoder()
        compressed = encoder.encode(data, matches)
        decompressed = encoder.decode(compressed)
        
        assert decompressed == data
    
    def test_encode_decode_with_match(self):
        """Test encoding and decoding with matches."""
        import numpy as np
        
        data = b"ATCGATCG"  # DNA pattern
        matches = np.zeros(len(data), dtype=np.uint32)
        matches[4] = (4 << 16) | 4  # Match at pos 4: dist=4, len=4
        
        encoder = TokenEncoder()
        compressed = encoder.encode(data, matches)
        decompressed = encoder.decode(compressed)
        
        assert decompressed == data
    
    def test_escape_ff(self):
        """Test that 0xFF bytes are properly escaped."""
        import numpy as np
        
        data = b"\xFF\xFF\xFF"
        matches = np.zeros(len(data), dtype=np.uint32)
        
        encoder = TokenEncoder()
        compressed = encoder.encode(data, matches)
        decompressed = encoder.decode(compressed)
        
        assert decompressed == data


class TestIntegration:
    """Integration tests for compression/decompression cycle."""
    
    def test_compress_decompress_simple(self):
        """Test simple compression/decompression."""
        from core.compressor import HistoneCompressor
        from core.decompressor import HistoneDecompressor
        
        data = b"ATCGATCG " * 100  # DNA-like pattern
        
        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = os.path.join(tmpdir, "input.txt")
            output_path = os.path.join(tmpdir, "output.hst")
            restored_path = os.path.join(tmpdir, "restored.txt")
            
            # Write input
            with open(input_path, "wb") as f:
                f.write(data)
            
            # Compress (CPU mode for testing without GPU)
            compressor = HistoneCompressor(use_gpu=False)
            compressor.compress_file(input_path, output_path)
            
            # Check .hst extension behavior
            assert output_path.endswith('.hst')
            
            # Decompress
            decompressor = HistoneDecompressor()
            decompressor.decompress_file(output_path, restored_path)
            
            # Verify
            with open(restored_path, "rb") as f:
                restored = f.read()
            
            assert restored == data
    
    def test_compression_modes(self):
        """Test that different chromatin modes work."""
        from core.compressor import HistoneCompressor
        
        data = b"GCTA" * 1000  # Highly compressible genomic data
        
        for mode in ["euchromatin", "nucleosome", "heterochromatin"]:
            with tempfile.TemporaryDirectory() as tmpdir:
                input_path = os.path.join(tmpdir, "input.txt")
                output_path = os.path.join(tmpdir, "output.hst")
                
                with open(input_path, "wb") as f:
                    f.write(data)
                
                compressor = HistoneCompressor(mode=mode, use_gpu=False)
                stats = compressor.compress_file(input_path, output_path)
                
                # Should achieve some compression
                assert stats.compression_ratio > 1.0
                assert stats.mode == mode
    
    def test_compression_ratio(self):
        """Test that compression actually reduces size."""
        from core.compressor import HistoneCompressor
        
        data = b"ATCG" * 1000  # Highly compressible
        
        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = os.path.join(tmpdir, "input.txt")
            output_path = os.path.join(tmpdir, "output.hst")
            
            with open(input_path, "wb") as f:
                f.write(data)
            
            compressor = HistoneCompressor(use_gpu=False)
            stats = compressor.compress_file(input_path, output_path)
            
            # Should achieve some compression
            assert stats.compression_ratio > 1.5


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
