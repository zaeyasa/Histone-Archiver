"""
HistoneCompressor - Main Compression Engine

The primary interface for GPU-accelerated compression.
Automatically uses GPU when available, falls back to CPU otherwise.

Compression Modes (based on chromatin states):
    🟢 Euchromatin (levels 1-3): Fast, loose compression
    🟡 Nucleosome (levels 4-6): Balanced compression (default)
    🔴 Heterochromatin (levels 7-9): Maximum compression

Usage:
    from histone import HistoneCompressor
    
    # Basic usage
    hc = HistoneCompressor()
    hc.compress_file('genome.txt', 'genome.hst')
    
    # With specific mode
    hc = HistoneCompressor(mode='heterochromatin')  # Maximum compression
    hc = HistoneCompressor(mode='euchromatin')      # Fastest
    
    # Or with level
    hc = HistoneCompressor(level=9)  # Same as heterochromatin
"""

import os
import time
from typing import Optional, Callable
import numpy as np

from .format import FileFormat, FileHeader, CompressionStats, Algorithm, get_compression_mode
from .chunker import Chunker

# Import CPU fallback
from cpu.lz77 import LZ77Compressor
from cpu.encoder import TokenEncoder

# Try to import GPU modules
try:
    from gpu.memory import GPUMemoryManager, check_gpu_available
    from gpu.matcher import GPUMatcher
    import cupy as cp
    GPU_MODULES_AVAILABLE = True
except ImportError:
    GPU_MODULES_AVAILABLE = False
    check_gpu_available = lambda: (False, "GPU modules not installed")


# Compression mode presets (inspired by chromatin structure)
MODE_PRESETS = {
    # Euchromatin: loose, fast access (like transcriptionally active DNA)
    "euchromatin": {"levels": [1, 2, 3], "default_level": 2},
    # Nucleosome: balanced packaging
    "nucleosome": {"levels": [4, 5, 6], "default_level": 6},
    # Heterochromatin: tight, maximum compression (like inactive DNA)
    "heterochromatin": {"levels": [7, 8, 9], "default_level": 8},
}

# Level-specific settings
LEVEL_PRESETS = {
    1: {"window_size": 4096, "chain_length": 1},    # Fastest
    2: {"window_size": 8192, "chain_length": 2},
    3: {"window_size": 16384, "chain_length": 4},
    4: {"window_size": 32768, "chain_length": 8},
    5: {"window_size": 32768, "chain_length": 16},
    6: {"window_size": 32768, "chain_length": 32},   # Default
    7: {"window_size": 32768, "chain_length": 64},
    8: {"window_size": 32768, "chain_length": 128},
    9: {"window_size": 32768, "chain_length": 256},  # Best
}


class HistoneCompressor:
    """
    Main compression engine using GPU acceleration.
    
    Like histones that package DNA efficiently, this compressor
    wraps your data in the most space-efficient way possible.
    
    Features:
    - Automatic GPU detection and fallback
    - Three compression modes inspired by chromatin states
    - Streaming support for large files
    - Progress tracking
    
    Attributes:
        level: Compression level (1-9)
        mode: Compression mode (euchromatin, nucleosome, heterochromatin)
        chunk_size: Size of data chunks in bytes
        window_size: LZ77 search window size
        use_gpu: Whether GPU acceleration is enabled
    """
    
    def __init__(
        self,
        level: Optional[int] = None,
        mode: Optional[str] = None,
        chunk_size: int = 65536,
        use_gpu: bool = True,
        progress: bool = False,
        device_id: int = 0
    ):
        """
        Initialize the compressor.
        
        Args:
            level: Compression level 1-9 (overrides mode if specified)
            mode: Compression mode ('euchromatin', 'nucleosome', 'heterochromatin')
            chunk_size: Size of data chunks (default: 64KB)
            use_gpu: Enable GPU acceleration (default: True)
            progress: Show progress output (default: False)
            device_id: CUDA device ID (default: 0)
        """
        # Determine level from mode or default
        if level is not None:
            if level < 1 or level > 9:
                raise ValueError("Compression level must be 1-9")
            self.level = level
            self.mode = get_compression_mode(level)
        elif mode is not None:
            mode = mode.lower()
            if mode not in MODE_PRESETS:
                raise ValueError(f"Invalid mode: {mode}. Use 'euchromatin', 'nucleosome', or 'heterochromatin'")
            self.mode = mode
            self.level = MODE_PRESETS[mode]["default_level"]
        else:
            # Default: Nucleosome mode, level 6
            self.level = 6
            self.mode = "nucleosome"
        
        self.chunk_size = chunk_size
        self.progress = progress
        self.device_id = device_id
        
        # Get level preset
        preset = LEVEL_PRESETS[self.level]
        self.window_size = preset["window_size"]
        self.chain_length = preset["chain_length"]
        
        # Check GPU availability
        self._gpu_available = False
        self._gpu_error = None
        
        if use_gpu and GPU_MODULES_AVAILABLE:
            available, error = check_gpu_available()
            self._gpu_available = available
            self._gpu_error = error
        elif use_gpu:
            self._gpu_error = "GPU modules not installed"
        
        self.use_gpu = use_gpu and self._gpu_available
        
        # Initialize components
        self._chunker = Chunker(chunk_size=chunk_size)
        self._encoder = TokenEncoder()
        
        if self.use_gpu:
            self._init_gpu()
        else:
            self._init_cpu()
    
    def _init_gpu(self):
        """Initialize GPU resources."""
        # Note: We no longer use GPUHashTable - the matcher does direct search
        self._matcher = GPUMatcher(window_size=self.window_size)
    
    def _init_cpu(self):
        """Initialize CPU fallback."""
        self._lz77 = LZ77Compressor(
            window_size=self.window_size,
            min_match=4,
            max_match=258
        )
    
    @property
    def gpu_available(self) -> bool:
        """Check if GPU is available."""
        return self._gpu_available
    
    @property
    def gpu_error(self) -> Optional[str]:
        """Get GPU error message if not available."""
        return self._gpu_error
    
    def compress_file(
        self,
        input_path: str,
        output_path: str,
        progress_callback: Optional[Callable[[int, int], None]] = None
    ) -> CompressionStats:
        """
        Compress a file to .hst format.
        
        Args:
            input_path: Path to input file
            output_path: Path to output .hst file
            progress_callback: Optional callback(bytes_processed, total_bytes)
        
        Returns:
            CompressionStats with compression information
        """
        start_time = time.time()
        
        # Get file size
        original_size = os.path.getsize(input_path)
        
        if original_size == 0:
            raise ValueError("Cannot compress empty file")
        
        # Mode emoji for progress display
        mode_emoji = {"euchromatin": "🟢", "nucleosome": "🟡", "heterochromatin": "🔴"}
        emoji = mode_emoji.get(self.mode, "🧬")
        
        # Open output file
        with open(output_path, "wb") as out_file:
            # Create format writer
            writer = FileFormat.create_writer(
                out_file,
                original_size=original_size,
                chunk_size=self.chunk_size,
                algorithm=Algorithm.LZ77_GPU if self.use_gpu else Algorithm.LZ77
            )
            
            # Process chunks
            bytes_processed = 0
            
            for chunk in self._chunker.chunk_file(input_path):
                # Compress chunk
                compressed = self._compress_chunk(chunk.data)
                
                # Write to output
                writer.write_block(compressed, len(chunk.data))
                
                bytes_processed += len(chunk.data)
                
                if progress_callback:
                    progress_callback(bytes_processed, original_size)
                
                if self.progress:
                    pct = (bytes_processed / original_size) * 100
                    print(f"\r{emoji} Compressing ({self.mode}): {pct:.1f}%", end="", flush=True)
            
            # Finalize
            writer.finalize()
            
            if self.progress:
                print()  # Newline after progress
        
        # Calculate stats
        elapsed = time.time() - start_time
        compressed_size = os.path.getsize(output_path)
        
        return CompressionStats(
            original_size=original_size,
            compressed_size=compressed_size,
            compression_ratio=original_size / compressed_size if compressed_size > 0 else 1.0,
            elapsed_time=elapsed,
            throughput=(original_size / 1024 / 1024) / elapsed if elapsed > 0 else 0,
            chunk_count=self._chunker.count_chunks(original_size),
            used_gpu=self.use_gpu,
            mode=self.mode
        )
    
    def compress_bytes(self, data: bytes) -> bytes:
        """
        Compress raw bytes.
        
        Args:
            data: Input bytes
        
        Returns:
            Compressed bytes (without file format header)
        """
        return self._compress_chunk(data)
    
    def _compress_chunk(self, data: bytes) -> bytes:
        """
        Compress a single chunk of data.
        
        Args:
            data: Chunk data
        
        Returns:
            Compressed bytes
        """
        if self.use_gpu:
            return self._compress_chunk_gpu(data)
        else:
            return self._compress_chunk_cpu(data)
    
    def _compress_chunk_gpu(self, data: bytes) -> bytes:
        """Compress using GPU."""
        with GPUMemoryManager(self.device_id) as mm:
            # Transfer data to GPU
            data_gpu = mm.to_gpu_bytes(data)
            
            # Find matches (no hash table needed - matcher does direct search)
            matches_gpu = self._matcher.find_matches(data_gpu)
            
            # Transfer matches back to CPU
            matches = mm.to_cpu(matches_gpu)
        
        # Encode on CPU
        return self._encoder.encode(data, matches)
    
    def _compress_chunk_cpu(self, data: bytes) -> bytes:
        """Compress using CPU."""
        # Find matches
        matches = self._lz77.find_matches(data)
        
        # Encode
        return self._encoder.encode(data, matches)
    
    def get_info(self) -> dict:
        """
        Get compressor configuration info.
        
        Returns:
            Dictionary with configuration details
        """
        info = {
            "mode": self.mode,
            "level": self.level,
            "chunk_size": self.chunk_size,
            "window_size": self.window_size,
            "chain_length": self.chain_length,
            "use_gpu": self.use_gpu,
            "gpu_available": self._gpu_available,
        }
        
        if self._gpu_error:
            info["gpu_error"] = self._gpu_error
        
        if self._gpu_available:
            from gpu.memory import get_gpu_info
            info["gpu_info"] = get_gpu_info()
        
        return info
