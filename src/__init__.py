"""
Histone Archiver - GPU-Accelerated Compression Engine

🧬 Compression is in its genes!

A high-performance data compression tool leveraging GPU parallelism
for blazing-fast file compression, inspired by how DNA wraps around
histone proteins for efficient biological packaging.

Usage:
    from histone import HistoneCompressor
    
    hc = HistoneCompressor()
    hc.compress_file("input.txt", "output.hst")
    hc.decompress_file("output.hst", "restored.txt")
"""

__version__ = "0.1.0"
__author__ = "Histone Contributors"

from core.compressor import HistoneCompressor
from core.decompressor import HistoneDecompressor

# Compression mode constants
EUCHROMATIN = "euchromatin"      # Levels 1-3: Fast, loose compression
NUCLEOSOME = "nucleosome"        # Levels 4-6: Balanced (default)
HETEROCHROMATIN = "heterochromatin"  # Levels 7-9: Maximum compression

__all__ = [
    "HistoneCompressor",
    "HistoneDecompressor",
    "EUCHROMATIN",
    "NUCLEOSOME", 
    "HETEROCHROMATIN",
    "__version__",
]
