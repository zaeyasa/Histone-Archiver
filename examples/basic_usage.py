"""
Basic usage example for Histone Archiver.

🧬 Compression is in its genes!
"""

import os
import sys
import tempfile

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from core.compressor import HistoneCompressor
from core.decompressor import HistoneDecompressor


def main():
    """Demonstrate basic Histone usage with different chromatin modes."""
    
    print()
    print("🧬 Histone Archiver - Basic Usage Example")
    print("   Compression is in its genes!")
    print("=" * 50)
    
    # Create some test data (simulated genomic data for fun!)
    test_data = b"ATCGATCGATCGATCG" * 500 + b"GCTAGCTAGCTAGCTA" * 500
    test_data += b"This is a test of GPU-accelerated compression! " * 100
    
    # Create temporary directory
    with tempfile.TemporaryDirectory() as tmpdir:
        input_file = os.path.join(tmpdir, "genome_sample.txt")
        
        # Write test data
        with open(input_file, "wb") as f:
            f.write(test_data)
        
        print(f"\n📝 Original file size: {len(test_data):,} bytes")
        
        # Test each compression mode
        modes = ["euchromatin", "nucleosome", "heterochromatin"]
        mode_emojis = {"euchromatin": "🟢", "nucleosome": "🟡", "heterochromatin": "🔴"}
        
        for mode in modes:
            emoji = mode_emojis[mode]
            compressed_file = os.path.join(tmpdir, f"output_{mode}.hst")
            restored_file = os.path.join(tmpdir, f"restored_{mode}.txt")
            
            print(f"\n{emoji} Testing {mode.upper()} mode...")
            print("-" * 40)
            
            # Create compressor with specific mode
            compressor = HistoneCompressor(
                mode=mode,
                use_gpu=True,
                progress=True
            )
            
            # Show configuration
            info = compressor.get_info()
            print(f"   Level: {info['level']}")
            print(f"   GPU: {'Enabled' if info['use_gpu'] else 'Disabled (CPU fallback)'}")
            
            # Compress
            print("\n   Compressing...")
            stats = compressor.compress_file(input_file, compressed_file)
            
            print(f"\n   ✅ Compression complete!")
            print(f"      Ratio:      {stats.compression_ratio:.2f}x")
            print(f"      Time:       {stats.elapsed_time:.3f}s")
            print(f"      Throughput: {stats.throughput:.2f} MB/s")
            
            # Decompress
            print("\n   Decompressing...")
            decompressor = HistoneDecompressor(progress=True)
            stats = decompressor.decompress_file(compressed_file, restored_file)
            
            # Verify
            with open(restored_file, "rb") as f:
                restored_data = f.read()
            
            if restored_data == test_data:
                print("\n   ✅ Verification passed!")
            else:
                print("\n   ❌ Verification failed!")
                return 1
    
    print("\n" + "=" * 50)
    print("🧬 All modes tested successfully!")
    print("   Compression is in its genes!")
    print()
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
