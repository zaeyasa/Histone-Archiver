"""Quick demo of Histone compression (CPU mode)."""
import sys, os, tempfile
sys.path.insert(0, 'src')
from core.compressor import HistoneCompressor
from core.decompressor import HistoneDecompressor

print()
print('Histone Archiver - Quick Demo')
print('Compression is in its genes!')
print('=' * 50)

# Create test data (DNA-like pattern)
data = b'ATCGATCGATCG' * 1000 + b'GCTAGCTAGCTA' * 1000

with tempfile.TemporaryDirectory() as tmpdir:
    input_file = os.path.join(tmpdir, 'genome.txt')
    output_file = os.path.join(tmpdir, 'genome.hst')
    restored_file = os.path.join(tmpdir, 'restored.txt')
    
    with open(input_file, 'wb') as f:
        f.write(data)
    
    print(f'\nOriginal size: {len(data):,} bytes')
    
    # Compress with CPU (GPU disabled for demo)
    print('\nCompressing with Nucleosome mode (CPU)...')
    compressor = HistoneCompressor(mode='nucleosome', use_gpu=False)
    stats = compressor.compress_file(input_file, output_file)
    
    print(f'  Compressed to: {stats.compressed_size:,} bytes')
    print(f'  Ratio: {stats.compression_ratio:.2f}x')
    print(f'  Speed: {stats.throughput:.2f} MB/s')
    
    # Decompress
    print('\nDecompressing...')
    decompressor = HistoneDecompressor()
    decompressor.decompress_file(output_file, restored_file)
    
    # Verify
    with open(restored_file, 'rb') as f:
        restored = f.read()
    
    if restored == data:
        print('  Verification PASSED!')
    else:
        print('  Verification FAILED!')

print()
print('Compression is in its genes!')
