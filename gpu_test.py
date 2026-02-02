"""GPU Compression Test - Histone Archiver (with full CUDA DLL fix)"""
import os
import sys

# Add ALL CUDA DLLs to search path BEFORE importing anything CUDA-related
cuda_paths = [
    r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin",
    r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\nvvm\bin",
    r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\lib\x64",
]

for cuda_path in cuda_paths:
    if os.path.exists(cuda_path):
        os.add_dll_directory(cuda_path)
        print(f"Added: {cuda_path}")

import tempfile
import time

sys.path.insert(0, 'src')
from core.compressor import HistoneCompressor
from core.decompressor import HistoneDecompressor

print()
print('=' * 60)
print('HISTONE ARCHIVER - GPU COMPRESSION TEST')
print('Compression is in its genes!')
print('=' * 60)

# Create test data (DNA-like pattern)
data = b'ATCGATCGATCG' * 5000 + b'GCTAGCTAGCTA' * 5000

with tempfile.TemporaryDirectory() as tmpdir:
    input_file = os.path.join(tmpdir, 'genome.txt')
    output_file = os.path.join(tmpdir, 'genome.hst')
    restored_file = os.path.join(tmpdir, 'restored.txt')
    
    with open(input_file, 'wb') as f:
        f.write(data)
    
    print(f'\nOriginal size: {len(data):,} bytes')
    
    # Test GPU mode
    print('\n[GPU MODE] Compressing with Nucleosome mode...')
    print('(First run compiles CUDA kernels - may take 1-2 minutes)')
    start = time.time()
    compressor = HistoneCompressor(mode='nucleosome', use_gpu=True, progress=False)
    stats = compressor.compress_file(input_file, output_file)
    gpu_time = time.time() - start
    
    print(f'  Compressed to: {stats.compressed_size:,} bytes')
    print(f'  Ratio: {stats.compression_ratio:.2f}x')
    print(f'  Time: {gpu_time:.2f}s')
    print(f'  Speed: {stats.throughput:.2f} MB/s')
    print(f'  GPU Used: {stats.used_gpu}')
    
    # Decompress
    print('\nDecompressing...')
    decompressor = HistoneDecompressor()
    decompressor.decompress_file(output_file, restored_file)
    
    # Verify
    with open(restored_file, 'rb') as f:
        restored = f.read()
    
    if restored == data:
        print('  Verification: PASSED!')
    else:
        print('  Verification: FAILED!')

print()
print('=' * 60)
print('GPU TEST COMPLETE!')
print('=' * 60)
