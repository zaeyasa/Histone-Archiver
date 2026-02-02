"""
Histone CLI - Command Line Interface

🧬 Compression is in its genes!

Usage:
    histone compress input.txt -o output.hst
    histone decompress output.hst -o restored.txt
    histone info output.hst
    histone benchmark input.txt
"""

import os
import sys
import click
from typing import Optional

# Add src to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.compressor import HistoneCompressor
from core.decompressor import HistoneDecompressor


def format_size(size: int) -> str:
    """Format size in human-readable format."""
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if size < 1024:
            return f"{size:.2f} {unit}"
        size /= 1024
    return f"{size:.2f} PB"


def format_speed(speed: float) -> str:
    """Format speed in MB/s."""
    return f"{speed:.2f} MB/s"


def get_mode_emoji(mode: str) -> str:
    """Get emoji for compression mode."""
    return {"euchromatin": "🟢", "nucleosome": "🟡", "heterochromatin": "🔴"}.get(mode, "🧬")


@click.group()
@click.version_option(version="0.1.0", prog_name="Histone")
def cli():
    """
    🧬 Histone - GPU-Accelerated Compression Engine
    
    Compression is in its genes!
    
    Compression Modes:
    
    \b
    🟢 Euchromatin (--mode euchromatin, -l 1-3)
       Fast compression, loosely packed like active DNA
    
    \b
    🟡 Nucleosome (--mode nucleosome, -l 4-6) [DEFAULT]
       Balanced compression, like DNA wrapped around histones
    
    \b
    🔴 Heterochromatin (--mode heterochromatin, -l 7-9)
       Maximum compression, tightly packed like inactive DNA
    """
    pass


@cli.command()
@click.argument('input_file', type=click.Path(exists=True))
@click.option('-o', '--output', type=click.Path(), help='Output file path')
@click.option('-l', '--level', type=click.IntRange(1, 9), default=None, 
              help='Compression level (1=fastest, 9=best)')
@click.option('-m', '--mode', type=click.Choice(['euchromatin', 'nucleosome', 'heterochromatin']),
              default=None, help='Compression mode')
@click.option('--no-gpu', is_flag=True, help='Disable GPU acceleration')
@click.option('-q', '--quiet', is_flag=True, help='Suppress output')
@click.option('--chunk-size', type=int, default=65536, 
              help='Chunk size in bytes (default: 65536)')
def compress(
    input_file: str,
    output: Optional[str],
    level: Optional[int],
    mode: Optional[str],
    no_gpu: bool,
    quiet: bool,
    chunk_size: int
):
    """
    Compress a file.
    
    \b
    Examples:
        histone compress myfile.txt -o myfile.hst
        histone compress myfile.txt --mode heterochromatin
        histone compress myfile.txt -l 9
    """
    # Default output path
    if output is None:
        output = input_file + ".hst"
    
    if not quiet:
        click.echo()
        click.echo("🧬 Histone Archiver v0.1.0")
        click.echo("   Compression is in its genes!")
        click.echo()
        click.echo(f"   Input:  {input_file}")
        click.echo(f"   Output: {output}")
    
    try:
        # Create compressor
        compressor = HistoneCompressor(
            level=level,
            mode=mode,
            chunk_size=chunk_size,
            use_gpu=not no_gpu,
            progress=not quiet
        )
        
        emoji = get_mode_emoji(compressor.mode)
        
        if not quiet:
            click.echo(f"   Mode:   {emoji} {compressor.mode.title()} (Level {compressor.level})")
            if compressor.use_gpu:
                click.echo(f"   GPU:    ✓ Enabled")
            else:
                reason = compressor.gpu_error or "Disabled by user"
                click.echo(f"   GPU:    ✗ {reason}")
            click.echo()
        
        # Compress
        stats = compressor.compress_file(input_file, output)
        
        if not quiet:
            click.echo()
            click.echo(f"✅ Compression complete!")
            click.echo(f"   Original:   {format_size(stats.original_size)}")
            click.echo(f"   Compressed: {format_size(stats.compressed_size)}")
            click.echo(f"   Ratio:      {stats.compression_ratio:.2f}x")
            click.echo(f"   Time:       {stats.elapsed_time:.3f}s")
            click.echo(f"   Speed:      {format_speed(stats.throughput)}")
    
    except Exception as e:
        click.echo(f"❌ Error: {e}", err=True)
        sys.exit(1)


@cli.command()
@click.argument('input_file', type=click.Path(exists=True))
@click.option('-o', '--output', type=click.Path(), help='Output file path')
@click.option('-q', '--quiet', is_flag=True, help='Suppress output')
@click.option('--no-verify', is_flag=True, help='Skip CRC verification')
def decompress(
    input_file: str,
    output: Optional[str],
    quiet: bool,
    no_verify: bool
):
    """
    Decompress a .hst file.
    
    \b
    Examples:
        histone decompress myfile.hst -o myfile.txt
        histone decompress myfile.hst
    """
    # Default output path (remove .hst extension)
    if output is None:
        if input_file.endswith('.hst'):
            output = input_file[:-4]
        else:
            output = input_file + ".out"
    
    if not quiet:
        click.echo()
        click.echo("🧬 Histone Archiver v0.1.0")
        click.echo()
        click.echo(f"   Input:  {input_file}")
        click.echo(f"   Output: {output}")
        click.echo()
    
    try:
        # Create decompressor
        decompressor = HistoneDecompressor(progress=not quiet)
        
        # Decompress
        stats = decompressor.decompress_file(
            input_file, 
            output,
            verify=not no_verify
        )
        
        if not quiet:
            click.echo()
            click.echo(f"✅ Decompression complete!")
            click.echo(f"   Original:   {format_size(stats.original_size)}")
            click.echo(f"   Compressed: {format_size(stats.compressed_size)}")
            click.echo(f"   Time:       {stats.elapsed_time:.3f}s")
            click.echo(f"   Speed:      {format_speed(stats.throughput)}")
    
    except Exception as e:
        click.echo(f"❌ Error: {e}", err=True)
        sys.exit(1)


@cli.command()
@click.argument('input_file', type=click.Path(exists=True))
def info(input_file: str):
    """
    Show information about a .hst file.
    
    \b
    Example:
        histone info myfile.hst
    """
    try:
        decompressor = HistoneDecompressor()
        file_info = decompressor.get_file_info(input_file)
        
        click.echo()
        click.echo(f"🧬 File Information: {input_file}")
        click.echo(f"   Version:          {file_info['version']}")
        click.echo(f"   Algorithm:        {file_info['algorithm']}")
        click.echo(f"   Chunk Size:       {format_size(file_info['chunk_size'])}")
        click.echo(f"   Original Size:    {format_size(file_info['original_size'])}")
        click.echo(f"   Compressed Size:  {format_size(file_info['compressed_size'])}")
        click.echo(f"   Compression Ratio: {file_info['compression_ratio']:.2f}x")
    
    except Exception as e:
        click.echo(f"❌ Error: {e}", err=True)
        sys.exit(1)


@cli.command()
@click.argument('input_file', type=click.Path(exists=True))
@click.option('--iterations', '-n', type=int, default=3, 
              help='Number of iterations')
def benchmark(input_file: str, iterations: int):
    """
    Benchmark compression performance across all modes.
    
    \b
    Example:
        histone benchmark testfile.bin
    """
    import tempfile
    import statistics
    
    click.echo()
    click.echo("🧬 Histone Benchmark")
    click.echo(f"   File: {input_file}")
    click.echo(f"   Size: {format_size(os.path.getsize(input_file))}")
    click.echo(f"   Iterations: {iterations}")
    click.echo()
    
    modes = ["euchromatin", "nucleosome", "heterochromatin"]
    results = {}
    
    for mode in modes:
        emoji = get_mode_emoji(mode)
        click.echo(f"{emoji} Testing {mode.title()} mode...")
        
        compressor = HistoneCompressor(mode=mode, use_gpu=True, progress=False)
        results[mode] = {"throughputs": [], "ratios": []}
        
        with tempfile.NamedTemporaryFile(suffix='.hst', delete=False) as tmp:
            tmp_path = tmp.name
        
        try:
            for i in range(iterations):
                stats = compressor.compress_file(input_file, tmp_path)
                results[mode]["throughputs"].append(stats.throughput)
                results[mode]["ratios"].append(stats.compression_ratio)
                click.echo(f"   Run {i+1}: {stats.throughput:.2f} MB/s, {stats.compression_ratio:.2f}x")
        finally:
            os.unlink(tmp_path)
        
        click.echo()
    
    # Summary
    click.echo("📊 Summary:")
    click.echo()
    click.echo("   Mode              Avg Speed    Avg Ratio")
    click.echo("   " + "-" * 42)
    
    for mode in modes:
        emoji = get_mode_emoji(mode)
        avg_speed = statistics.mean(results[mode]["throughputs"])
        avg_ratio = statistics.mean(results[mode]["ratios"])
        click.echo(f"   {emoji} {mode.title():15} {avg_speed:8.2f} MB/s    {avg_ratio:.2f}x")


@cli.command()
def status():
    """
    Show system status and GPU information.
    """
    click.echo()
    click.echo("🧬 Histone System Status")
    click.echo()
    
    # Check GPU
    try:
        from gpu.memory import check_gpu_available, get_gpu_info
        
        available, error = check_gpu_available()
        
        if available:
            info = get_gpu_info()
            click.echo(f"✓ GPU Available")
            click.echo(f"   Name: {info.get('name', 'Unknown')}")
            click.echo(f"   Memory: {info.get('total_memory_gb', 0):.1f} GB")
            click.echo(f"   Compute: {info.get('compute_capability', 'Unknown')}")
            click.echo(f"   SMs: {info.get('multiprocessors', 'Unknown')}")
        else:
            click.echo(f"✗ GPU Not Available: {error}")
    
    except ImportError as e:
        click.echo(f"✗ GPU modules not installed: {e}")
    
    click.echo()
    click.echo("Compression Modes:")
    click.echo("   🟢 Euchromatin    - Fast, loose compression (levels 1-3)")
    click.echo("   🟡 Nucleosome     - Balanced compression (levels 4-6)")
    click.echo("   🔴 Heterochromatin - Maximum compression (levels 7-9)")
    
    click.echo()
    click.echo("Dependencies:")
    
    # Check dependencies
    deps = {
        "numpy": "numpy",
        "click": "click",
        "cupy": "cupy",
        "numba": "numba",
    }
    
    for name, module in deps.items():
        try:
            __import__(module)
            click.echo(f"   ✓ {name}")
        except ImportError:
            click.echo(f"   ✗ {name} (not installed)")


def main():
    """Entry point for CLI."""
    cli()


if __name__ == "__main__":
    main()
