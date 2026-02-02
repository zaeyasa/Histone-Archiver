"""
Benchmarking utilities for FireCompress.
"""

import time
import statistics
from typing import List, Optional, Callable, Any
from dataclasses import dataclass, field


@dataclass
class BenchmarkResult:
    """Result of a benchmark run."""
    name: str
    iterations: int
    times: List[float] = field(default_factory=list)
    throughputs: List[float] = field(default_factory=list)
    
    @property
    def mean_time(self) -> float:
        return statistics.mean(self.times) if self.times else 0
    
    @property
    def std_time(self) -> float:
        return statistics.stdev(self.times) if len(self.times) > 1 else 0
    
    @property
    def mean_throughput(self) -> float:
        return statistics.mean(self.throughputs) if self.throughputs else 0
    
    def __str__(self) -> str:
        return (
            f"{self.name}:\n"
            f"  Time: {self.mean_time*1000:.2f}ms ± {self.std_time*1000:.2f}ms\n"
            f"  Throughput: {self.mean_throughput:.2f} MB/s"
        )


class Benchmark:
    """
    Benchmarking utility for measuring compression performance.
    
    Usage:
        bench = Benchmark()
        
        @bench.measure("compress")
        def compress_data():
            compressor.compress_bytes(data)
        
        results = bench.run(iterations=10)
    """
    
    def __init__(self):
        self._functions: dict = {}
        self._data_sizes: dict = {}
    
    def measure(
        self, 
        name: str, 
        data_size: Optional[int] = None
    ) -> Callable:
        """
        Decorator to mark a function for benchmarking.
        
        Args:
            name: Benchmark name
            data_size: Size of data processed (for throughput calculation)
        """
        def decorator(func: Callable) -> Callable:
            self._functions[name] = func
            if data_size:
                self._data_sizes[name] = data_size
            return func
        return decorator
    
    def add(
        self,
        name: str,
        func: Callable,
        data_size: Optional[int] = None
    ):
        """
        Add a function to benchmark.
        
        Args:
            name: Benchmark name
            func: Function to benchmark
            data_size: Size of data for throughput calculation
        """
        self._functions[name] = func
        if data_size:
            self._data_sizes[name] = data_size
    
    def run(
        self,
        iterations: int = 10,
        warmup: int = 1
    ) -> List[BenchmarkResult]:
        """
        Run all benchmarks.
        
        Args:
            iterations: Number of iterations per benchmark
            warmup: Number of warmup iterations (not counted)
        
        Returns:
            List of BenchmarkResult objects
        """
        results = []
        
        for name, func in self._functions.items():
            result = BenchmarkResult(name=name, iterations=iterations)
            
            # Warmup
            for _ in range(warmup):
                func()
            
            # Timed runs
            for _ in range(iterations):
                start = time.perf_counter()
                func()
                elapsed = time.perf_counter() - start
                
                result.times.append(elapsed)
                
                # Calculate throughput if we have data size
                if name in self._data_sizes:
                    data_size_mb = self._data_sizes[name] / (1024 * 1024)
                    throughput = data_size_mb / elapsed
                    result.throughputs.append(throughput)
            
            results.append(result)
        
        return results
    
    def clear(self):
        """Clear all registered benchmarks."""
        self._functions.clear()
        self._data_sizes.clear()


def run_benchmark(
    func: Callable,
    iterations: int = 10,
    warmup: int = 1,
    data_size: Optional[int] = None
) -> BenchmarkResult:
    """
    Quick benchmark a single function.
    
    Args:
        func: Function to benchmark
        iterations: Number of iterations
        warmup: Warmup iterations
        data_size: Data size for throughput calculation
    
    Returns:
        BenchmarkResult
    """
    bench = Benchmark()
    bench.add("benchmark", func, data_size)
    results = bench.run(iterations, warmup)
    return results[0]
