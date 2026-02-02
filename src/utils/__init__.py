"""
Utility modules for FireCompress.
"""

from .logger import setup_logger, get_logger
from .benchmark import Benchmark, run_benchmark

__all__ = [
    "setup_logger",
    "get_logger",
    "Benchmark",
    "run_benchmark",
]
