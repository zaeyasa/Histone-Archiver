"""
GPU Memory Management for FireCompress

Handles GPU memory allocation, data transfer, and cleanup.
Optimizes transfers using pinned memory for faster CPU-GPU copies.
"""

from typing import Optional, Tuple
import numpy as np

# Try to import GPU libraries
_GPU_AVAILABLE = False
_GPU_ERROR = None

try:
    import cupy as cp
    from numba import cuda
    _GPU_AVAILABLE = True
except ImportError as e:
    _GPU_ERROR = str(e)
    cp = None
    cuda = None


def check_gpu_available() -> Tuple[bool, Optional[str]]:
    """
    Check if GPU acceleration is available.
    
    Returns:
        Tuple of (is_available, error_message)
        If available, error_message is None.
    """
    if not _GPU_AVAILABLE:
        return False, f"GPU libraries not installed: {_GPU_ERROR}"
    
    try:
        # Try to get device count
        device_count = cp.cuda.runtime.getDeviceCount()
        if device_count == 0:
            return False, "No CUDA devices found"
        
        # Try to allocate a small amount of memory
        test = cp.zeros(1, dtype=cp.float32)
        del test
        
        return True, None
    except Exception as e:
        return False, f"GPU initialization failed: {e}"


def get_gpu_info() -> dict:
    """
    Get information about available GPU(s).
    
    Returns:
        Dictionary with GPU information
    """
    if not _GPU_AVAILABLE:
        return {"available": False, "error": _GPU_ERROR}
    
    try:
        device = cp.cuda.Device()
        props = cp.cuda.runtime.getDeviceProperties(device.id)
        
        return {
            "available": True,
            "device_id": device.id,
            "name": props["name"].decode("utf-8") if isinstance(props["name"], bytes) else props["name"],
            "compute_capability": f"{props['major']}.{props['minor']}",
            "total_memory": props["totalGlobalMem"],
            "total_memory_gb": props["totalGlobalMem"] / (1024**3),
            "multiprocessors": props["multiProcessorCount"],
        }
    except Exception as e:
        return {"available": False, "error": str(e)}


class GPUMemoryManager:
    """
    Manages GPU memory allocation and data transfers.
    
    Features:
    - Pinned memory allocation for faster transfers
    - Memory pooling to reduce allocation overhead
    - Automatic cleanup on context exit
    
    Usage:
        with GPUMemoryManager() as mm:
            gpu_data = mm.to_gpu(cpu_data)
            # ... GPU operations ...
            result = mm.to_cpu(gpu_result)
    """
    
    def __init__(self, device_id: int = 0):
        """
        Initialize GPU memory manager.
        
        Args:
            device_id: CUDA device ID to use
        """
        if not _GPU_AVAILABLE:
            raise RuntimeError(f"GPU not available: {_GPU_ERROR}")
        
        self.device_id = device_id
        self._device = cp.cuda.Device(device_id)
        self._allocations = []
        self._pinned_allocations = []
    
    def __enter__(self):
        """Enter context manager."""
        self._device.use()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Exit context manager and cleanup."""
        self.cleanup()
        return False
    
    def to_gpu(self, data: np.ndarray, async_transfer: bool = False) -> "cp.ndarray":
        """
        Transfer numpy array to GPU.
        
        Args:
            data: NumPy array to transfer
            async_transfer: If True, use async copy (requires pinned memory)
        
        Returns:
            CuPy array on GPU
        """
        self._device.use()
        
        if async_transfer:
            # Use pinned memory for async transfer
            pinned = cuda.pinned_array(data.shape, dtype=data.dtype)
            pinned[:] = data
            self._pinned_allocations.append(pinned)
            gpu_array = cp.asarray(pinned)
        else:
            gpu_array = cp.asarray(data)
        
        self._allocations.append(gpu_array)
        return gpu_array
    
    def to_gpu_bytes(self, data: bytes) -> "cp.ndarray":
        """
        Transfer bytes to GPU as uint8 array.
        
        Args:
            data: Bytes to transfer
        
        Returns:
            CuPy uint8 array on GPU
        """
        np_data = np.frombuffer(data, dtype=np.uint8)
        return self.to_gpu(np_data)
    
    def to_cpu(self, gpu_data: "cp.ndarray") -> np.ndarray:
        """
        Transfer GPU array back to CPU.
        
        Args:
            gpu_data: CuPy array to transfer
        
        Returns:
            NumPy array on CPU
        """
        return cp.asnumpy(gpu_data)
    
    def allocate(self, shape, dtype=np.float32) -> "cp.ndarray":
        """
        Allocate GPU memory.
        
        Args:
            shape: Array shape
            dtype: Data type
        
        Returns:
            Allocated CuPy array (uninitialized)
        """
        self._device.use()
        gpu_array = cp.empty(shape, dtype=dtype)
        self._allocations.append(gpu_array)
        return gpu_array
    
    def zeros(self, shape, dtype=np.float32) -> "cp.ndarray":
        """
        Allocate zeroed GPU memory.
        
        Args:
            shape: Array shape
            dtype: Data type
        
        Returns:
            Zero-initialized CuPy array
        """
        self._device.use()
        gpu_array = cp.zeros(shape, dtype=dtype)
        self._allocations.append(gpu_array)
        return gpu_array
    
    def full(self, shape, fill_value, dtype=np.float32) -> "cp.ndarray":
        """
        Allocate GPU memory filled with a value.
        
        Args:
            shape: Array shape
            fill_value: Value to fill with
            dtype: Data type
        
        Returns:
            Filled CuPy array
        """
        self._device.use()
        gpu_array = cp.full(shape, fill_value, dtype=dtype)
        self._allocations.append(gpu_array)
        return gpu_array
    
    def synchronize(self):
        """Synchronize GPU operations."""
        cp.cuda.Stream.null.synchronize()
    
    def cleanup(self):
        """Free all allocated GPU memory."""
        for arr in self._allocations:
            try:
                del arr
            except Exception:
                pass
        self._allocations.clear()
        self._pinned_allocations.clear()
        
        # Force garbage collection
        cp.get_default_memory_pool().free_all_blocks()
    
    def get_memory_info(self) -> dict:
        """
        Get current GPU memory usage.
        
        Returns:
            Dictionary with memory info
        """
        self._device.use()
        free, total = cp.cuda.runtime.memGetInfo()
        used = total - free
        
        return {
            "total": total,
            "free": free,
            "used": used,
            "total_gb": total / (1024**3),
            "free_gb": free / (1024**3),
            "used_gb": used / (1024**3),
            "utilization": used / total,
        }
