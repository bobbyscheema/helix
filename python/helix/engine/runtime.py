"""Device policy and observability, independent of model and request scheduling."""
import os
import platform
import resource
import torch


def resolve_device(device):
    if str(device) == 'auto':
        device = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    result = torch.device(device)
    if result.type not in ('cpu', 'mps', 'cuda'):
        raise ValueError('supported execution devices are cpu, mps, cuda and auto')
    if result.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but no CUDA device is available')
    if result.type == 'mps':
        if not torch.backends.mps.is_available():
            raise RuntimeError('MPS requested but Apple Metal acceleration is unavailable; select cpu')
        if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') == '1':
            raise RuntimeError('unset PYTORCH_ENABLE_MPS_FALLBACK to prevent hidden CPU operator fallback, or select cpu')
    return result


def synchronize(device):
    device = torch.device(device)
    if device.type == 'mps':
        torch.mps.synchronize()
    elif device.type == 'cuda':
        torch.cuda.synchronize(device)


def memory_snapshot(device):
    device = torch.device(device)
    # ru_maxrss is a process high-water mark, not current memory usage.
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result = {'process_peak_rss_bytes': int(rss if platform.system() == 'Darwin' else rss * 1024)}
    if device.type == 'mps':
        result.update(device_allocated_bytes=torch.mps.current_allocated_memory(),
                      device_driver_bytes=torch.mps.driver_allocated_memory(),
                      device_recommended_max_bytes=torch.mps.recommended_max_memory())
    elif device.type == 'cuda':
        result.update(device_allocated_bytes=torch.cuda.memory_allocated(device),
                      device_reserved_bytes=torch.cuda.memory_reserved(device),
                      device_peak_allocated_bytes=torch.cuda.max_memory_allocated(device))
    return result
