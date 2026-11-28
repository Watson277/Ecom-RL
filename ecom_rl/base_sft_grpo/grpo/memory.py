"""Bound temporary CPU copies without changing parameter fingerprint bytes."""
import ctypes
import gc
import hashlib
import torch

HASH_CHUNK_BYTES = 16 * 1024 * 1024


def tensor_chunks(tensor, max_bytes=HASH_CHUNK_BYTES):
    """Yield bounded C-order chunks, including non-contiguous parameter views."""
    if max_bytes < tensor.element_size():
        raise ValueError('Hash chunk must fit at least one tensor element')
    limit = max_bytes // tensor.element_size()
    if tensor.numel() == 0:
        return
    if tensor.is_contiguous():
        flat = tensor.reshape(-1)
        for start in range(0, flat.numel(), limit):
            yield flat[start:start + limit]
    elif tensor.numel() <= limit:
        yield tensor.reshape(-1)
    elif tensor.ndim == 1:
        for start in range(0, tensor.numel(), limit):
            yield tensor[start:start + limit].contiguous()
    else:
        # Never materialize an entire large transposed tensor to flatten it.
        for row in tensor:
            yield from tensor_chunks(row, max_bytes)


def signature(module, chunk_bytes=HASH_CHUNK_BYTES, *, frozen_only=False):
    digest = hashlib.sha256()
    largest = 0
    with torch.no_grad():
        for name, parameter in module.named_parameters():
            if frozen_only and parameter.requires_grad:
                continue
            value = parameter.detach()
            digest.update(name.encode())
            digest.update(str((tuple(value.shape), str(value.dtype))).encode())
            for chunk in tensor_chunks(value, chunk_bytes):
                # Chunk before transfer; numpy exposes CPU storage via the buffer
                # protocol. No full-parameter .cpu() or bytes allocation.
                cpu = chunk.contiguous().to(device='cpu')
                octets = cpu.reshape(-1).view(torch.uint8).numpy()
                digest.update(memoryview(octets))
                largest = max(largest, octets.nbytes)
                del octets, cpu, chunk
    return dict(sha256=digest.hexdigest(),
                peak_allocated=torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0,
                peak_reserved=torch.cuda.max_memory_reserved() if torch.cuda.is_available() else 0,
                hash_chunk_bytes=chunk_bytes, largest_hash_chunk_bytes=largest)


def release_cpu_memory():
    """Collect dead temporaries and return free glibc arenas, preserving live state."""
    gc.collect()
    try:
        trim = ctypes.CDLL(None).malloc_trim
        trim.argtypes = [ctypes.c_size_t]
        trim.restype = ctypes.c_int
        return bool(trim(0))
    except (AttributeError, OSError):
        return False
