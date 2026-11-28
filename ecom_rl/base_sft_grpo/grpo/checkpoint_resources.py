"""Cooperative checkpoint admission and durable, serialized local writes.

These checks coordinate this project only. They neither reserve host memory nor
change global VM knobs or the priorities of other processes.
"""
from contextlib import contextmanager
import ctypes
import fcntl
import json
import os
from pathlib import Path
import shutil
import time


ROOT = Path(__file__).resolve().parents[1]
POLICY_FILE = ROOT / 'configs/ppo_checkpoint_resources_v1.json'


def policy():
    value = json.loads(POLICY_FILE.read_text())
    value['lock_path'] = str(ROOT / value['lock_path'])
    for key in ('poll_seconds', 'stable_samples', 'wait_timeout_seconds',
                'min_available_gib', 'max_gpu_storage_gib'):
        if value[key] <= 0:
            raise ValueError('Invalid checkpoint resource policy: ' + key)
    return value


def pressure(name):
    result = {}
    try:
        for line in (Path('/proc/pressure') / name).read_text().splitlines():
            fields = line.split()
            result[fields[0]] = {k: float(v) for k, v in
                                 (field.split('=') for field in fields[1:])}
    except (OSError, ValueError):
        return None
    return result


def host_sample():
    memory = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        key, value = line.split(':', 1)
        if key in ('MemAvailable', 'MemFree', 'SwapFree', 'Dirty', 'Writeback'):
            memory[key + '_kib'] = int(value.split()[0])
    vm = {}
    for line in Path('/proc/vmstat').read_text().splitlines():
        key, value = line.split()
        if key in ('pgmajfault', 'pswpin', 'pswpout', 'pgscan_direct',
                   'pgscan_kswapd', 'pgsteal_direct', 'pgsteal_kswapd'):
            vm[key] = int(value)
    return {'timestamp_unix': time.time(), 'memory': memory, 'vmstat': vm,
            'pressure': {name: pressure(name) for name in ('memory', 'io', 'cpu')}}


def admission(sample, settings, directory):
    reasons = []
    mem = sample['memory']
    if mem.get('MemAvailable_kib', 0) < settings['min_available_gib'] * 1024**2:
        reasons.append('HOST_MEMORY')
    if (mem.get('Dirty_kib', 0) + mem.get('Writeback_kib', 0)) > settings['max_dirty_gib'] * 1024**2:
        reasons.append('DIRTY_WRITEBACK')
    for device, scope, maximum in [('memory', 'some', 'max_memory_some_avg10'),
                                   ('memory', 'full', 'max_memory_full_avg10'),
                                   ('io', 'full', 'max_io_full_avg10')]:
        observed = (sample['pressure'].get(device) or {}).get(scope, {}).get('avg10')
        if observed is None:
            reasons.append('PSI_UNAVAILABLE_' + device + '_' + scope)
        elif observed > settings[maximum]:
            reasons.append('PSI_' + device + '_' + scope)
    if shutil.disk_usage(directory).free < settings['min_disk_free_gib'] * 1024**3:
        reasons.append('DISK_FREE')
    return reasons


def event(journal, kind, **fields):
    record = {'event': kind, 'pid': os.getpid(), 'timestamp_unix': time.time(), **fields}
    path = Path(journal)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + '\n')
        stream.flush()


def wait_for_resources(settings, directory, journal, *, sampler=host_sample,
                       clock=time.monotonic, sleep=time.sleep):
    start = clock()
    stable = 0
    while True:
        sample = sampler()
        reasons = admission(sample, settings, directory)
        stable = stable + 1 if not reasons else 0
        event(journal, 'RESOURCE_CHECK', sample=sample, reasons=reasons,
              stable_samples=stable)
        if stable >= settings['stable_samples']:
            return sample
        if clock() - start >= settings['wait_timeout_seconds']:
            raise TimeoutError('Checkpoint resource wait exhausted: ' + ','.join(reasons or ['NOT_STABLE']))
        sleep(settings['poll_seconds'])


@contextmanager
def checkpoint_slot(settings, directory, journal):
    """One cooperative writer group at a time; lock acquisition is bounded."""
    lock = Path(settings['lock_path'])
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open('a+') as stream:
        started = time.monotonic()
        while True:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() - started >= settings['wait_timeout_seconds']:
                    raise TimeoutError('Another project checkpoint holds the I/O lock')
                time.sleep(settings['poll_seconds'])
        try:
            event(journal, 'LOCK_ACQUIRED', lock=str(lock))
            wait_for_resources(settings, directory, journal)
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)
            event(journal, 'LOCK_RELEASED', lock=str(lock))


@contextmanager
def writer_priority(level=7):
    """Temporarily lower only this Linux task's best-effort I/O priority."""
    numbers = {'x86_64': (251, 252), 'aarch64': (30, 31)}.get(os.uname().machine)
    if numbers is None:
        raise RuntimeError('Unsupported architecture for checkpoint I/O priority')
    libc = ctypes.CDLL(None, use_errno=True)
    old = libc.syscall(numbers[1], 1, 0)
    if old < 0 or libc.syscall(numbers[0], 1, 0, (2 << 13) | level) < 0:
        raise OSError(ctypes.get_errno(), 'Cannot set checkpoint writer I/O priority')
    try:
        yield
    finally:
        if libc.syscall(numbers[0], 1, 0, old) < 0:
            raise OSError(ctypes.get_errno(), 'Cannot restore checkpoint writer I/O priority')


def durable_save(value, path, *, ioprio=7):
    """Standard torch ZIP; flush our file and advise dropping its clean cache."""
    import torch
    path = Path(path)
    temporary = path.with_name(path.name + '.incomplete')
    try:
        with writer_priority(ioprio):
            # A native path writer avoids a Python file object's extra bytes copy.
            torch.save(value, str(temporary))
            with temporary.open('rb') as stream:
                os.fsync(stream.fileno())
                os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            os.replace(temporary, path)
            descriptor = os.open(path.parent, os.O_DIRECTORY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def storage_inventory(value):
    """Account unique source storages; do not transfer or clone tensor data."""
    import torch
    from torch.distributed.tensor import DTensor
    seen = set()
    gpu_bytes = 0
    largest = 0
    def visit(item):
        nonlocal gpu_bytes, largest
        if isinstance(item, DTensor):
            visit(item.to_local())
        elif hasattr(item, 'local_shards'):
            for shard in item.local_shards():
                visit(shard.tensor)
        elif torch.is_tensor(item):
            storage = item.untyped_storage()
            key = (str(storage.device), storage._cdata)
            if key not in seen:
                seen.add(key)
                if storage.device.type != 'cpu':
                    gpu_bytes += storage.nbytes()
                    largest = max(largest, storage.nbytes())
        elif isinstance(item, dict):
            for child in item.values():
                visit(child)
        elif isinstance(item, (list, tuple)):
            for child in item:
                visit(child)
    visit(value)
    return {'gpu_storage_bytes': gpu_bytes, 'largest_gpu_storage_bytes': largest}


def compact_sharded_storage(value):
    """Copy oversized backing views in checkpoint shards, preserving metadata.

    DeviceMesh FSDP returns DTensor locals that can still back a full parameter.
    Standard torch.save serializes that entire storage. Compact only checkpoint
    local tensors; the live module, optimizer and ordinary tensor aliases remain
    unchanged. DTensor.from_local(run_check=False) performs no collectives.
    """
    import torch
    from torch.distributed.tensor import DTensor
    objects = {}
    views = {}
    stats = {'compacted_local_views': 0, 'logical_bytes_compacted': 0}

    def compact(tensor):
        logical = tensor.numel() * tensor.element_size()
        storage = tensor.untyped_storage()
        if storage.nbytes() <= logical:
            return tensor
        key = (str(tensor.device), storage._cdata, str(tensor.dtype),
               tensor.storage_offset(), tuple(tensor.shape), tuple(tensor.stride()))
        if key not in views:
            views[key] = tensor.detach().clone(memory_format=torch.contiguous_format)
            stats['compacted_local_views'] += 1
            stats['logical_bytes_compacted'] += logical
        return views[key]

    def visit(item):
        if id(item) in objects:
            return objects[id(item)]
        result = item
        if isinstance(item, DTensor):
            local = item.to_local()
            packed = compact(local)
            if packed is not local:
                result = DTensor.from_local(packed, device_mesh=item.device_mesh,
                    placements=item.placements, run_check=False,
                    shape=item.shape, stride=item.stride())
        elif hasattr(item, 'local_shards'):
            for shard in item.local_shards():
                shard.tensor = compact(shard.tensor)
        elif isinstance(item, dict):
            for key, child in item.items():
                item[key] = visit(child)
        elif isinstance(item, list):
            for i, child in enumerate(item):
                item[i] = visit(child)
        elif isinstance(item, tuple):
            result = tuple(visit(child) for child in item)
        objects[id(item)] = result
        return result

    return visit(value), stats
