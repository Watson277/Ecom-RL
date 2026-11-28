"""Wait on the driver before checkpoint RPCs without discarding live training state."""
import json
import time
from pathlib import Path

from ecom_rl.common.io import atomic_json
from ecom_rl.base_sft_grpo.grpo.checkpoint_resources import host_sample, policy, wait_for_resources


def state_prepared(folder):
    # Once serialization has begun, a failure must remain fatal: retrying can
    # interact with checkpoint retention or leave an ambiguous partial save.
    return any(json.loads(line).get('event') == 'STATE_PREPARED'
               for p in Path(folder).glob('actor/resource_rank_*.jsonl')
               for line in p.read_text().splitlines() if line.strip())


def save_with_resource_wait(save, out, step, metrics, verify, timeout=86400,
                            *, clock=time.monotonic, wait=wait_for_resources,
                            sampler=host_sample):
    out = Path(out)
    folder = out / f'global_step_{step}'
    out.mkdir(parents=True, exist_ok=True)
    settings = policy()
    deadline = clock() + timeout
    journal = out / 'checkpoint_resource_wait.jsonl'

    def observed_sample():
        verify()
        sample = sampler()
        atomic_json(out / 'status.json', dict(metrics,
            status='WAITING_CHECKPOINT_RESOURCES', checkpoint_step=step,
            checkpoint_required_host_gib=settings['min_available_gib'],
            checkpoint_available_host_gib=sample['memory']['MemAvailable_kib'] / 1024**2,
            checkpoint_wait_updated_unix=sample['timestamp_unix']))
        return sample

    while True:
        remaining = deadline - clock()
        if remaining <= 0:
            raise TimeoutError('GRPO checkpoint resource wait exceeded configured deadline')
        try:
            # Keep the original admission thresholds, disk, PSI and I/O lock.
            wait(dict(settings, wait_timeout_seconds=min(180, remaining)),
                 out, journal, sampler=observed_sample)
        except TimeoutError:
            continue
        atomic_json(out / 'status.json', dict(metrics, status='SAVING_CHECKPOINT',
                                             checkpoint_step=step))
        try:
            save()
        except RuntimeError as exc:
            # A race can consume RAM between driver admission and rank 0's
            # admission. Only an admission timeout BEFORE state preparation is
            # retryable. Never swallow OOM, disk, serialization or other errors.
            if ('Checkpoint resource wait exhausted:' not in str(exc)
                    or state_prepared(folder)):
                raise
            continue
        atomic_json(out / 'status.json', dict(metrics, status='CHECKPOINT_SAVED',
                                             checkpoint_step=step))
        return
