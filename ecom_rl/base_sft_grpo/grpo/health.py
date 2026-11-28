"""Driver-side round admission using the existing cooperative host resource policy."""
import time
from pathlib import Path

from ecom_rl.common.io import atomic_json
from ecom_rl.base_sft_grpo.grpo.checkpoint_resources import host_sample, policy, wait_for_resources


def wait_for_round_resources(out, phase, step, updates, verify, timeout=86400,
                             *, clock=time.monotonic, wait=wait_for_resources,
                             sampler=host_sample):
    out = Path(out)
    settings = policy()
    settings['wait_timeout_seconds'] = timeout
    def observed():
        verify()
        sample = sampler()
        atomic_json(out / 'status.json', dict(status='WAITING_ROUND_RESOURCES',
            phase=phase, next_round=step, actor_updates_total=updates,
            required_host_gib=settings['min_available_gib'],
            available_host_gib=sample['memory']['MemAvailable_kib'] / 1024**2,
            resource_check_unix=sample['timestamp_unix']))
        return sample
    wait(settings, out, out / 'round_resource_wait.jsonl', sampler=observed,
         clock=clock)
    atomic_json(out / 'status.json', dict(status=phase, next_round=step,
                                         actor_updates_total=updates))


def checkpoint_milestones(stop_round, warmup_rounds, interval=None):
    if interval is None:
        return {warmup_rounds + 25, stop_round}
    if interval <= 0:
        raise ValueError('GRPO checkpoint interval must be positive')
    return {stop_round, *range(interval, stop_round, interval)}


def should_checkpoint(updated, every_update, first_update, step, milestones):
    return bool((updated and every_update) or first_update or step in milestones)
