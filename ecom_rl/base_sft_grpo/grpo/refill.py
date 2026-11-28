"""Replace ineligible group slots, preserving all eligible0/1 outcomes on-policy."""
from collections import Counter
from dataclasses import dataclass
import json

from ecom_rl.base_sft_grpo.grpo.core import digest, official_training_view


@dataclass(frozen=True)
class RefillPolicy:
    enabled: bool = False
    max_attempts_per_slot: int = 1
    max_attempts_per_group: int = 8

    @property
    def name(self):
        return 'valid-member-refill-v1' if self.enabled else 'complete-group-drop-v1'


def refill_policy(grpo):
    value = grpo.get('member_refill', {})
    enabled = value.get('enabled', False)
    if type(enabled) is not bool:
        raise ValueError('member_refill.enabled must be boolean')
    group_size = int(grpo.get('group_size', 8))
    slots = value.get('max_attempts_per_slot', 8 if enabled else 1)
    total = value.get('max_attempts_per_group', group_size * slots)
    if type(slots) is not int or type(total) is not int:
        raise ValueError('Member refill budgets must be integers')
    if not 1 <= slots <= 32 or not group_size <= total <= group_size * slots:
        raise ValueError('Member refill needs finite positive slot/group budgets')
    if not enabled and (slots != 1 or total != group_size):
        raise ValueError('Disabled refill cannot declare extra rollout attempts')
    return RefillPolicy(enabled, slots, total)


def sampling_budget(grpo):
    policy = refill_policy(grpo)
    from ecom_rl.base_sft_grpo.grpo.dynamic import dynamic_policy
    dynamic = dynamic_policy(grpo)
    from ecom_rl.base_sft_grpo.grpo.buffer import batch_policy, POLICY
    batch = batch_policy(grpo)
    rounds = int(grpo.get('warmup_rounds') + grpo.get('optimization_rounds'))
    groups = int(grpo.get('tasks_per_round'))
    result = dict(policy='valid-member-refill-dynamic-v1' if dynamic.enabled else policy.name,
                member_refill_enabled=policy.enabled, dynamic_sampling_enabled=dynamic.enabled,
                max_blocks_per_group=dynamic.max_blocks_per_group,
                initial_raw_episodes=rounds * groups * int(grpo.get('group_size')),
                maximum_raw_episodes=rounds * groups * policy.max_attempts_per_group * dynamic.max_blocks_per_group,
                maximum_raw_per_round=groups * policy.max_attempts_per_group * dynamic.max_blocks_per_group,
                max_attempts_per_slot=policy.max_attempts_per_slot,
                max_attempts_per_group=policy.max_attempts_per_group,
                selection=('first complete mixed0/1block per task; whole uniform blocks filtered'
                           if dynamic.enabled else 'first eligible trajectory per logical slot; accept official0and1 equally'))
    result['batch_sampling_enabled'] = batch.enabled
    if batch.enabled:
        result.update(policy=POLICY, target_groups=batch.target_groups,
            max_candidate_tasks_per_round=batch.max_candidate_tasks,
            maximum_raw_per_round=batch.max_raw_episodes,
            maximum_raw_episodes=rounds*batch.max_raw_episodes,
            max_initial_task_draws_per_round=batch.max_candidate_tasks*int(grpo.get('group_size')),
            initial_raw_semantics='Nominal first target groups only; replacements counted in actual initial draws',
            coverage_window_rounds=batch.coverage_window_rounds,
            max_updates_per_task=batch.max_updates_per_task,
            priority_slots=batch.priority_slots,
            bootstrap_mixed_task_ids=list(batch.bootstrap_mixed_task_ids),
            task_selection=('recent_mixed_then_least_sampled' if batch.priority_slots
                            else 'alternate_least_visited_and_least_trained'),
            selection='Frozen Actor until target distinct mixed groups; partial buffers never update; bounded fair task replacement')
    return result


def collect_with_refill(members, *, policy, group_size, pool_size, seed,
                        policy_round, generate, write, before_wave=None):
    """All waves use the same Actor. A validated slot is never sampled again.

    ``generate`` returns ordered canonical results and paths. The journal stores
    every attempt, including failed dispatches; selected arrays keep logical
    group slots0..G-1, while each retry gets a new transport index/RNG seed.
    """
    if not policy.enabled:
        raise ValueError('Use the legacy collector when member refill is disabled')
    if not members or pool_size <= 0 or group_size < 2:
        raise ValueError('Invalid refill group inputs')
    if group_size * policy.max_attempts_per_slot * pool_size >= 1000003:
        raise ValueError('Refill RNG index range could overlap the next policy round')
    keys = [(m['group_id'], m['sample_index']) for m in members]
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate logical group slot')
    slots_by_group = {}
    for i, member in enumerate(members):
        slots_by_group.setdefault(member['group_id'], []).append(i)
    if any({members[i]['sample_index'] for i in indices} != set(range(group_size))
           for indices in slots_by_group.values()):
        raise ValueError('Refill requires every logical slot of each group')
    chosen_members = [dict(m) for m in members]
    results, paths = [None] * len(members), [None] * len(members)
    slot_attempts = [0] * len(members)
    group_attempts = Counter()
    attempts = []
    journal = dict(schema_version=1, sampling_policy=policy.name,
                   policy_round=policy_round, seed=seed, group_size=group_size,
                   initial_raw_episodes=len(members), attempts=attempts,
                   max_attempts_per_slot=policy.max_attempts_per_slot,
                   max_attempts_per_group=policy.max_attempts_per_group)
    wave = 0
    try:
        while True:
            pending = []
            reserved = Counter()
            for i, member in enumerate(members):
                gid = member['group_id']
                if results[i] is not None and results[i]['accepted']:
                    continue
                if (slot_attempts[i] >= policy.max_attempts_per_slot
                        or group_attempts[gid] + reserved[gid] >= policy.max_attempts_per_group):
                    continue
                pending.append(i)
                reserved[gid] += 1
            if not pending:
                break
            if before_wave:
                before_wave(wave)
            batch, entries = [], []
            for i in pending:
                member = dict(members[i])
                member['attempt_number'] = slot_attempts[i] + 1
                member['index'] = members[i]['index'] + slot_attempts[i] * group_size * pool_size
                rollout_seed = int(seed) + member['index'] + int(policy_round) * 1000003
                entry = dict(member=member, logical_index=i, wave=wave,
                             rollout_seed=rollout_seed, status='DISPATCHED')
                batch.append(member)
                attempts.append(entry)
                entries.append(entry)
                slot_attempts[i] += 1
                group_attempts[member['group_id']] += 1
            journal.update(status='REFILLING', wave=wave, raw_episodes=len(attempts))
            write(journal)
            new_results, new_paths = generate(batch)
            if len(new_results) != len(batch) or len(new_paths) != len(batch):
                raise ValueError('Refill result/member count drift')
            for i, member, result, path, entry in zip(pending, batch, new_results, new_paths, entries):
                entry.update(status='RETURNED', result_path=str(path), result_sha256=digest(result))
                expected_task = json.loads(member['scenario_json'])
                task_id = expected_task.get('id', expected_task.get('task', {}).get('id'))
                if (result.get('official_task_sha256') != member['scenario_sha256']
                        or result.get('task_id') != task_id):
                    raise ValueError('Refill result task/scenario binding drift')
                if result.get('seed') != entry['rollout_seed'] or type(result.get('accepted')) is not bool:
                    raise ValueError('Refill RNG identity/admission metadata drift')
                if result['accepted']:
                    # Integrity check only. Both official0and1 are always accepted.
                    official_training_view(result)
                chosen_members[i], results[i], paths[i] = member, result, str(path)
                entry.update(accepted=result['accepted'], reason=result['reason'],
                             official_reward=(result['reward']['official_reward'] if result['accepted'] else None))
            wave += 1
            write(journal)
    except BaseException as exc:
        journal.update(status='FAILED', error_type=type(exc).__name__,
                       selected_result_paths=[p for p in paths if p is not None])
        write(journal)
        raise
    if any(r is None for r in results):
        raise ValueError('Refill group budget did not allow the initial draw')
    unresolved = [i for i, r in enumerate(results) if not r['accepted']]
    exhausted = {members[i]['group_id'] for i in unresolved}
    initially_incomplete = {a['member']['group_id'] for a in attempts
                            if a['wave'] == 0 and a.get('accepted') is False}
    journal.update(status='COMPLETE' if not unresolved else 'BUDGET_EXHAUSTED',
                   raw_episodes=len(attempts), refill_episodes=len(attempts)-len(members),
                   waves=wave, unresolved_slots=unresolved,
                   exhausted_groups=sorted(exhausted),
                   recovered_groups=sorted(initially_incomplete-exhausted),
                   eligible_members=sum(r['accepted'] for r in results),
                   group_attempts=dict(group_attempts), selected_result_paths=paths,
                   selected_result_hashes=[digest(r) for r in results])
    write(journal)
    return chosen_members, results, paths, journal
