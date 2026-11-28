"""Bounded on-policy batch filling with persistent training-task coverage."""
import copy
from dataclasses import dataclass
from collections.abc import Sequence

from ecom_rl.base_sft_grpo.grpo.core import digest, group_members
from ecom_rl.base_sft_grpo.grpo.dynamic import collect_dynamic_groups, dynamic_policy, mixed_group_indices
from ecom_rl.base_sft_grpo.grpo.refill import refill_policy


POLICY = 'mixed-batch-coverage-v1'


@dataclass(frozen=True)
class BatchPolicy:
    enabled: bool = False
    target_groups: int = 4
    max_candidate_tasks: int = 16
    max_raw_episodes: int = 1024
    coverage_window_rounds: int = 10
    max_updates_per_task: int = 4
    priority_slots: int = 0
    bootstrap_mixed_task_ids: tuple[str, ...] = ()


def batch_policy(grpo):
    value = grpo.get('batch_sampling', {})
    enabled = value.get('enabled', False)
    if type(enabled) is not bool:
        raise ValueError('batch_sampling.enabled must be boolean')
    names = ('target_groups', 'max_candidate_tasks', 'max_raw_episodes',
             'coverage_window_rounds', 'max_updates_per_task')
    defaults = BatchPolicy()
    values = {k: value.get(k, getattr(defaults, k)) for k in names}
    if any(type(v) is not int or v < 1 for v in values.values()):
        raise ValueError('Batch/coverage limits must be positive integers')
    priority_slots = value.get('priority_slots', 0)
    if type(priority_slots) is not int or not 0 <= priority_slots < values['target_groups']:
        raise ValueError('Batch priority must leave at least one exploration slot')
    bootstrap = value.get('bootstrap_mixed_task_ids', ())
    if (not isinstance(bootstrap, Sequence) or isinstance(bootstrap, (str, bytes))
            or any(type(i) is not str or not i.isdecimal() for i in bootstrap)
            or len(bootstrap) != len(set(bootstrap)) or (bootstrap and not priority_slots)):
        raise ValueError('Invalid bootstrap mixed task IDs')
    p = BatchPolicy(enabled=enabled, priority_slots=priority_slots,
                    bootstrap_mixed_task_ids=tuple(bootstrap), **values)
    if not (p.target_groups <= p.max_candidate_tasks <= 60
            and p.coverage_window_rounds <= 100
            and p.max_updates_per_task <= p.coverage_window_rounds
            and p.max_raw_episodes <= 16384):
        raise ValueError('Invalid finite batch/coverage limits')
    if enabled:
        dynamic, refill = dynamic_policy(grpo), refill_policy(grpo)
        if not dynamic.enabled or p.target_groups != grpo.get('tasks_per_round'):
            raise ValueError('Batch filling requires dynamic sampling and the selected group target')
        if p.max_raw_episodes < p.target_groups * refill.max_attempts_per_group * dynamic.max_blocks_per_group:
            raise ValueError('Raw budget must reserve one worst-case attempt for each initial task')
    return p


def new_coverage(rows, seed):
    ids = [str(r['official_task']['id']) for r in rows]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('Coverage requires unique official training tasks')
    return dict(schema_version=1, policy=POLICY, pool_sha256=digest(rows), seed=int(seed),
        completed_round=0, selection_serial=0, tasks=[dict(task_id=task_id,
            candidate_visits=0, raw_episodes=0, returned_episodes=0, eligible_episodes=0,
            successes=0, failures=0, invalid_episodes=0, error_reasons={},
            mixed_groups=0, trained_groups=0, update_rounds=[],
            last_sampled_round=0, last_mixed_round=0) for task_id in ids])


def validate_coverage(state, rows, seed, completed_round):
    expected = new_coverage(rows, seed)
    for key in ('schema_version', 'policy', 'pool_sha256', 'seed'):
        if state.get(key) != expected[key]:
            raise ValueError('Coverage identity drift: ' + key)
    if state.get('completed_round') != completed_round or len(state.get('tasks', [])) != len(rows):
        raise ValueError('Coverage round/pool drift')
    for saved, initial in zip(state['tasks'], expected['tasks']):
        counters = ('candidate_visits', 'raw_episodes', 'returned_episodes', 'eligible_episodes',
                    'successes', 'failures', 'invalid_episodes', 'mixed_groups', 'trained_groups')
        history = saved.get('update_rounds', [])
        errors = saved.get('error_reasons', {})
        # Older coverage snapshots have no recency evidence.
        last_sampled = saved.get('last_sampled_round', 0)
        last_mixed = saved.get('last_mixed_round', 0)
        if (saved.get('task_id') != initial['task_id']
                or any(type(saved.get(k)) is not int or saved[k] < 0 for k in counters)
                or any(type(v) is not int or not 0 < v <= completed_round for v in history)
                or history != sorted(set(history))
                or len(history) != saved['trained_groups']
                or not saved['trained_groups'] <= saved['mixed_groups'] <= saved['candidate_visits']
                or not saved['eligible_episodes'] <= saved['returned_episodes'] <= saved['raw_episodes']
                or saved['successes'] + saved['failures'] != saved['eligible_episodes']
                or saved['eligible_episodes'] + saved['invalid_episodes'] != saved['returned_episodes']
                or any(type(v) is not int or v < 0 for v in errors.values())
                or sum(errors.values()) != saved['invalid_episodes']
                or type(last_sampled) is not int or type(last_mixed) is not int
                or not 0 <= last_mixed <= last_sampled <= completed_round
                or (last_sampled and not saved['candidate_visits'])
                or (last_mixed and not saved['mixed_groups'])):
            raise ValueError('Coverage counters/history drift')
    if state.get('selection_serial') != sum(t['candidate_visits'] for t in state['tasks']):
        raise ValueError('Coverage selection counter drift')
    return copy.deepcopy(state)


def choose_tasks(state, excluded, count, policy, policy_round, *, retained_priority=0, opening_tasks=()):
    """Prefer recently mixed tasks within the priority budget, or use legacy coverage.

    The rolling admission cap expires by collection round, including skipped
    rounds, so unavailable batches cannot lock the scheduler indefinitely.
    """
    chosen, capped = [], []
    available = []
    for i, task in enumerate(state['tasks']):
        if i in excluded:
            continue
        recent = sum(r >= policy_round-policy.coverage_window_rounds+1 for r in task['update_rounds'])
        (capped if recent >= policy.max_updates_per_task else available).append(i)
    priority_remaining = policy.priority_slots - retained_priority
    oldest_recent = max(1, policy_round - policy.coverage_window_rounds)
    opening_order = {task: rank for rank, task in enumerate(opening_tasks)}
    while available and len(chosen) < count:
        serial = state['selection_serial']
        priority_candidates = []
        if priority_remaining > 0:
            for i in available:
                task = state['tasks'][i]
                last_mixed = task.get('last_mixed_round', 0)
                recent_mixed = last_mixed >= oldest_recent and last_mixed == task.get('last_sampled_round', 0)
                bootstrap = (policy_round <= policy.coverage_window_rounds and not task['candidate_visits']
                             and task['task_id'] in policy.bootstrap_mixed_task_ids)
                if recent_mixed or bootstrap:
                    priority_candidates.append(i)
        mode = ('recent_mixed' if priority_candidates else 'least_sampled' if policy.priority_slots
                else 'least_visited' if serial % 2 == 0 else 'least_trained')

        def priority(i):
            task = state['tasks'][i]
            visits, used = task['candidate_visits'], task['trained_groups']
            if mode == 'recent_mixed':
                rank = (-task.get('last_mixed_round', 0), used, task['raw_episodes'])
            elif mode == 'least_sampled':
                rank = (task['raw_episodes'], visits, used)
            else:
                rank = (visits, used) if mode == 'least_visited' else (used, visits)
            return (*rank, digest([state['seed'], serial, task['task_id']]))

        opening = [i for i in available if state['tasks'][i]['task_id'] in opening_order]
        if opening:
            i = min(opening, key=lambda idx: opening_order[state['tasks'][idx]['task_id']])
            mode = 'opening_priority' if priority_remaining > 0 else 'opening_exploration'
        else:
            i = min(priority_candidates or available, key=priority)
        available.remove(i)
        state['tasks'][i]['candidate_visits'] += 1
        state['selection_serial'] += 1
        chosen.append(dict(task_index=i, task_id=state['tasks'][i]['task_id'], mode=mode, serial=serial,
                           bootstrap=(mode == 'recent_mixed' and not state['tasks'][i].get('last_mixed_round'))))
        if mode in {'recent_mixed', 'opening_priority'}:
            priority_remaining -= 1
    return chosen, capped


def _record_attempts(state, audit):
    for block in audit.get('blocks', []):
        for attempt in block.get('member_refill', {}).get('attempts', []):
            task = state['tasks'][attempt['member']['task_index']]
            task['raw_episodes'] += 1
            if attempt['status'] != 'RETURNED' or 'accepted' not in attempt:
                continue
            task['returned_episodes'] += 1
            if attempt['accepted']:
                score = attempt['official_reward']
                if score not in (0., 1.):
                    raise ValueError('Coverage requires the native binary reward')
                task['eligible_episodes'] += 1
                task['successes' if score == 1. else 'failures'] += 1
            else:
                task['invalid_episodes'] += 1
                reason = str(attempt['reason'])
                task['error_reasons'][reason] = task['error_reasons'].get(reason, 0) + 1


def coverage_summary(state):
    tasks = state['tasks']
    return dict(sampled_tasks=sum(t['candidate_visits'] > 0 for t in tasks),
        mixed_tasks=sum(t['mixed_groups'] > 0 for t in tasks),
        trained_tasks=sum(t['trained_groups'] > 0 for t in tasks),
        maximum_task_trained_groups=max(t['trained_groups'] for t in tasks),
        trained_groups_total=sum(t['trained_groups'] for t in tasks))


def record_update(state, members, policy, policy_round):
    indices = sorted({m['task_index'] for m in members})
    if len(indices) != policy.target_groups:
        raise ValueError('Coverage admission requires exactly the target distinct tasks')
    for i in indices:
        task = state['tasks'][i]
        recent = [r for r in task['update_rounds'] if r >= policy_round-policy.coverage_window_rounds+1]
        if policy_round in task['update_rounds'] or len(recent) >= policy.max_updates_per_task:
            raise ValueError('Duplicate update or task exposure cap exceeded')
    for i in indices:
        state['tasks'][i]['trained_groups'] += 1
        state['tasks'][i]['update_rounds'].append(policy_round)


def collect_batch(rows, *, state, policy, dynamic, refill, group_size, seed,
                  policy_round, generate, write, before_wave=None, opening_tasks=()):
    """Fill a batch under one frozen Actor; never update using a partial buffer.

    Before dispatch we reserve the worst-case cost of each candidate, returning
    unused reservation after collection. A round can therefore stop with less
    than one candidate's worst-case budget left. Existing retry rules stay exact.
    """
    if not policy.enabled or not dynamic.enabled or not refill.enabled:
        raise ValueError('Batch collector requires all sampling policies enabled')
    state = validate_coverage(state, rows, seed, policy_round-1)
    selected_members, selected_results, selected_paths = [], [], []
    visited = set()
    reservation = refill.max_attempts_per_group * dynamic.max_blocks_per_group
    journal = dict(schema_version=1, sampling_policy=POLICY, policy_round=policy_round,
        target_groups=policy.target_groups, max_candidate_tasks=policy.max_candidate_tasks,
        max_raw_episodes=policy.max_raw_episodes, raw_reservation_per_task=reservation,
        priority_slots=policy.priority_slots, retained_priority_groups=0,
        candidates=[], status='COLLECTING_BATCH', raw_episodes=0)
    if opening_tasks:
        journal['opening_task_ids'] = list(opening_tasks)
    wave = 0

    def save():
        journal['raw_episodes'] = sum(c.get('dynamic_audit', {}).get('raw_episodes', 0)
                                      for c in journal['candidates'])
        journal['coverage_state'] = copy.deepcopy(state)
        journal['selected_result_paths'] = list(selected_paths)
        write(journal)

    try:
        while len(selected_members) < policy.target_groups * group_size:
            remaining = policy.max_raw_episodes - journal['raw_episodes']
            slots = min(policy.target_groups-len(selected_members)//group_size,
                        policy.max_candidate_tasks-len(visited), remaining//reservation)
            if slots <= 0:
                journal['stop_reason'] = ('CANDIDATE_LIMIT' if len(visited) >= policy.max_candidate_tasks
                                          else 'RAW_RESERVATION_LIMIT')
                break
            choices, capped = choose_tasks(state, visited, slots, policy, policy_round,
                                           retained_priority=journal['retained_priority_groups'],
                                           opening_tasks=opening_tasks)
            journal['capped_task_ids'] = [state['tasks'][i]['task_id'] for i in capped]
            if not choices:
                journal['stop_reason'] = 'NO_UNVISITED_UNCAPPED_TASKS'
                break
            visited.update(c['task_index'] for c in choices)
            candidate = dict(selection=choices)
            journal['candidates'].append(candidate)
            members = group_members(rows, [c['task_index'] for c in choices], seed=seed,
                                    policy_round=policy_round, group_size=group_size)

            def save_candidate(audit):
                candidate['dynamic_audit'] = copy.deepcopy(audit)
                save()

            def before(_):
                nonlocal wave
                if before_wave:
                    before_wave(wave)
                wave += 1

            try:
                mm, rr, pp, audit = collect_dynamic_groups(members, policy=dynamic, refill=refill,
                    group_size=group_size, pool_size=len(rows), seed=seed, policy_round=policy_round,
                    generate=generate, write=save_candidate, before_wave=before)
            except BaseException:
                _record_attempts(state, candidate.get('dynamic_audit', {}))
                raise
            _record_attempts(state, audit)
            kept, _ = mixed_group_indices(rr, mm, group_size)
            mixed_tasks = {mm[j]['task_index'] for j in kept}
            for choice in choices:
                i = choice['task_index']
                task = state['tasks'][i]
                task['last_sampled_round'] = policy_round
                if i in mixed_tasks:
                    task['mixed_groups'] += 1
                    task['last_mixed_round'] = policy_round
                    if choice['mode'] in {'recent_mixed', 'opening_priority'}:
                        journal['retained_priority_groups'] += 1
            selected_members.extend(mm[i] for i in kept)
            selected_results.extend(rr[i] for i in kept)
            selected_paths.extend(pp[i] for i in kept)
            save()
    except BaseException as exc:
        journal.update(status='FAILED', error_type=type(exc).__name__)
        save()
        raise
    state['completed_round'] = policy_round
    audits = [c['dynamic_audit'] for c in journal['candidates']]
    ready = len(selected_members) == policy.target_groups * group_size
    journal.update(status='READY' if ready else 'BATCH_UNFILLED', ready_for_update=ready,
        stop_reason='TARGET_REACHED' if ready else journal['stop_reason'],
        candidate_tasks=len(visited), mixed_groups=len(selected_members)//group_size,
        initial_raw_episodes=len(visited)*group_size,
        replacement_task_episodes=max(0, len(visited)-policy.target_groups)*group_size,
        refill_episodes=sum(a['refill_episodes'] for a in audits),
        dynamic_resample_episodes=sum(a['dynamic_resample_episodes'] for a in audits),
        dynamic_extra_blocks=sum(a['dynamic_extra_blocks'] for a in audits),
        filtered_uniform_blocks=sum(a['filtered_uniform_blocks'] for a in audits),
        unresolved_slots=[(n, i) for n, a in enumerate(audits) for i in a['unresolved_slots']],
        exhausted_groups=[g for a in audits for g in a['exhausted_groups']],
        dynamic_exhausted_groups=[g for a in audits for g in a['dynamic_exhausted_groups']],
        recovered_groups=[g for a in audits for g in a['recovered_groups']],
        training_eligible_episodes=len(selected_members),
        selected_result_hashes=[digest(r) for r in selected_results],
        partial_buffer_discarded=not ready and bool(selected_members))
    save()
    assert journal['raw_episodes'] <= policy.max_raw_episodes
    assert journal['raw_episodes'] == (journal['initial_raw_episodes'] + journal['refill_episodes']
                                       + journal['dynamic_resample_episodes'])
    validate_coverage(state, rows, seed, policy_round)
    return selected_members, selected_results, selected_paths, journal, state
