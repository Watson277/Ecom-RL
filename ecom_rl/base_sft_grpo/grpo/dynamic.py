"""Bounded whole-group resampling: train only complete groups with both0and1."""
from dataclasses import dataclass
import copy

from ecom_rl.base_sft_grpo.grpo.core import complete_groups, digest, official_training_view
from ecom_rl.base_sft_grpo.grpo.refill import collect_with_refill, refill_policy


@dataclass(frozen=True)
class DynamicPolicy:
    enabled: bool = False
    max_blocks_per_group: int = 1


def dynamic_policy(grpo):
    value = grpo.get('dynamic_sampling', {})
    enabled = value.get('enabled', False)
    blocks = value.get('max_blocks_per_group', 4 if enabled else 1)
    if type(enabled) is not bool or type(blocks) is not int or not 1 <= blocks <= 16:
        raise ValueError('Dynamic sampling requires boolean switch and finite1..16group blocks')
    if not enabled and blocks != 1:
        raise ValueError('Disabled dynamic sampling cannot declare extra group blocks')
    if enabled and not refill_policy(grpo).enabled:
        raise ValueError('Dynamic sampling requires valid-member refill')
    return DynamicPolicy(enabled, blocks)


def mixed_group_indices(results, members, group_size=8):
    """Separate official eligibility from the new nonzero-variance training gate."""
    _, ledger = complete_groups(results, members, group_size)
    kept = []
    for group in ledger:
        eligible = group['accepted']
        scores = ([official_training_view(results[i])['grpo_score'] for i in group['indices']]
                  if eligible else [])
        mixed = set(scores) == {0., 1.}
        group.update(eligible_complete=eligible, mixed_rewards=mixed,
                     official_scores=scores, accepted=eligible and mixed,
                     training_exclusion_reason=(None if mixed else 'ZERO_REWARD_VARIANCE'
                                                if eligible else 'INELIGIBLE_MEMBERS'))
        if group['accepted']:
            kept.extend(group['indices'])
    return kept, ledger


def collect_dynamic_groups(members, *, policy, refill, group_size, pool_size,
                           seed, policy_round, generate, write, before_wave=None):
    """Retain the first whole mixed block per task, never force a class ratio.

    Invalid slots are replaced within a block. Once complete, uniform blocks
    are filtered as a whole. Every new block uses fresh, disjoint seed indices,
    with the same task and unchanged Actor. All attempts and filtered blocks
    remain in the journal. Incomplete or uniform groups at the cap never train.
    """
    if not policy.enabled or not refill.enabled:
        raise ValueError('Dynamic collector requires both sampling policies enabled')
    stride = group_size * refill.max_attempts_per_slot * pool_size
    if stride * policy.max_blocks_per_group >= 1000003:
        raise ValueError('Dynamic RNG index range overlaps the next policy round')
    group_slots = {}
    for i, member in enumerate(members):
        group_slots.setdefault(member['group_id'], []).append(i)
    active = list(group_slots)
    final_members = [dict(m) for m in members]
    final_results, final_paths = [None] * len(members), [None] * len(members)
    journal = dict(schema_version=1, sampling_policy='valid-member-refill-dynamic-v1',
                   policy_round=policy_round, seed=seed, initial_raw_episodes=len(members),
                   max_blocks_per_group=policy.max_blocks_per_group, blocks=[],
                   completed_mixed_groups=[], status='COLLECTING_DYNAMIC')
    wave = 0
    try:
        for block_index in range(policy.max_blocks_per_group):
            if not active:
                break
            positions = [i for group in active for i in group_slots[group]]
            batch = []
            for i in positions:
                member = dict(members[i])
                member['index'] += block_index * stride
                member['dynamic_block'] = block_index
                batch.append(member)
            block = dict(block_index=block_index, groups=list(active))
            journal['blocks'].append(block)

            def save_block(value):
                block['member_refill'] = copy.deepcopy(value)
                journal['raw_episodes'] = sum(b.get('member_refill', {}).get('raw_episodes', 0)
                                              for b in journal['blocks'])
                write(journal)

            def before(_):
                nonlocal wave
                if before_wave:
                    before_wave(wave)
                wave += 1

            mm, rr, pp, audit = collect_with_refill(batch, policy=refill, group_size=group_size,
                pool_size=pool_size, seed=seed, policy_round=policy_round,
                generate=generate, write=save_block, before_wave=before)
            _, ledger = mixed_group_indices(rr, mm, group_size)
            for i, m, result, path in zip(positions, mm, rr, pp):
                final_members[i], final_results[i], final_paths[i] = m, result, path
            block['group_decisions'] = ledger
            mixed = {g['group_id'] for g in ledger if g['accepted']}
            journal['completed_mixed_groups'].extend(sorted(mixed))
            # Only complete uniform groups get another block. Member refill cap
            # exhaustion stops that task for this round, preserving its hard cap.
            active = [g['group_id'] for g in ledger if g['eligible_complete'] and not g['mixed_rewards']]
            write(journal)
    except BaseException as exc:
        journal.update(status='FAILED', error_type=type(exc).__name__,
                       selected_result_paths=[p for p in final_paths if p is not None])
        write(journal)
        raise
    kept, ledger = mixed_group_indices(final_results, final_members, group_size)
    block_audits = [b['member_refill'] for b in journal['blocks']]
    raw = sum(a['raw_episodes'] for a in block_audits)
    initial_draws = sum(a['initial_raw_episodes'] for a in block_audits)
    excluded = [g['group_id'] for g in ledger if not g['accepted']]
    unresolved = [i for i, r in enumerate(final_results) if not r['accepted']]
    recovered = {gid for a in block_audits for gid in a['recovered_groups']}
    journal.update(status='COMPLETE' if not excluded else 'BUDGET_EXHAUSTED',
        raw_episodes=raw, refill_episodes=sum(a['refill_episodes'] for a in block_audits),
        dynamic_resample_episodes=initial_draws-len(members),
        dynamic_extra_blocks=sum(len(b['groups']) for b in journal['blocks'][1:]),
        filtered_uniform_blocks=sum(g['eligible_complete'] and not g['mixed_rewards']
                                    for b in journal['blocks'] for g in b['group_decisions']),
        unresolved_slots=unresolved, exhausted_groups=sorted({members[i]['group_id'] for i in unresolved}),
        dynamic_exhausted_groups=excluded, recovered_groups=sorted(recovered),
        training_eligible_episodes=len(kept), group_decisions=ledger,
        selected_result_paths=final_paths, selected_result_hashes=[digest(r) for r in final_results])
    assert raw == len(members) + journal['refill_episodes'] + journal['dynamic_resample_episodes']
    write(journal)
    return final_members, final_results, final_paths, journal
