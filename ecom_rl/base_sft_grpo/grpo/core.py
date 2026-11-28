"""Complete-task groups, reward ablation and deterministic sampling schedule."""
import copy
import hashlib
import json
import math
import random
from collections import defaultdict


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=False).encode()).hexdigest()


def schedule(pool_size, seed, rounds=52, tasks_per_round=4):
    if tasks_per_round < 1 or pool_size < tasks_per_round:
        raise ValueError('Task pool must contain at least one complete round')
    rng = random.Random(seed)
    order = []
    while len(order) < rounds * tasks_per_round:
        epoch = list(range(pool_size))
        rng.shuffle(epoch)
        tail = len(order) % tasks_per_round
        if tail:
            # Fill the boundary round with distinct tasks while retaining each
            # task exactly once in this shuffled pass through the pool.
            previous = set(order[-tail:])
            prefix = [i for i in epoch if i not in previous][:tasks_per_round - tail]
            used = set(prefix)
            epoch = prefix + [i for i in epoch if i not in used]
        order.extend(epoch)
    return [order[i:i + tasks_per_round]
            for i in range(0, rounds * tasks_per_round, tasks_per_round)]


def group_members(rows, task_indices, *, seed, policy_round, group_size=8):
    """Task/plan stays identical; per-member rollout RNG uses a unique index."""
    members = []
    if len(set(task_indices)) != len(task_indices):
        raise ValueError('Duplicate task in one round')
    for task_index in task_indices:
        scenario = rows[task_index].get('official_task', rows[task_index].get('scenario'))
        if scenario is None:
            raise ValueError('Task payload missing')
        scenario_sha = digest(scenario)
        task_id = scenario['id'] if 'official_task' in rows[task_index] else scenario['task']['id']
        key = digest([seed, policy_round, task_id, scenario_sha, 0])
        for sample_index in range(group_size):
            # The frozen loop derives RNG from retail.seed + index + round*1000003.
            # Distinct sample indices within one task must never share that RNG.
            transport_index = task_index + sample_index * len(rows)
            members.append(dict(group_id=key, task_index=task_index,
                                sample_index=sample_index, index=transport_index,
                                scenario_sha256=scenario_sha,
                                scenario_json=json.dumps(scenario, ensure_ascii=False)))
    return members


def complete_groups(results, members, group_size=8):
    if len(results) != len(members):
        raise ValueError('Result/member count drift')
    grouped = defaultdict(list)
    for index, (result, member) in enumerate(zip(results, members)):
        if result.get('official_task_sha256', result.get('scenario_sha256')) != member['scenario_sha256']:
            raise ValueError('Result belongs to another scenario')
        grouped[member['group_id']].append(index)
    kept, ledger = [], []
    for key, indices in grouped.items():
        slots = {members[i]['sample_index'] for i in indices}
        if len(indices) != group_size or slots != set(range(group_size)):
            raise ValueError('Incomplete/duplicate GRPO group')
        if len({results[i]['task_id'] for i in indices}) != 1:
            raise ValueError('Mixed tasks in GRPO group')
        accepted = all(results[i]['accepted'] is True for i in indices)
        if accepted:
            first_prompts = {results[i]['calls'][0]['prompt_sha256'] for i in indices}
            native = all('official_task_sha256' in results[i] for i in indices)
            if len(first_prompts) != 1 and not native:
                raise ValueError('Group initial public prompt drift')
            kept.extend(indices)
        ledger.append(dict(group_id=key, accepted=accepted, indices=indices,
                           initial_prompt_variants=(len(first_prompts) if accepted else None),
                           reasons=[results[i]['reason'] for i in indices
                                    if not results[i]['accepted']]))
    return kept, ledger


def official_training_view(result):
    """Use the unmodified native binary outcome, never a Rubric or policy gate."""
    scored_protocol = (result['status'] == 'MODEL_ERROR' and result.get('protocol_failure_scored') is True)
    if not result['accepted'] or (result['status'] != 'COMPLETE' and not scored_protocol):
        raise ValueError('Unscored episode cannot receive a fabricated zero')
    value = copy.deepcopy(result)
    reward = value['reward']
    score = reward.get('official_reward')
    if type(score) not in (int, float) or score not in (0., 1.):
        raise ValueError('Native outcome missing or not binary')
    if reward.get('reward_mode') != 'official_terminal':
        raise ValueError('Custom reward mode forbidden')
    if reward.get('terminal_policy_override_used') is not False:
        raise ValueError('Custom terminal policy override forbidden')
    expected = [0.] * len(value['response_mask'])
    last = value['segments'][-1]['end'] - 1
    if not 0 <= last < len(expected) or value['response_mask'][last] != 1:
        raise ValueError('Terminal token alignment invalid')
    expected[last] = float(score)
    if reward.get('terminal_reward') != score or reward.get('candidate_rewards') != expected:
        raise ValueError('Training reward differs from native terminal outcome')
    value['grpo_arm'] = 'G-V'
    value['grpo_score'] = float(score)
    return value


def relative_advantages(scores, group_ids, group_size=8, epsilon=1e-6):
    """Sample std (correction=1), matching pinned verl outcome-GRPO."""
    if len(scores) != len(group_ids) or not scores:
        raise ValueError('Empty or inconsistent advantage inputs')
    grouped = defaultdict(list)
    for i, key in enumerate(group_ids):
        if not math.isfinite(scores[i]):
            raise ValueError('Nonfinite group score')
        grouped[key].append(i)
    advantages = [0.] * len(scores)
    diagnostics = []
    for key, indices in grouped.items():
        if len(indices) != group_size or group_size < 2:
            raise ValueError('GRPO requires a full group; singleton is forbidden')
        mean = math.fsum(scores[i] for i in indices) / group_size
        std = math.sqrt(math.fsum((scores[i] - mean) ** 2 for i in indices) / (group_size - 1))
        for i in indices:
            advantages[i] = (scores[i] - mean) / (std + epsilon)
        diagnostics.append(dict(group_id=key, mean=mean, std=std,
                                nonzero_variance=std > 0))
    return advantages, diagnostics


def balance_decision_batch(batch, world_size):
    """Sort decisions by token length descending and interleave across DP ranks.

    DataProto.chunk(world_size) slices contiguous blocks [0:K], [K:2K], ...
    Laying out chunk r as sorted[r::world_size] gives every rank virtually
    identical sequence lengths at every micro-batch step, eliminating FSDP
    straggler wait without altering the commutative GRPO gradient sum.
    """
    n = len(batch)
    if world_size <= 1 or n <= world_size or n % world_size != 0:
        return batch
    lengths = batch.batch['attention_mask'].sum(-1).tolist()
    order = sorted(range(n), key=lambda i: (-lengths[i], i))
    k = n // world_size
    interleaved = [order[step * world_size + r] for r in range(world_size) for step in range(k)]
    return batch.select_idxs(interleaved)


def plan_packed_micro_batches(lengths, world_size, max_tokens):
    """Compute a single rank-shared list of packed micro-batch sizes.

    All DP ranks MUST execute the exact same number of FSDP forwards/backwards.
    Using max_r(length[r, step]) across ranks guarantees identical pack counts
    with zero deadlock risk while respecting max_tokens (any single decision
    exceeding max_tokens runs solo as size 1).
    """
    n = len(lengths)
    if n == 0 or world_size < 1 or n % world_size != 0:
        raise ValueError('Decision count must be a positive multiple of world_size')
    k = n // world_size
    step_max = [max(int(lengths[r * k + step]) for r in range(world_size)) for step in range(k)]
    sizes = []
    cur_sz = 0
    cur_tok = 0
    for tok in step_max:
        if cur_sz > 0 and cur_tok + tok > max_tokens:
            sizes.append(cur_sz)
            cur_sz = 0
            cur_tok = 0
        cur_sz += 1
        cur_tok += tok
    if cur_sz:
        sizes.append(cur_sz)
    if sum(sizes) != k:
        raise RuntimeError('Packed micro-batch partition lost decisions')
    return sizes
