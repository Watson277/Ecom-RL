"""Full-episode outcome-GRPO; no Critic, no decision-level grouping."""
import json
import math
import time
from pathlib import Path
from uuid import uuid4
import numpy as np
import torch
from verl import DataProto
from verl.trainer.ppo.ray_trainer import RayPPOTrainer
from verl.utils.metric import reduce_metrics
from ecom_rl.common.io import atomic_json
from ecom_rl.base_sft_grpo.grpo.dataset import RetailDataset
from ecom_rl.base_sft_grpo.grpo.decisions import decision_batch
from ecom_rl.base_sft_grpo.grpo.core import balance_decision_batch, plan_packed_micro_batches
from ecom_rl.base_sft_grpo.grpo.core import schedule, group_members, complete_groups, official_training_view, relative_advantages
from ecom_rl.base_sft_grpo.grpo.core import digest
from ecom_rl.base_sft_grpo.grpo.refill import refill_policy, collect_with_refill
from ecom_rl.base_sft_grpo.grpo.dynamic import dynamic_policy, collect_dynamic_groups, mixed_group_indices
from ecom_rl.base_sft_grpo.grpo.buffer import (POLICY, batch_policy, new_coverage, validate_coverage,
                               collect_batch, record_update, coverage_summary)


def broadcast_advantages(batch, episode_advantages):
    mask = batch.batch['response_mask']
    values = torch.zeros_like(mask, dtype=torch.float32)
    for row, episode in enumerate(batch.non_tensor_batch['episode_index']):
        if episode >= 0:
            values[row] = mask[row] * episode_advantages[int(episode)]
    batch.batch['advantages'] = values
    return batch


class RetailGRPOTrainer(RayPPOTrainer):
    def _validate(self, *args, **kwargs):
        if self.config.retail.get('task_pool') == 'official_train74':
            raise ValueError('Train74 has no independent online validation set')
        return super()._validate(*args, **kwargs)

    def generate_members(self, dataset, members, policy_round):
        samples = [dataset[m['task_index']] for m in members]
        raw = {}
        for key in samples[0]:
            raw[key] = (torch.stack([s[key] for s in samples]) if torch.is_tensor(samples[0][key])
                        else np.array([s[key] for s in samples], dtype=object))
        raw['index'] = np.array([m['index'] for m in members], dtype=object)
        transport = DataProto.from_single_dict(raw)
        transport.non_tensor_batch['uid'] = np.array([uuid4().hex for _ in members], dtype=object)
        generation = self._get_gen_batch(transport)
        generation.non_tensor_batch['policy_step'] = np.array([policy_round] * len(members))
        generation.non_tensor_batch['retail_validate'] = np.array([False] * len(members))
        generation.meta_info.update(global_steps=policy_round, validate=False)
        output = self.async_rollout_manager.generate_sequences(generation)
        paths = [str(p) for p in output.non_tensor_batch['retail_result_path']]
        return [json.loads(Path(p).read_text()) for p in paths], paths

    def fit(self):
        if self.use_critic:
            raise ValueError('A GRPO run must not allocate Critic workers')
        from ecom_rl.base_sft_grpo.grpo.config import assert_binding
        from ecom_rl.base_sft_grpo.grpo.health import checkpoint_milestones, should_checkpoint, wait_for_round_resources
        out = Path(self.config.trainer.default_local_dir)
        manifest = json.loads((out / 'run_manifest.json').read_text())
        assert_binding(self.config, manifest)
        g = self.config.grpo
        self.global_steps = 0
        self._load_checkpoint()
        if self.global_steps != 0:
            raise ValueError('Use explicit GRPO verified continuation, not generic auto-resume')
        dataset = RetailDataset(self.config.data.train_files, self.tokenizer, config=self.config.data)
        task_schedule = schedule(len(dataset), self.config.retail.seed,
                                 g.warmup_rounds + g.optimization_rounds, g.tasks_per_round)
        atomic_json(out / 'schedule.json', task_schedule)
        reference_worker = self.actor_rollout_wg if self.ref_in_actor else self.ref_policy_wg
        reference_signature = (reference_worker.frozen_parameter_signature if self.ref_in_actor
                               else reference_worker.parameter_signature)
        initial = {'actor': self.actor_rollout_wg.parameter_signature(),
                   'reference': reference_signature()}
        atomic_json(out / 'initial_signatures.json', initial)
        updates = 0
        start_round = 0
        raw_episodes_total = 0
        refill_episodes_total = 0
        dynamic_episodes_total = 0
        replacement_episodes_total = 0
        batch_sampling = batch_policy(g)
        coverage = new_coverage(dataset.rows, self.config.retail.seed) if batch_sampling.enabled else None
        segment = None
        if manifest.get('resume'):
            resume = manifest['resume']
            segment = resume.get('segment')
            checkpoint = Path(resume['checkpoint'])
            parent = Path(resume['parent_run'])
            restored = self.actor_rollout_wg.restore_verified(str(checkpoint / 'actor'))
            if not restored or not all(r['status'] == 'PASS' for r in restored):
                raise ValueError('Resume verification failed')
            self.train_dataloader.load_state_dict(torch.load(checkpoint / 'data.pt', weights_only=False))
            original = json.loads((parent / 'initial_signatures.json').read_text())
            if [r['sha256'] for r in initial['reference']] != [r['sha256'] for r in original['reference']]:
                raise ValueError('Resumed Reference differs from original frozen SFT reference')
            start_round = int(resume['next_round'])
            updates = int(resume['actor_updates'])
            restored_state = json.loads((checkpoint / 'grpo_state.json').read_text())
            raw_episodes_total = int(restored_state.get('raw_episodes_total', start_round * 32))
            refill_episodes_total = int(restored_state.get('refill_episodes_total', 0))
            dynamic_episodes_total = int(restored_state.get('dynamic_episodes_total', 0))
            replacement_episodes_total = int(restored_state.get('replacement_episodes_total', 0))
            if batch_sampling.enabled:
                coverage = validate_coverage(restored_state['coverage_state'], dataset.rows,
                                             self.config.retail.seed, start_round)
            self.global_steps = start_round
            atomic_json(out / 'initial_signatures.json', original)
            initial = original
            atomic_json(out / 'resume_restore.json', dict(status='PASS',
                parent_checkpoint=str(checkpoint), completed_rounds=start_round,
                actor_updates=updates, rank_checks=restored,
                external_simulator_bitwise_replay_claimed=False))
            atomic_json(out / 'status.json', dict(status='RESUMED_COLLECTING',
                next_round=start_round + 1, actor_updates_total=updates))
        stop_round = segment['stop_after_round'] if segment else len(task_schedule)
        milestones = checkpoint_milestones(stop_round, g.warmup_rounds, g.get('checkpoint_interval'))
        for round_index, tasks in enumerate(task_schedule[:stop_round]):
            if round_index < start_round:
                continue
            started = time.monotonic()
            self.global_steps = round_index + 1
            assert_binding(self.config, manifest)
            if g.guard_round_resources:
                wait_for_round_resources(out, 'COLLECTING', self.global_steps, updates,
                    lambda: assert_binding(self.config, manifest), timeout=g.checkpoint_wait_seconds)
            members = group_members(dataset.rows, tasks, seed=self.config.retail.seed,
                                    policy_round=self.global_steps, group_size=g.group_size)
            refill = refill_policy(g)
            dynamic = dynamic_policy(g)
            sampling_name = 'valid-member-refill-dynamic-v1' if dynamic.enabled else refill.name
            audit = None
            if refill.enabled:
                def before_wave(wave):
                    assert_binding(self.config, manifest)
                    if wave and g.guard_round_resources:
                        wait_for_round_resources(out, 'COLLECTING_REFILL', self.global_steps, updates,
                            lambda: assert_binding(self.config, manifest), timeout=g.checkpoint_wait_seconds)
                audit_path = out / ('batch_sampling' if batch_sampling.enabled else
                                   'dynamic_sampling' if dynamic.enabled else 'member_refill') / f'{self.global_steps:06d}.json'
                if batch_sampling.enabled:
                    sampling_name = POLICY
                    opening_tasks = (segment['opening_task_ids']
                                     if segment and self.global_steps == segment['opening_round'] else ())
                    members, results, paths, audit, coverage = collect_batch(
                        dataset.rows, state=coverage, policy=batch_sampling, dynamic=dynamic,
                        refill=refill, group_size=g.group_size, seed=self.config.retail.seed,
                        policy_round=self.global_steps,
                        generate=lambda batch: self.generate_members(dataset, batch, self.global_steps),
                        write=lambda journal: atomic_json(audit_path, journal), before_wave=before_wave,
                        opening_tasks=opening_tasks)
                else:
                    collector = collect_dynamic_groups if dynamic.enabled else collect_with_refill
                    policies = dict(policy=dynamic, refill=refill) if dynamic.enabled else dict(policy=refill)
                    members, results, paths, audit = collector(
                        members, **policies, group_size=g.group_size, pool_size=len(dataset),
                        seed=self.config.retail.seed, policy_round=self.global_steps,
                        generate=lambda batch: self.generate_members(dataset, batch, self.global_steps),
                        write=lambda journal: atomic_json(audit_path, journal), before_wave=before_wave)
            else:
                results, paths = self.generate_members(dataset, members, self.global_steps)
            group_filter = mixed_group_indices if dynamic.enabled else complete_groups
            indices, ledger = group_filter(results, members, g.group_size)
            available_episodes = len(indices)
            if batch_sampling.enabled:
                ready = (len(indices) == batch_sampling.target_groups * g.group_size
                         and len({members[i]['task_index'] for i in indices}) == batch_sampling.target_groups)
                if ready != audit['ready_for_update']:
                    raise ValueError('Batch admission drift before Actor update')
                if not ready:
                    indices = []
            atomic_json(out / 'groups' / f'{self.global_steps:06d}.json',
                        dict(members=members, groups=ledger,
                             result_paths=paths,
                             result_hashes=[digest(r) for r in results],
                             sampling_policy=sampling_name,
                             batch_admitted=bool(indices), available_mixed_episodes=available_episodes,
                             member_refill_audit=str(audit_path) if audit else None))
            raw_episodes = audit['raw_episodes'] if audit else len(members)
            refill_episodes = audit['refill_episodes'] if audit else 0
            dynamic_episodes = audit.get('dynamic_resample_episodes', 0) if audit else 0
            replacement_episodes = audit.get('replacement_task_episodes', 0) if audit else 0
            raw_episodes_total += raw_episodes
            refill_episodes_total += refill_episodes
            dynamic_episodes_total += dynamic_episodes
            replacement_episodes_total += replacement_episodes
            metrics = {'round': self.global_steps, 'raw_episodes': raw_episodes,
                       'raw_episodes_total': raw_episodes_total,
                       'initial_raw_episodes': audit['initial_raw_episodes'] if audit else len(members),
                       'replacement_task_episodes': replacement_episodes,
                       'replacement_episodes_total': replacement_episodes_total,
                       'available_mixed_episodes': available_episodes,
                       'batch_ready': bool(indices),
                       'batch_stop_reason': audit.get('stop_reason') if audit else None,
                       'refill_episodes': refill_episodes,
                       'refill_unresolved_slots': len(audit['unresolved_slots']) if audit else 0,
                       'refill_exhausted_groups': len(audit['exhausted_groups']) if audit else 0,
                       'refill_recovered_groups': len(audit['recovered_groups']) if audit else 0,
                       'dynamic_resample_episodes': dynamic_episodes,
                       'dynamic_extra_blocks': audit.get('dynamic_extra_blocks', 0) if audit else 0,
                       'filtered_uniform_blocks': audit.get('filtered_uniform_blocks', 0) if audit else 0,
                       'dynamic_exhausted_groups': len(audit.get('dynamic_exhausted_groups', [])) if audit else 0,
                       'sampling_policy': sampling_name,
                       'accepted_episodes': len(indices), 'complete_groups': len(indices) // g.group_size,
                       'actor_updated': False, 'actor_updates_total': updates}
            if indices and round_index >= g.warmup_rounds:
                if g.guard_round_resources:
                    wait_for_round_resources(out, 'UPDATING', self.global_steps, updates,
                        lambda: assert_binding(self.config, manifest), timeout=g.checkpoint_wait_seconds)
                kept = [official_training_view(results[i]) for i in indices]
                scores = [r['grpo_score'] for r in kept]
                ids = [members[i]['group_id'] for i in indices]
                adv, diagnostics = relative_advantages(scores, ids, g.group_size)
                if dynamic.enabled and not all(d['nonzero_variance'] for d in diagnostics):
                    raise ValueError('Dynamic sampling admitted a zero-variance group')
                world = int(self.config.trainer.n_gpus_per_node)
                batch, stats = decision_batch(kept, self.tokenizer.pad_token_id, world)
                batch = broadcast_advantages(batch, adv)
                if g.get('balance_decisions_across_ranks', False):
                    batch = balance_decision_batch(batch, world)
                seq_lengths = batch.batch['attention_mask'].sum(-1).tolist()
                batch.meta_info.update(multi_turn=True,
                    grpo_global_actor_tokens=int(batch.batch['response_mask'].sum()),
                    global_token_num=seq_lengths,
                    temperature=float(self.config.actor_rollout_ref.rollout.temperature))
                if g.get('actor_packed_max_tokens'):
                    batch.meta_info['packed_micro_batch_sizes'] = plan_packed_micro_batches(
                        seq_lengths, world, int(g.actor_packed_max_tokens))
                if g.get('ref_packed_max_tokens'):
                    batch.meta_info['packed_ref_micro_batch_sizes'] = plan_packed_micro_batches(
                        seq_lengths, world, int(g.ref_packed_max_tokens))
                skip_old = (bool(g.get('skip_redundant_old_log_prob', False))
                            and int(self.config.actor_rollout_ref.actor.ppo_epochs) == 1)
                if not skip_old:
                    old = self.actor_rollout_wg.compute_log_prob(batch)
                    old.batch.pop('entropys', None)
                    batch = batch.union(old)
                batch = batch.union(reference_worker.compute_ref_log_prob(batch))
                check_keys = ['ref_log_prob', 'advantages'] + ([] if skip_old else ['old_log_probs'])
                if not all(torch.isfinite(batch.batch[k]).all() for k in check_keys):
                    raise ValueError('Nonfinite GRPO input')
                metrics.update(reduce_metrics(self.actor_rollout_wg.update_actor(batch).meta_info['metrics']))
                updates += 1
                if batch_sampling.enabled:
                    record_update(coverage, [members[i] for i in indices], batch_sampling, self.global_steps)
                metrics.update(actor_updated=True, actor_updates_total=updates,
                               reward_mean=sum(scores) / len(scores),
                               nonzero_variance_groups=sum(d['nonzero_variance'] for d in diagnostics),
                               active_decisions=stats['active_decisions'],
                               active_actor_tokens=batch.meta_info['grpo_global_actor_tokens'])
                atomic_json(out / 'advantages' / f'{self.global_steps:06d}.json',
                            dict(scores=scores, group_ids=ids, advantages=adv, diagnostics=diagnostics))
            if batch_sampling.enabled:
                validate_coverage(coverage, dataset.rows, self.config.retail.seed, self.global_steps)
                metrics.update({'coverage_' + k: v for k, v in coverage_summary(coverage).items()})
                atomic_json(out / 'coverage' / f'{self.global_steps:06d}.json', coverage)
                atomic_json(out / 'coverage_state.json', coverage)
            metrics['seconds'] = time.monotonic() - started
            if any(not math.isfinite(v) for v in metrics.values() if isinstance(v, (int, float))):
                raise ValueError('Nonfinite round metric')
            atomic_json(out / 'metrics' / f'{self.global_steps:06d}.json', metrics)
            atomic_json(out / 'status.json', dict(status='RUNNING', **metrics))
            first_update = bool(metrics['actor_updated'] and updates == 1)
            if should_checkpoint(metrics['actor_updated'], g.checkpoint_every_update,
                    first_update, self.global_steps, milestones):
                from ecom_rl.base_sft_grpo.grpo.checkpoint_wait import save_with_resource_wait
                save_with_resource_wait(self._save_checkpoint, out, self.global_steps,
                    metrics, lambda: assert_binding(self.config, manifest),
                    timeout=g.checkpoint_wait_seconds)
                folder = out / f'global_step_{self.global_steps}'
                if self.ref_in_actor:
                    from safetensors import safe_open
                    adapter = folder / 'actor' / 'lora_adapter'
                    if not (adapter / 'adapter_config.json').is_file():
                        raise ValueError('Saved GRPO checkpoint is missing its LoRA adapter config')
                    with safe_open(adapter / 'adapter_model.safetensors', framework='pt', device='cpu') as tensors:
                        if not tensors.keys():
                            raise ValueError('Saved GRPO checkpoint contains an empty LoRA adapter')
                atomic_json(folder / 'grpo_state.json', dict(
                    next_round=self.global_steps, actor_updates=updates,
                    raw_episodes_total=raw_episodes_total, refill_episodes_total=refill_episodes_total,
                    dynamic_episodes_total=dynamic_episodes_total, sampling_policy=sampling_name,
                    replacement_episodes_total=replacement_episodes_total, coverage_state=coverage,
                    schedule=task_schedule, seed=self.config.retail.seed,
                    arm=g.arm, source_hashes=manifest['source_hashes']))
                # This marker follows all Actor save RPCs and schedule state.
                atomic_json(folder / 'grpo_complete.json', dict(status='COMPLETE', round=self.global_steps))
                if first_update:
                    before = self.actor_rollout_wg.parameter_signature()
                    self.actor_rollout_wg.load_checkpoint(str(folder / 'actor'), del_local_after_load=False)
                    after = self.actor_rollout_wg.parameter_signature()
                    if [v['sha256'] for v in before] != [v['sha256'] for v in after]:
                        raise ValueError('First GRPO Actor checkpoint restore changed parameters')
                    atomic_json(out / 'first_update_restore.json', dict(status='PASS',
                                round=self.global_steps, parameters_exact=True,
                                optimizer_rng_exact_comparison=False))
        final = {'actor': self.actor_rollout_wg.parameter_signature(),
                 'reference': reference_signature()}
        atomic_json(out / 'final_signatures.json', final)
        def hashes(values):
            return [v['sha256'] for v in values]
        checks = dict(actor_changed=hashes(initial['actor']) != hashes(final['actor']),
                      reference_unchanged=hashes(initial['reference']) == hashes(final['reference']))
        if not all(checks.values()) or updates == 0:
            raise ValueError('No verified Actor update or frozen Reference drift')
        if segment:
            checkpoint = out / f'global_step_{stop_round}'
            if not (checkpoint / 'grpo_complete.json').is_file():
                raise ValueError('Segment end checkpoint was not saved')
            atomic_json(out / 'status.json', dict(status='PAUSED_BY_USER', stop_reason='SEGMENT_COMPLETE',
                        completed_round=stop_round, next_round=stop_round + 1, actor_updates_total=updates,
                        last_complete_checkpoint=str(checkpoint), saved_actor_updates=updates,
                        segment=segment, parameter_checks=checks))
            return
        atomic_json(out / 'status.json', dict(status='TRAINING_COMPLETE_EVALUATION_PENDING',
                    actor_updates=updates, raw_episodes=raw_episodes_total,
                    refill_episodes=refill_episodes_total,
                    dynamic_resample_episodes=dynamic_episodes_total,
                    replacement_task_episodes=replacement_episodes_total,
                    coverage=coverage_summary(coverage) if coverage is not None else None,
                    sampling_policy=sampling_name, parameter_checks=checks,
                    formal_training=manifest.get('formal_training', False)))
