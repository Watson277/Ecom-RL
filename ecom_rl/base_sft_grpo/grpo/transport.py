"""Empty failed episodes remain empty, with all-zero transport attention/loss masks."""
import torch


def refill_worker_chunks(prompts, workers):
    """Split only real retry requests; never pad by dispatching duplicate episodes."""
    if len(prompts) < 1 or workers < 1:
        raise ValueError('Refill dispatch requires nonempty prompts/workers')
    count = min(len(prompts), workers)
    width, extra = divmod(len(prompts), count)
    start = 0
    chunks = []
    for i in range(count):
        end = start + width + int(i < extra)
        chunks.append(prompts[start:end])
        start = end
    return chunks


def generate_refill_sequences(manager, prompts):
    """Pinned manager dispatch adapted for variable retry batches, with same RPCs."""
    import ray
    from verl import DataProto
    chunks = refill_worker_chunks(prompts, len(manager.agent_loop_workers))
    reward_awake = bool(manager.reward_model_manager
                        and manager.config.reward_model.rollout.free_cache_engine)
    manager.wake_up()
    try:
        if reward_awake:
            manager.reward_model_manager.wake_up()
        outputs = ray.get([worker.generate_sequences.remote(chunk)
                           for worker, chunk in zip(manager.agent_loop_workers, chunks)])
        output = DataProto.concat(outputs)
        metrics = [result.meta_info.pop('metrics') for result in outputs]
        output.meta_info = {'timing': manager._performance_metrics(metrics, output), **outputs[0].meta_info}
        return output
    finally:
        if reward_awake:
            manager.reward_model_manager.sleep()
        manager.sleep()


class EmptySafeTokenizer:
    def __init__(self, tokenizer):
        object.__setattr__(self, '_tokenizer', tokenizer)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, '_tokenizer'), name)

    def __setattr__(self, name, value):
        setattr(self._tokenizer, name, value)

    def pad(self, encoded_inputs, **kwargs):
        ids = encoded_inputs.get('input_ids')
        if not isinstance(ids, (list, tuple)) or len(ids):
            return self._tokenizer.pad(encoded_inputs, **kwargs)
        if kwargs.get('return_tensors') != 'pt' or kwargs.get('padding') != 'max_length':
            raise ValueError('Empty GRPO transport requires fixed-size PyTorch padding')
        size = int(kwargs['max_length'])
        if size <= 0:
            raise ValueError('Invalid transport length')
        result = {'input_ids': torch.full((size,), self.pad_token_id, dtype=torch.long)}
        if kwargs.get('return_attention_mask', True):
            result['attention_mask'] = torch.zeros(size, dtype=torch.long)
        return result


def agent_loop_manager_class():
    import ray
    from verl.experimental.agent_loop.agent_loop import AgentLoopWorkerBase
    from ecom_rl.base_sft_grpo.grpo.server import RetailAgentLoopManager

    @ray.remote
    class SafeAgentLoopWorker(AgentLoopWorkerBase):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.tokenizer = EmptySafeTokenizer(self.tokenizer)

    class GRPOAgentLoopManager(RetailAgentLoopManager):
        def __init__(self, *args, **kwargs):
            self.agent_loop_workers_class = SafeAgentLoopWorker
            super().__init__(*args, **kwargs)

        def generate_sequences(self, prompts):
            from ecom_rl.base_sft_grpo.grpo.refill import refill_policy
            if refill_policy(getattr(self.config, 'grpo', {})).enabled:
                return generate_refill_sequences(self, prompts)
            if self.config.actor_rollout_ref.rollout.free_cache_engine:
                return super().generate_sequences(prompts)
            # Retain inference buffers on GPU instead of CPU sleep offload,
            # but still synchronize the current Actor weights on EVERY round.
            self.wake_up()
            try:
                return super().generate_sequences(prompts)
            finally:
                self.sleep()
    return GRPOAgentLoopManager
