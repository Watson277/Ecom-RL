"""Async multi-turn AgentLoop for Method 1 (Qwen3-4B-Base GRPO) on official Retail tasks."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import threading
from pathlib import Path
import time
from uuid import uuid4

from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput, AgentLoopMetrics
from tau2.data_model.tasks import Task
from ecom_rl.common.protocol import ProtocolError
from ecom_rl.base_sft_grpo.sft.student import parse_qwen
from ecom_rl.common.io import atomic_json, digest_json
from ecom_rl.base_sft_grpo.grpo.tokens import TokenStream
from ecom_rl.base_sft_grpo.grpo.episode import collect_episode
from ecom_rl.common.splits import TRAIN74_SPLIT, validate_task


_EXEC_LOCK = threading.Lock()
_EPISODE_EXECUTORS = {}


def _get_episode_executor(max_workers: int) -> ThreadPoolExecutor:
    with _EXEC_LOCK:
        ex = _EPISODE_EXECUTORS.get(max_workers)
        if ex is None:
            ex = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix='retail-ep')
            _EPISODE_EXECUTORS[max_workers] = ex
        return ex


class OfficialRetailAgentLoop(AgentLoopBase):
    async def run(self, sampling_params, **kwargs):
        root = Path(self.config.retail.root)
        task = Task.model_validate(json.loads(kwargs['official_task_json']))
        split = kwargs['official_split']
        validate_task(root, task, split)
        validate = bool(kwargs.get('retail_validate', False))
        train_split = TRAIN74_SPLIT if self.config.retail.get('task_pool') == TRAIN74_SPLIT else 'official_train'
        if split != ('official_dev' if validate else train_split) or (validate and train_split == TRAIN74_SPLIT):
            raise ValueError('Train/dev transport leakage')
        settings = json.loads((root/self.config.retail.official_settings).read_text())
        run_id = uuid4().hex
        folder = Path(self.config.trainer.default_local_dir)/'trajectories'/run_id
        folder.mkdir(parents=True, exist_ok=False)
        max_gen_tokens = self.config.retail.get('max_generated_tokens')
        stream = TokenStream(self.tokenizer, self.config.data.max_prompt_length, self.config.data.max_response_length,
                             self.config.retail.get('teacher_system_prompt'), max_generated_tokens=max_gen_tokens)
        protocol_failure = False
        calls = []
        event_loop = asyncio.get_running_loop()
        end = self.tokenizer.convert_tokens_to_ids('<|im_end|>')
        # Same task-specific validation seeds across all checkpoints and arms.
        seed = int(self.config.retail.seed)+int(kwargs['index'])
        if not validate:
            seed += int(kwargs.get('policy_step', 0))*1000003

        def backend(request):
            nonlocal protocol_failure
            stream.context(request)
            context = self.tokenizer.apply_chat_template(
                stream.messages(request),
                tools=list(request.tools), tokenize=True, add_generation_prompt=True, enable_thinking=False)
            budgets = [int(self.config.retail.decision_tokens), stream.response_limit-len(stream.response_ids),
                       int(self.config.actor_rollout_ref.rollout.max_model_len)-len(context)]
            if max_gen_tokens is not None:
                budgets.append(int(max_gen_tokens) - sum(stream.mask))
            remaining = min(budgets)
            if remaining <= 0:
                raise ProtocolError('Declared student context/response budget exhausted')
            params = dict(sampling_params, top_p=1.0, top_k=-1, seed=seed+len(stream.segments),
                          stop_token_ids=[end], ignore_eos=False, logprobs=True, max_tokens=remaining)
            future = asyncio.run_coroutine_threadsafe(self.server_manager.generate(
                run_id, prompt_ids=context, sampling_params=params), event_loop)
            try:
                output = future.result(timeout=1800)
            except Exception:
                future.cancel()
                raise
            ids = list(output.token_ids)
            if not ids:
                protocol_failure = True
                raise ProtocolError('Empty student completion')
            stream.append(ids)
            calls.append({'prompt_sha256':digest_json(context), 'prompt_ids':context,
                          'generated_ids':ids, 'log_probs':output.log_probs})
            if ids[-1] != end:
                protocol_failure = True
                raise ProtocolError('Generation truncated before end-of-turn')
            try:
                return parse_qwen(self.tokenizer.decode(ids[:-1], skip_special_tokens=False), list(request.tools))
            except ProtocolError:
                protocol_failure = True
                raise

        started = time.monotonic()
        api_conc = self.config.retail.get('max_concurrent_api_per_worker')
        ep_conc = self.config.retail.get('max_concurrent_episodes_per_worker')
        if api_conc is not None:
            executor = _get_episode_executor(int(ep_conc or 16))
            result = await event_loop.run_in_executor(
                executor,
                lambda: collect_episode(
                    root, task, backend, stream, calls, settings, folder,
                    seed=seed, mode=self.config.retail.reward_mode, split=split,
                    validate=validate, api_concurrency=int(api_conc),
                ),
            )
        else:
            result = await asyncio.to_thread(collect_episode, root, task, backend, stream, calls, settings, folder,
                seed=seed, mode=self.config.retail.reward_mode, split=split, validate=validate)
        if self.config.retail.get('teacher_system_prompt') is not None:
            result['student_protocol_failure'] = protocol_failure
            if (self.config.retail.get('score_protocol_failures_zero', False)
                    and result['status'] == 'MODEL_ERROR' and protocol_failure and stream.segments):
                zeros = [0.] * len(stream.mask)
                result['accepted'] = True
                result['reason'] = 'PROTOCOL_FAILURE_SCORED_ZERO'
                result['protocol_failure_scored'] = True
                result['reward'] = {
                    'candidate_eligible': True, 'reward_mode': 'official_terminal',
                    'official_reward': 0.0, 'terminal_reward': 0.0,
                    'candidate_rewards': zeros, 'candidate_episode_return': 0.0,
                    'terminal_policy_override_used': False, 'protocol_failure_scored': True,
                }
            atomic_json(folder/'result.json', result)
        return AgentLoopOutput(prompt_ids=stream.prompt_ids, response_ids=stream.response_ids,
            response_mask=stream.mask, num_turns=len(stream.segments), reward_score=0.,
            metrics=AgentLoopMetrics(generate_sequences=time.monotonic()-started),
            extra_fields={'retail_result_path':str(folder/'result.json'),
                          'retail_status':{k:result[k] for k in ['accepted','reason','family','case','task_id','status']}})
