"""Multi-turn verl AgentLoop wrapping the official tau2-bench Retail environment and Zhipu UserSimulator."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import time
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4

from loguru import logger as loguru_logger

from tau2.agent.llm_agent import AGENT_INSTRUCTION, SYSTEM_PROMPT
from tau2.data_model.message import (
    AssistantMessage,
    Message,
    MultiToolMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
try:
    from tau2.data_model.semantic_communication import CommunicateScorer, CommunicateScoring
except ImportError:  # Older pinned tau2-bench versions default to substring communication scoring
    CommunicateScorer = None
    CommunicateScoring = None
from tau2.data_model.simulation import SimulationRun, TerminationReason
from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation
from tau2.orchestrator.orchestrator import DEFAULT_FIRST_AGENT_MESSAGE
from tau2.registry import registry
from tau2.run import load_tasks
from tau2.user.user_simulator import UserSimulator

from verl.experimental.agent_loop.agent_loop import (
    AgentLoopBase,
    AgentLoopMetrics,
    AgentLoopOutput,
    register,
)
from verl.experimental.agent_loop.tool_parser import ToolParser
from verl.utils.profiler import simple_timer

from ecom_rl.instruct_grpo.reward_shaping import RewardShapingConfig, compute_verifiable_reward

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


def _safe_json_loads(raw: str) -> dict[str, Any]:
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
        return {}
    except Exception:
        return {}


@register("tau2_retail_agent")
class Tau2RetailAgentLoop(AgentLoopBase):
    """Official tau2-bench Retail multi-turn environment loop for verl GRPO."""

    _class_initialized = False

    @classmethod
    def init_class(cls, config, tokenizer, processor, **kwargs):
        if cls._class_initialized:
            return
        cls._class_initialized = True
        try:
            loguru_logger.remove()
            loguru_logger.add(sys.stderr, level="WARNING")
        except Exception:
            pass
        try:
            import litellm
            dummy_cost = {
                "max_tokens": 8192,
                "max_input_tokens": 131072,
                "max_output_tokens": 8192,
                "input_cost_per_token": 0.0,
                "output_cost_per_token": 0.0,
                "litellm_provider": "openai",
                "mode": "chat",
            }
            for k in ("glm-5.3-flash", "openai/glm-5.3-flash"):
                litellm.model_cost.setdefault(k, dummy_cost)
        except Exception:
            pass
        cls.tokenizer = tokenizer
        cls.processor = processor
        cls.prompt_length = int(config.actor_rollout_ref.rollout.prompt_length)
        cls.response_length = int(config.actor_rollout_ref.rollout.response_length)

        cls.max_steps = int(kwargs.get("max_steps", 36))
        cls.max_tool_errors = int(kwargs.get("max_tool_errors", 8))
        cls.max_user_sim_concurrency = int(kwargs.get("max_user_sim_concurrency", 3))
        cls.max_api_retries = int(kwargs.get("max_api_retries", 4))
        cls.user_llm = kwargs.get("user_llm", os.environ.get("USER_SIM_MODEL", "openai/glm-5.3-flash"))
        cls.user_api_base = kwargs.get(
            "user_api_base",
            os.environ.get("ZHIPU_API_BASE", "https://open.bigmodel.cn/api/paas/v4"),
        )
        cls.user_api_key = kwargs.get("user_api_key", os.environ.get("ZHIPU_API_KEY", ""))
        cls.user_temperature = float(kwargs.get("user_temperature", 0.0))
        cls.user_max_tokens = int(kwargs.get("user_max_tokens", 2048))
        cls.user_timeout = int(kwargs.get("user_timeout", 45))

        # Anti-collapse verifiable reward shaping (disabled by default for Run 1 backward-compatibility)
        cls.reward_shaping = bool(kwargs.get("reward_shaping", False))
        cls.action_recall_weight = float(kwargs.get("action_recall_weight", 0.25))
        cls.tool_error_penalty = float(kwargs.get("tool_error_penalty", 0.04))
        cls.success_error_penalty = float(kwargs.get("success_error_penalty", 0.02))
        cls.lazy_transfer_penalty = float(kwargs.get("lazy_transfer_penalty", 0.15))

        cls.trace_log_path = Path(
            kwargs.get(
                "trace_log_path",
                os.path.join(
                    os.environ.get("ECOM_RL_ROOT", "."),
                    "logs",
                    "rollout_traces.jsonl",
                ),
            )
        )
        cls.trace_log_path.parent.mkdir(parents=True, exist_ok=True)

        # Prefix token length for Qwen3 delta chat-template encoding
        cls.system_prompt_prefix = tokenizer.apply_chat_template(
            [{}], add_generation_prompt=False, tokenize=True
        )
        cls.newline_token_ids = tokenizer.encode("\n", add_special_tokens=False)
        cls.tool_parser = ToolParser.get_tool_parser("hermes", tokenizer)

        # Load official Retail tasks, policy, and tool schemas once per Ray worker
        env = registry.get_env_constructor("retail")()
        cls.domain_policy = env.get_policy()
        cls.agent_system_prompt = SYSTEM_PROMPT.format(
            domain_policy=cls.domain_policy,
            agent_instruction=AGENT_INSTRUCTION,
        )
        cls.tool_schemas = [tool.openai_schema for tool in env.get_tools()]
        all_tasks = load_tasks(task_set_name="retail")
        cls.task_map = {str(t.id): t for t in all_tasks}

        # Per-worker semaphore (created lazily per event loop)
        cls._semaphores: dict[int, asyncio.Semaphore] = {}

    @classmethod
    def _get_semaphore(cls) -> asyncio.Semaphore:
        loop_id = id(asyncio.get_running_loop())
        if loop_id not in cls._semaphores:
            cls._semaphores[loop_id] = asyncio.Semaphore(cls.max_user_sim_concurrency)
        return cls._semaphores[loop_id]

    def _encode_delta(
        self,
        messages: list[dict[str, Any]],
        add_generation_prompt: bool = True,
        prepend_newline: bool = True,
    ) -> list[int]:
        ids = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=add_generation_prompt,
            tokenize=True,
        )
        delta = list(ids[len(self.system_prompt_prefix) :])
        if prepend_newline and self.newline_token_ids:
            return list(self.newline_token_ids) + delta
        return delta

    async def _call_user_sim(self, user_sim: UserSimulator, agent_msg: AssistantMessage, user_state: Any):
        sem = self._get_semaphore()
        last_err: Optional[Exception] = None
        for attempt in range(self.max_api_retries):
            try:
                async with sem:
                    return await self.loop.run_in_executor(
                        None, lambda: user_sim.generate_next_message(agent_msg, user_state)
                    )
            except Exception as e:
                last_err = e
                wait_s = min(2.0 * (attempt + 1), 8.0)
                logger.warning(f"UserSimulator retry {attempt + 1}/{self.max_api_retries} after error: {e}")
                await asyncio.sleep(wait_s)
        raise RuntimeError(f"UserSimulator failed after {self.max_api_retries} retries: {last_err}")

    async def _evaluate_episode(
        self,
        task_id: str,
        task: Any,
        trajectory: list[Message],
        termination_reason: TerminationReason,
        start_time: str,
        duration: float,
    ) -> tuple[float, dict[str, Any]]:
        sim_run = SimulationRun(
            id=uuid4().hex,
            task_id=task_id,
            timestamp=start_time,
            start_time=start_time,
            end_time=datetime.now(timezone.utc).isoformat(),
            duration=duration,
            termination_reason=termination_reason,
            messages=trajectory,
            trial=0,
        )
        sem = self._get_semaphore()
        last_err: Optional[Exception] = None
        for attempt in range(self.max_api_retries):
            try:
                async with sem:
                    eval_kwargs = dict(
                        simulation=sim_run,
                        task=task,
                        evaluation_type=EvaluationType.ALL,
                        solo_mode=False,
                        domain="retail",
                    )
                    if CommunicateScoring is not None and CommunicateScorer is not None:
                        eval_kwargs["communicate_scoring"] = CommunicateScoring(scorer=CommunicateScorer.SUBSTRING)
                    reward_info = await self.loop.run_in_executor(
                        None,
                        lambda: evaluate_simulation(**eval_kwargs),
                    )
                db_match = float(bool((reward_info.db_check and reward_info.db_check.db_match)))
                nl_checks = reward_info.nl_assertions or []
                nl_pass = float(all(c.met for c in nl_checks)) if nl_checks else 1.0
                action_checks = reward_info.action_checks or []
                if action_checks:
                    action_recall = sum(1 for c in action_checks if c.action_match) / len(action_checks)
                else:
                    action_recall = db_match
                golden_actions = (task.evaluation_criteria.actions if task.evaluation_criteria else None) or []
                golden_has_transfer = any(getattr(a, "name", "") == "transfer_to_human_agents" for a in golden_actions)
                agent_called_transfer = any(
                    getattr(tc, "name", "") == "transfer_to_human_agents"
                    for m in trajectory
                    if isinstance(m, AssistantMessage)
                    for tc in (m.tool_calls or [])
                )
                lazy_transfer = float((not golden_has_transfer) and agent_called_transfer)
                return float(reward_info.reward), {
                    "db_match": db_match,
                    "nl_pass": nl_pass,
                    "raw_reward": float(reward_info.reward),
                    "action_recall": float(action_recall),
                    "lazy_transfer": lazy_transfer,
                    "eval_error": 0.0,
                }
            except Exception as e:
                last_err = e
                logger.warning(f"evaluate_simulation retry {attempt + 1}/{self.max_api_retries} for task {task_id}: {e}")
                await asyncio.sleep(min(2.0 * (attempt + 1), 8.0))
        logger.error(f"evaluate_simulation failed for task {task_id}: {last_err}")
        return 0.0, {
            "db_match": 0.0,
            "nl_pass": 0.0,
            "raw_reward": 0.0,
            "action_recall": 0.0,
            "lazy_transfer": 0.0,
            "eval_error": 1.0,
        }

    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        t0 = time.time()
        start_iso = datetime.now(timezone.utc).isoformat()
        extra_info = kwargs.get("extra_info") or {}
        task_id = str(extra_info.get("task_id", kwargs.get("reward_model", {}).get("ground_truth", "0")))
        task = self.task_map[task_id]

        # Build isolated in-memory Retail environment for this rollout
        env = registry.get_env_constructor("retail")()
        if task.initial_state is not None:
            if task.initial_state.initialization_data is not None:
                env.set_state(
                    initialization_data=task.initial_state.initialization_data,
                    initialization_actions=task.initial_state.initialization_actions,
                    message_history=task.initial_state.message_history or [],
                )
            elif task.initial_state.initialization_actions is not None:
                env.set_state(
                    initialization_data=None,
                    initialization_actions=task.initial_state.initialization_actions,
                    message_history=task.initial_state.message_history or [],
                )

        user_llm_args = {
            "api_base": self.user_api_base,
            "api_key": self.user_api_key,
            "temperature": self.user_temperature,
            "max_tokens": self.user_max_tokens,
            "timeout": self.user_timeout,
            "extra_body": {"thinking": {"type": "enabled", "effort": "low"}},
        }
        user_sim = UserSimulator(
            instructions=str(task.user_scenario),
            llm=self.user_llm,
            llm_args=user_llm_args,
        )
        user_state = user_sim.get_init_state()

        # Official tau2 opening: Agent sends greeting, UserSimulator responds with opening request
        first_agent_msg = deepcopy(DEFAULT_FIRST_AGENT_MESSAGE)
        trajectory: list[Message] = [first_agent_msg]
        metrics: dict[str, float] = {}
        request_id = uuid4().hex

        try:
            first_user_msg, user_state = await self._call_user_sim(user_sim, first_agent_msg, user_state)
        except Exception as e:
            logger.error(f"[task={task_id}] Initial UserSimulator call failed: {e}")
            eos_id = self.tokenizer.eos_token_id if self.tokenizer.eos_token_id is not None else 0
            fallback_prompt = self.tokenizer.apply_chat_template(
                [{"role": "system", "content": self.agent_system_prompt}, {"role": "user", "content": "Hello"}],
                tools=self.tool_schemas,
                add_generation_prompt=True,
                tokenize=True,
            )[: self.prompt_length]
            return AgentLoopOutput(
                prompt_ids=list(fallback_prompt),
                response_ids=[eos_id],
                response_mask=[0],
                reward_score=0.0,
                num_turns=1,
                metrics=AgentLoopMetrics(),
                extra_fields={
                    "reward_extra_info": {
                        "db_match": 0.0,
                        "nl_pass": 0.0,
                        "raw_reward": 0.0,
                        "action_recall": 0.0,
                        "lazy_transfer": 0.0,
                        "eval_error": 0.0,
                        "api_error": 1.0,
                        "num_tool_errors": 0.0,
                        "user_stop": 0.0,
                    }
                },
            )

        trajectory.append(first_user_msg)

        initial_chat = [
            {"role": "system", "content": self.agent_system_prompt},
            {"role": "assistant", "content": first_agent_msg.content or ""},
            {"role": "user", "content": first_user_msg.content or ""},
        ]
        prompt_ids: list[int] = list(
            await self.loop.run_in_executor(
                None,
                lambda: self.tokenizer.apply_chat_template(
                    initial_chat,
                    tools=self.tool_schemas,
                    add_generation_prompt=True,
                    tokenize=True,
                ),
            )
        )
        if len(prompt_ids) > self.prompt_length:
            prompt_ids = prompt_ids[: self.prompt_length]

        response_ids: list[int] = []
        response_mask: list[int] = []
        termination_reason = TerminationReason.MAX_STEPS
        num_turns = 1
        num_tool_errors = 0
        api_error = False

        # Multi-turn interaction loop
        for step in range(self.max_steps):
            remaining = self.response_length - len(response_ids)
            if remaining <= 16:
                termination_reason = TerminationReason.MAX_STEPS
                break

            turn_sampling = {k: v for k, v in sampling_params.items() if k != "max_tokens"}

            with simple_timer("generate_sequences", metrics):
                gen_out = await self.server_manager.generate(
                    request_id=request_id,
                    prompt_ids=prompt_ids + response_ids,
                    sampling_params=turn_sampling,
                )

            gen_ids = list(gen_out.token_ids)
            if not gen_ids:
                break

            # Cap strictly to response_length
            if len(response_ids) + len(gen_ids) > self.response_length:
                gen_ids = gen_ids[: self.response_length - len(response_ids)]
            response_ids.extend(gen_ids)
            response_mask.extend([1] * len(gen_ids))
            num_turns += 1

            content_text, parsed_calls = await self.tool_parser.extract_tool_calls(gen_ids)

            if parsed_calls:
                tau_tool_calls: list[ToolCall] = []
                for idx_c, fc in enumerate(parsed_calls):
                    args_dict = _safe_json_loads(fc.arguments)
                    tau_tool_calls.append(
                        ToolCall(
                            id=f"call_{step}_{idx_c}",
                            name=fc.name,
                            arguments=args_dict,
                            requestor="assistant",
                        )
                    )
                assistant_msg = AssistantMessage(
                    role="assistant",
                    content=None,
                    tool_calls=tau_tool_calls,
                )
                trajectory.append(assistant_msg)

                tool_chat_deltas: list[dict[str, Any]] = []
                tool_msgs: list[ToolMessage] = []
                with simple_timer("tool_calls", metrics):
                    for tc in tau_tool_calls:
                        try:
                            tool_resp = env.get_response(tc)
                        except Exception as e:
                            tool_resp = ToolMessage(
                                id=tc.id,
                                role="tool",
                                content=f"Error: {e}",
                                requestor="assistant",
                                error=True,
                            )
                        if tool_resp.error or (isinstance(tool_resp.content, str) and "Error:" in tool_resp.content):
                            num_tool_errors += 1
                        tool_msgs.append(tool_resp)
                        tool_chat_deltas.append({"role": "tool", "content": tool_resp.content or ""})

                if len(tool_msgs) == 1:
                    trajectory.append(tool_msgs[0])
                else:
                    trajectory.append(MultiToolMessage(role="tool", tool_messages=tool_msgs))

                if num_tool_errors >= self.max_tool_errors:
                    termination_reason = TerminationReason.TOO_MANY_ERRORS
                    break

                obs_ids = await self.loop.run_in_executor(
                    None, lambda: self._encode_delta(tool_chat_deltas, add_generation_prompt=True)
                )
                if len(response_ids) + len(obs_ids) >= self.response_length:
                    termination_reason = TerminationReason.MAX_STEPS
                    break
                response_ids.extend(obs_ids)
                response_mask.extend([0] * len(obs_ids))
            else:
                clean_text = (content_text or "").replace("<|im_end|>", "").strip()
                if not clean_text:
                    clean_text = "Could you please provide more details so I can assist you?"
                assistant_msg = AssistantMessage(role="assistant", content=clean_text)
                trajectory.append(assistant_msg)

                try:
                    user_msg, user_state = await self._call_user_sim(user_sim, assistant_msg, user_state)
                except Exception as e:
                    logger.error(f"[task={task_id}] UserSimulator failed mid-episode: {e}")
                    api_error = True
                    termination_reason = TerminationReason.TOO_MANY_ERRORS
                    break

                trajectory.append(user_msg)
                num_turns += 1

                if UserSimulator.is_stop(user_msg):
                    termination_reason = TerminationReason.USER_STOP
                    break

                user_delta_ids = await self.loop.run_in_executor(
                    None,
                    lambda: self._encode_delta(
                        [{"role": "user", "content": user_msg.content or ""}],
                        add_generation_prompt=True,
                    ),
                )
                if len(response_ids) + len(user_delta_ids) >= self.response_length:
                    termination_reason = TerminationReason.MAX_STEPS
                    break
                response_ids.extend(user_delta_ids)
                response_mask.extend([0] * len(user_delta_ids))

        # Safety guarantee: verl requires response_ids length >= 1
        if not response_ids:
            eos_id = self.tokenizer.eos_token_id if self.tokenizer.eos_token_id is not None else 0
            response_ids = [eos_id]
            response_mask = [0]

        duration = time.time() - t0
        if api_error:
            # Zero out mask so corrupted API-error rollout does not inject noisy gradients
            response_mask = [0] * len(response_ids)
            reward_score = 0.0
            eval_meta = {
                "db_match": 0.0,
                "nl_pass": 0.0,
                "raw_reward": 0.0,
                "action_recall": 0.0,
                "lazy_transfer": 0.0,
                "eval_error": 0.0,
                "api_error": 1.0,
            }
        else:
            raw_reward, eval_meta = await self._evaluate_episode(
                task_id=task_id,
                task=task,
                trajectory=trajectory,
                termination_reason=termination_reason,
                start_time=start_iso,
                duration=duration,
            )
            eval_meta["api_error"] = 0.0
            shaping_cfg = RewardShapingConfig(
                enabled=self.reward_shaping,
                action_recall_weight=self.action_recall_weight,
                tool_error_penalty=self.tool_error_penalty,
                success_error_penalty=self.success_error_penalty,
                lazy_transfer_penalty=self.lazy_transfer_penalty,
            )
            reward_score = compute_verifiable_reward(
                raw_reward,
                action_recall=eval_meta["action_recall"],
                num_tool_errors=num_tool_errors,
                lazy_transfer=eval_meta["lazy_transfer"],
                config=shaping_cfg,
            )

        eval_meta["num_tool_errors"] = float(num_tool_errors)
        eval_meta["user_stop"] = float(termination_reason == TerminationReason.USER_STOP)

        # Lightweight append-only rollout trace for live progress monitoring
        try:
            trace_rec = {
                "ts": round(time.time(), 1),
                "task_id": task_id,
                "reward": round(float(eval_meta["raw_reward"]), 4),
                "shaped_reward": round(float(reward_score), 4),
                "db_match": eval_meta.get("db_match", 0.0),
                "nl_pass": eval_meta.get("nl_pass", 0.0),
                "action_recall": round(float(eval_meta.get("action_recall", 0.0)), 4),
                "lazy_transfer": eval_meta.get("lazy_transfer", 0.0),
                "turns": num_turns,
                "resp_tokens": len(response_ids),
                "tool_errors": num_tool_errors,
                "term": str(termination_reason.value if hasattr(termination_reason, "value") else termination_reason),
                "dur_s": round(duration, 1),
                "api_error": api_error,
            }
            with open(self.trace_log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(trace_rec, ensure_ascii=False) + "\n")
        except Exception:
            pass

        return AgentLoopOutput(
            prompt_ids=prompt_ids,
            response_ids=response_ids,
            response_mask=response_mask,
            reward_score=reward_score,
            num_turns=num_turns,
            metrics=AgentLoopMetrics(**metrics),
            extra_fields={"reward_extra_info": eval_meta},
        )
