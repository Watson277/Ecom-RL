"""Official tau2-bench Retail episode runner with thread-local hook dispatch and API semaphore."""
from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import threading
from unittest.mock import patch

from tau2.agent.base_agent import AgentError
from tau2.domains.retail.environment import get_environment
from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation
from tau2.orchestrator.orchestrator import Orchestrator
from tau2.user.user_simulator import UserSimulator
from tau2.user.user_simulator_base import UserError

from ecom_rl.common.api import BoundedNativeTransport, RequestGate, TeacherClient, TeacherError
from ecom_rl.common.io import atomic_json, digest_json
from ecom_rl.common.protocol import ProtocolError
from ecom_rl.common.splits import TRAIN74_SPLIT, validate_task
from ecom_rl.common.tau.agent_adapter import TauRetailAgentAdapter
from ecom_rl.common.tau.episode import replay_native, save_episode
from ecom_rl.base_sft_grpo.grpo.rewards import admission, official_terminal_rewards

TRANSPORT_LOCK = threading.RLock()
_HOOK_INSTALL_LOCK = threading.Lock()
_HOOKS_INSTALLED = False
_THREAD_LOCAL = threading.local()
_ORIG_USER_GENERATE = None
_ORIG_NL_GENERATE = None
_API_SEM_LOCK = threading.Lock()
_API_SEMAPHORES: dict[int, threading.BoundedSemaphore] = {}


def _get_api_semaphore(limit: int) -> threading.BoundedSemaphore:
    with _API_SEM_LOCK:
        sem = _API_SEMAPHORES.get(limit)
        if sem is None:
            sem = threading.BoundedSemaphore(limit)
            _API_SEMAPHORES[limit] = sem
        return sem


def _install_thread_local_tau2_hooks() -> None:
    global _HOOKS_INSTALLED, _ORIG_USER_GENERATE, _ORIG_NL_GENERATE
    if _HOOKS_INSTALLED:
        return
    with _HOOK_INSTALL_LOCK:
        if _HOOKS_INSTALLED:
            return
        import tau2.evaluator.evaluator_nl_assertions as _nl_mod
        import tau2.user.user_simulator as _us_mod

        _ORIG_USER_GENERATE = _us_mod.generate
        _ORIG_NL_GENERATE = _nl_mod.generate

        def _dispatch_user_generate(*args, **kwargs):
            fn = getattr(_THREAD_LOCAL, "generate_fn", None)
            return fn(*args, **kwargs) if fn is not None else _ORIG_USER_GENERATE(*args, **kwargs)

        def _dispatch_nl_generate(*args, **kwargs):
            fn = getattr(_THREAD_LOCAL, "generate_fn", None)
            return fn(*args, **kwargs) if fn is not None else _ORIG_NL_GENERATE(*args, **kwargs)

        _us_mod.generate = _dispatch_user_generate
        _nl_mod.generate = _dispatch_nl_generate
        _HOOKS_INSTALLED = True


def _episode_transport_context(transport, api_concurrency: int | None):
    @contextmanager
    def _ctx():
        if api_concurrency is None:
            with (
                TRANSPORT_LOCK,
                patch("tau2.user.user_simulator.generate", transport.generate),
                patch("tau2.evaluator.evaluator_nl_assertions.generate", transport.generate),
            ):
                yield
        else:
            _install_thread_local_tau2_hooks()
            sem = _get_api_semaphore(int(api_concurrency))

            def gated_generate(*args, **kwargs):
                with sem:
                    return transport.generate(*args, **kwargs)

            prev = getattr(_THREAD_LOCAL, "generate_fn", None)
            _THREAD_LOCAL.generate_fn = gated_generate
            try:
                yield
            finally:
                _THREAD_LOCAL.generate_fn = prev

    return _ctx()


def collect_episode(
    root,
    task,
    backend,
    stream,
    calls,
    settings,
    directory,
    *,
    seed,
    mode="official_terminal",
    split="official_train",
    validate=False,
    api_concurrency=None,
):
    if mode != "official_terminal":
        raise ValueError(f"Only official_terminal reward mode is supported, got {mode}")
    root, directory = Path(root), Path(directory)
    if split not in ("official_train", "official_dev", TRAIN74_SPLIT):
        raise ValueError("Official test must never enter RL rollout collection")
    if split == TRAIN74_SPLIT and validate:
        raise ValueError("Train74 cannot be used for validation")
    validate_task(root, task, split)
    client = TeacherClient(settings, RequestGate(1))
    transport = BoundedNativeTransport(client, settings, directory / "api")
    transport.expected = task.evaluation_criteria.nl_assertions or []
    env = get_environment()
    user = UserSimulator(
        llm=settings["user_model"],
        instructions=str(task.user_scenario),
        llm_args={"temperature": 0},
    )
    runner = Orchestrator(
        domain="retail",
        agent=TauRetailAgentAdapter(env.get_tools(), env.get_policy(), backend),
        user=user,
        environment=env,
        task=task.model_copy(deep=True),
        seed=seed,
        max_steps=settings["max_steps"],
        max_errors=settings["max_errors"],
        timeout=settings["episode_timeout_seconds"],
        validate_communication=True,
    )
    status, failure, record, reward_info = "COMPLETE", None, None, None
    reward = {"candidate_eligible": False, "exclusion_reason": "TERMINAL_UNKNOWN", "official_reward": None}
    phase = "ROLLOUT"
    try:
        with _episode_transport_context(transport, api_concurrency):
            simulation = runner.run()
            simulation.policy = env.get_policy()
            atomic_json(directory / "simulation.unscored.json", simulation.model_dump(mode="json"))
            phase = "REPLAY"
            final = replay_native(task, simulation)
            if final.get_db_hash() != env.get_db_hash():
                raise ValueError("Official live/replay database mismatch")
            phase = "OFFICIAL_EVALUATION"
            simulation.reward_info = evaluate_simulation(
                simulation=simulation,
                task=task,
                evaluation_type=EvaluationType.ALL,
                solo_mode=False,
                domain="retail",
                strict_replay=True,
            )
            reward_info = simulation.reward_info.model_dump(mode="json")
            native_reward = simulation.reward_info.reward
            atomic_json(directory / "official_reward.json", reward_info)
            phase = "TOKEN_ALIGNMENT"
            if stream.segments:
                reward = official_terminal_rewards(
                    native_reward,
                    stream.mask,
                    stream.segments,
                    replay_verified=True,
                    max_steps=settings["max_steps"],
                )
            else:
                reward = {
                    "candidate_eligible": False,
                    "exclusion_reason": "NO_AGENT_DECISIONS",
                    "official_reward": native_reward,
                }
            reward["native_verifier"] = {
                "official_reward": native_reward,
                "replay_verified": True,
                "final_db_hash": final.get_db_hash(),
                "termination": simulation.termination_reason.value,
            }
            record = save_episode(
                directory / "episodes",
                task,
                simulation,
                {"final_db_hash": final.get_db_hash(), "reward": native_reward},
                json.loads((root / "manifests/tau_version.json").read_text(encoding="utf-8")),
                split=split,
                metadata={"reward_mode": mode, "native_user": "UserSimulator", "api_model": settings["user_model"]},
            )
    except (AgentError, UserError, TeacherError) as exc:
        status = (
            "USER_ERROR"
            if isinstance(exc, UserError)
            else "MODEL_ERROR"
            if isinstance(exc, AgentError) and isinstance(exc.__cause__, ProtocolError)
            else "JUDGE_ERROR"
            if phase == "OFFICIAL_EVALUATION"
            else "INFRA_ERROR"
        )
        failure = type(exc).__name__ + ": " + str(exc)[:500]
        reward = {"candidate_eligible": False, "exclusion_reason": status, "official_reward": None}
    except ValueError as exc:
        if phase != "OFFICIAL_EVALUATION":
            raise
        status, failure = "JUDGE_ERROR", str(exc)[:500]
        reward = {"candidate_eligible": False, "exclusion_reason": status, "official_reward": None}
    finally:
        client.close()
    if status != "COMPLETE":
        atomic_json(
            directory / "partial.json",
            {
                "messages": [m.model_dump(mode="json") for m in runner.get_messages()],
                "status": status,
                "phase": phase,
                "error": failure,
            },
        )
    accepted, reason = admission(reward, episode_status=status)
    detail = {
        "accepted": accepted,
        "reason": reason,
        "family": "official_retail",
        "case": split,
        "task_id": task.id,
        "official_task_sha256": digest_json(task.model_dump(mode="json")),
        "status": status,
        "record": str(record) if record else None,
        "error": failure,
        "phase": phase,
        "seed": seed,
        "reward": reward,
        "official_reward_info": reward_info,
        "segments": stream.segments,
        "response_mask": stream.mask,
        "prompt_ids": stream.prompt_ids,
        "response_ids": stream.response_ids,
        "calls": calls,
    }
    atomic_json(directory / "result.json", detail)
    return detail
