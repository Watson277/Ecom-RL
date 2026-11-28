from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4
import json

from tau2.data_model.simulation import SimulationRun
from tau2.domains.retail.environment import get_environment
from tau2.orchestrator.orchestrator import Orchestrator

from ecom_rl.common.tau.agent_adapter import TauRetailAgentAdapter
from ecom_rl.common.tau.evaluator_adapter import score_native, validate_criteria
from ecom_rl.common.io import digest_json, write_json


@dataclass
class Episode:
    environment: object
    orchestrator: Orchestrator
    snapshot_hash: str


def fresh_episode(task, backend, user, *, seed=42, max_steps=64, timeout=60):
    validate_criteria(task)
    env = get_environment()  # load a new DB, never reuse a shared mutable instance
    snapshot = env.get_db_hash()
    adapter = TauRetailAgentAdapter(env.get_tools(), env.get_policy(), backend)
    orchestrator = Orchestrator(
        domain="retail", agent=adapter, user=user, environment=env,
        task=task.model_copy(deep=True), seed=seed, max_steps=max_steps,
        max_errors=3, validate_communication=True, timeout=timeout,
    )
    # Official run() initializes initial data/actions/history exactly once.
    return Episode(env, orchestrator, snapshot)


def replay_native(task, simulation):
    env = get_environment()
    initial = task.initial_state
    env.set_state(
        initialization_data=deepcopy(initial.initialization_data) if initial else None,
        initialization_actions=deepcopy(initial.initialization_actions) if initial else None,
        message_history=deepcopy(simulation.get_messages()), strict=True,
    )
    return env


def run_episode(task, backend, user, *, seed=42, max_steps=64, timeout=60):
    episode = fresh_episode(task, backend, user, seed=seed, max_steps=max_steps, timeout=timeout)
    simulation = episode.orchestrator.run()
    simulation.policy = episode.environment.get_policy()
    simulation.reward_info = score_native(task, simulation)
    replayed = replay_native(task, simulation)
    reward_again = score_native(task, simulation)
    final_hash = episode.environment.get_db_hash()
    if replayed.get_db_hash() != final_hash:
        raise ValueError("Live and replayed DB hashes differ")
    if reward_again.model_dump() != simulation.reward_info.model_dump():
        raise ValueError("Live and replayed official rewards differ")
    return simulation, {
        "task_id": task.id,
        "reward": simulation.reward_info.reward,
        "termination_reason": simulation.termination_reason.value,
        "messages": len(simulation.get_messages()),
        "seed": seed,
        "max_steps": max_steps,
        "timeout_seconds": timeout,
        "snapshot_db_hash": episode.snapshot_hash,
        "final_db_hash": final_hash,
        "replay_db_hash": replayed.get_db_hash(),
        "official_reward_equal": True,
    }


def save_episode(output, task, simulation, checks, manifest, *, split="official_train_work", metadata=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    record = {
        "format_version": 1, "domain": "retail", "split": split,
        "task_hash": digest_json(task.model_dump(mode="json")),
        "version_manifest_hash": digest_json(manifest),
        "checks": checks, "simulation": simulation.model_dump(mode="json"),
        "metadata": metadata or {},
    }
    path = output / f"task-{task.id}-{uuid4().hex[:8]}.json"
    write_json(path, record)
    return path


def replay_record(path, task, manifest):
    record = json.loads(Path(path).read_text())
    if record["task_hash"] != digest_json(task.model_dump(mode="json")):
        raise ValueError("Task drift in saved episode")
    if record["version_manifest_hash"] != digest_json(manifest):
        raise ValueError("Manifest drift in saved episode")
    simulation = SimulationRun.model_validate(record["simulation"])
    env = replay_native(task, simulation)
    if env.get_db_hash() != record["checks"]["final_db_hash"]:
        raise ValueError("Persisted trajectory replay DB mismatch")
    reward = score_native(task, simulation)
    if reward.model_dump() != simulation.reward_info.model_dump():
        raise ValueError("Persisted trajectory replay reward mismatch")
    return {"task_id": task.id, "reward": reward.reward, "db_hash": env.get_db_hash(), "replay_ok": True}
