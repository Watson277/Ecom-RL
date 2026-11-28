"""Rank-level exact FSDP checkpoint restore verification."""
from __future__ import annotations

from pathlib import Path
import torch

from ecom_rl.base_sft_grpo.grpo.checkpoint import read_state
from ecom_rl.base_sft_grpo.grpo.memory import release_cpu_memory, tensor_chunks


def _state_hash(obj) -> str:
    import hashlib

    h = hashlib.sha256()

    def feed(val):
        if torch.is_tensor(val):
            h.update(str((tuple(val.shape), str(val.dtype))).encode())
            for chunk in tensor_chunks(val):
                h.update(chunk)
        elif isinstance(val, dict):
            for k in sorted(val, key=str):
                h.update(str(k).encode())
                feed(val[k])
        elif isinstance(val, (list, tuple)):
            for item in val:
                feed(item)
        else:
            h.update(repr(val).encode())

    feed(obj)
    return h.hexdigest()


def verify_worker_restore(worker, actor_path: str | Path) -> dict:
    actor_path = Path(actor_path)
    rank = worker.rank
    world = worker.world_size
    model_file = actor_path / f"model_world_size_{world}_rank_{rank}.pt"
    optim_file = actor_path / f"optim_world_size_{world}_rank_{rank}.pt"
    saved_model = read_state(model_file)
    live_model = worker.actor_module_fsdp.state_dict()
    model_match = _state_hash(saved_model) == _state_hash(live_model)
    del saved_model
    saved_optim = read_state(optim_file)
    live_optim = worker.actor_optimizer.state_dict()
    optim_match = _state_hash(saved_optim) == _state_hash(live_optim)
    del saved_optim
    release_cpu_memory()
    return {
        "rank": rank,
        "world_size": world,
        "model_exact": model_match,
        "optim_exact": optim_match,
        "status": "PASS" if (model_match and optim_match) else "FAIL",
    }
