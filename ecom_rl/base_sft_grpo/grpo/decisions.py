"""Canonical per-decision batch expansion preserving exact sampling prefixes (zero train/infer skew)."""
from __future__ import annotations

import numpy as np
import torch
from tensordict import TensorDict
from verl import DataProto

from ecom_rl.common.io import digest_json


def decision_batch(results: list[dict], pad_id: int, multiple: int) -> tuple[DataProto, dict]:
    rows = []
    for episode, result in enumerate(results):
        if not result["accepted"]:
            raise ValueError("Unaccepted episode reached decision expansion")
        calls = result["calls"]
        segments = result["segments"]
        rewards = result["reward"]["candidate_rewards"]
        if len(calls) != len(segments) or not calls:
            raise ValueError("Decision/source count mismatch")
        mask = result["response_mask"]
        if not (len(rewards) == len(mask) == len(result["response_ids"])):
            raise ValueError("Full reward/mask length mismatch")
        if any(r != 0 for r, active in zip(rewards, mask) if not active):
            raise ValueError("Reward placed on external observation token")
        for call, segment in zip(calls, segments):
            prompt = call["prompt_ids"]
            ids = call["generated_ids"]
            start, end = segment["start"], segment["end"]
            if digest_json(prompt) != call["prompt_sha256"] or ids != result["response_ids"][start:end]:
                raise ValueError("Original sampled context or token IDs drifted")
            if not all(result["response_mask"][start:end]):
                raise ValueError("Non-actor token inside decision span")
            rows.append({"episode": episode, "prompt": prompt, "ids": ids, "reward": rewards[start:end], "active": True})
    active = len(rows)
    for _ in range((-active) % multiple):
        rows.append(dict(rows[0], active=False))
    p = max(len(row["prompt"]) for row in rows)
    r = max(len(row["ids"]) for row in rows)
    n = len(rows)
    prompts = torch.full((n, p), pad_id, dtype=torch.long)
    responses = torch.full((n, r), pad_id, dtype=torch.long)
    attention = torch.zeros(n, p + r, dtype=torch.long)
    mask = torch.zeros(n, r, dtype=torch.long)
    rewards_t = torch.zeros(n, r)
    for i, row in enumerate(rows):
        a, b = len(row["prompt"]), len(row["ids"])
        prompts[i, -a:] = torch.tensor(row["prompt"])
        responses[i, :b] = torch.tensor(row["ids"])
        attention[i, p - a : p + b] = 1
        if row["active"]:
            mask[i, :b] = 1
            rewards_t[i, :b] = torch.tensor(row["reward"])
    positions = (attention.cumsum(-1) - 1).clamp(min=0)
    batch = DataProto(
        batch=TensorDict(
            {
                "prompts": prompts,
                "responses": responses,
                "input_ids": torch.cat([prompts, responses], -1),
                "attention_mask": attention,
                "position_ids": positions,
                "response_mask": mask,
                "token_level_scores": rewards_t,
                "token_level_rewards": rewards_t.clone(),
            },
            batch_size=n,
        ),
        non_tensor_batch={
            "episode_index": np.array([row["episode"] if row["active"] else -1 for row in rows]),
            "decision_index": np.arange(n),
        },
        meta_info={"multi_turn": True},
    )
    return batch, {"active_decisions": active, "padding_decisions": n - active, "episodes": len(results)}
