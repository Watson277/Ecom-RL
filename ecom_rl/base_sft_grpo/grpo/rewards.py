"""Pure official terminal binary reward alignment and episode admission gate (no Rubric)."""
from __future__ import annotations

import math


def official_terminal_rewards(
    official_reward: float | int,
    response_mask: list[int],
    segments: list[dict],
    *,
    replay_verified: bool,
    max_steps: int = 200,
) -> dict:
    """Place verified binary official outcome (0/1) on the final generated assistant token."""
    if not replay_verified or type(official_reward) not in (int, float) or official_reward not in (0, 1):
        raise ValueError("Unknown official outcome must not become a zero reward")
    if not segments or len(segments) > max_steps:
        raise ValueError("Invalid segment count for reward alignment")
    rewards = [0.0] * len(response_mask)
    last = segments[-1]["end"] - 1
    if not 0 <= last < len(rewards) or response_mask[last] != 1:
        raise ValueError("Final generated assistant token is not masked active")
    rewards[last] = float(official_reward)
    return {
        "contract_version": "ecom-rl-official-terminal-v1",
        "reward_mode": "official_terminal",
        "candidate_eligible": True,
        "token_alignment": "ORIGINAL_GENERATION_SPANS",
        "official_reward": float(official_reward),
        "terminal_reward": float(official_reward),
        "verifier_success": official_reward == 1,
        "candidate_rewards": rewards,
        "candidate_episode_return": float(official_reward),
        "terminal_policy_override_used": False,
    }


def admission(result: dict, *, episode_status: str = "COMPLETE", token_alignment_valid: bool = True) -> tuple[bool, str]:
    if episode_status != "COMPLETE":
        return False, episode_status
    if not token_alignment_valid:
        return False, "TOKEN_ALIGNMENT_UNVERIFIED"
    if not result.get("candidate_eligible"):
        return False, result.get("exclusion_reason", "REWARD_UNRESOLVED")
    if result.get("token_alignment") != "ORIGINAL_GENERATION_SPANS":
        return False, "TOKEN_ALIGNMENT_UNVERIFIED"
    rewards = result.get("candidate_rewards")
    if rewards is None:
        return False, "TOKEN_REWARDS_MISSING"
    if not all(isinstance(x, (float, int)) and math.isfinite(x) for x in rewards):
        return False, "NONFINITE_REWARD"
    return True, "ACCEPTED"
