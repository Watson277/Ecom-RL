"""Anti-Collapse two-tier verifiable reward shaping for Method 3 (Instruct GRPO Run 2).

Design invariants:
  - Tier 1 (Complete official success, raw_reward == 1): bounded in [0.94, 1.00],
    preferring clean zero-error tool trajectories within ALL-1 groups.
  - Tier 2 (Failed trajectory, raw_reward == 0): bounded in [-0.30, +0.30],
    combining deterministic ActionRecall with tool-error and lazy human-transfer penalties
    to revive ALL-0 zero-variance groups without any extra LLM-Judge cost.
  - Anti-Reward-Hacking Margin: min(Success) - max(Failure) >= 0.94 - 0.30 = 0.64.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RewardShapingConfig:
    enabled: bool = False
    action_recall_weight: float = 0.25
    tool_error_penalty: float = 0.04
    success_error_penalty: float = 0.02
    lazy_transfer_penalty: float = 0.15
    success_floor: float = 0.94
    failure_min: float = -0.30
    failure_max: float = 0.30
    max_success_errors: int = 3
    max_failure_errors: int = 4

    def __post_init__(self) -> None:
        if self.success_floor - self.failure_max < 0.60:
            raise ValueError("Success/failure reward gap must stay >= 0.60 to prevent reward hacking")


def compute_verifiable_reward(
    raw_reward: float,
    *,
    action_recall: float = 0.0,
    num_tool_errors: int = 0,
    lazy_transfer: float = 0.0,
    config: RewardShapingConfig | None = None,
) -> float:
    cfg = config or RewardShapingConfig(enabled=False)
    if not cfg.enabled:
        return float(raw_reward)
    errs = max(0, int(num_tool_errors))
    if raw_reward >= 1.0 - 1e-6:
        return float(max(cfg.success_floor, 1.0 - cfg.success_error_penalty * min(errs, cfg.max_success_errors)))
    recall = max(0.0, min(1.0, float(action_recall)))
    lazy = 1.0 if float(lazy_transfer) > 0.0 else 0.0
    shaped = (
        cfg.action_recall_weight * recall
        - cfg.tool_error_penalty * min(errs, cfg.max_failure_errors)
        - cfg.lazy_transfer_penalty * lazy
    )
    return float(max(cfg.failure_min, min(cfg.failure_max, shaped)))
