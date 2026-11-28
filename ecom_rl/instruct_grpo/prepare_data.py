#!/usr/bin/env python3
"""Prepare verl-compatible parquet datasets for official tau2-bench Retail train (74) and test (40) splits."""

import json
import os
from pathlib import Path

import pandas as pd

from tau2.agent.llm_agent import AGENT_INSTRUCTION, SYSTEM_PROMPT
from tau2.registry import registry
from tau2.run import load_tasks


def build_split(split_name: str, out_path: Path, system_prompt: str) -> int:
    tasks = load_tasks(task_set_name="retail", task_split_name=split_name)
    rows = []
    for idx, task in enumerate(tasks):
        rows.append(
            {
                "data_source": "tau2_retail",
                "prompt": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Retail task {task.id}"},
                ],
                "ability": "retail_agent",
                "agent_name": "tau2_retail_agent",
                "reward_model": {
                    "style": "rule",
                    "ground_truth": str(task.id),
                },
                "extra_info": {
                    "task_id": str(task.id),
                    "split": split_name,
                    "index": idx,
                },
            }
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_parquet(out_path, index=False)
    print(f"[OK] Wrote {len(rows)} tasks to {out_path}")
    return len(rows)


def main():
    root = Path(os.environ.get("ECOM_RL_ROOT", ".")).resolve()
    env = registry.get_env_constructor("retail")()
    system_prompt = SYSTEM_PROMPT.format(
        domain_policy=env.get_policy(),
        agent_instruction=AGENT_INSTRUCTION,
    )
    n_train = build_split("train", root / "data" / "rl_splits" / "retail_train.parquet", system_prompt)
    n_test = build_split("test", root / "data" / "rl_splits" / "retail_test.parquet", system_prompt)
    assert n_train == 74, f"Expected 74 train tasks, got {n_train}"
    assert n_test == 40, f"Expected 40 test tasks, got {n_test}"
    print(f"[DONE] Verified official Retail splits: train={n_train}, test={n_test}")


if __name__ == "__main__":
    main()
