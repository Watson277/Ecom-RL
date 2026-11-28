"""Official tau2-bench Retail split validation (train60 / dev14 / test40 / train74)."""
from __future__ import annotations

import json
from pathlib import Path

from ecom_rl.common.io import digest_json

MANIFEST_REL = "manifests/retail_train60_dev14.json"
TRAIN74_SPLIT = "official_train74"


def load_split_manifest(root: str | Path) -> dict:
    return json.loads((Path(root) / MANIFEST_REL).read_text(encoding="utf-8"))


def task_ids_for_split(manifest: dict, split: str) -> list[str]:
    if split == "official_train":
        return list(manifest["train_ids"])
    if split == "official_dev":
        return list(manifest["dev_ids"])
    if split == "official_test":
        return list(manifest["test_ids"])
    if split == TRAIN74_SPLIT:
        return list(manifest["train_ids"]) + list(manifest["dev_ids"])
    raise ValueError(f"Unknown Retail task split: {split}")


def validate_task(root: str | Path, task, split: str) -> None:
    manifest = load_split_manifest(root)
    ids = task_ids_for_split(manifest, split)
    if task.id not in ids or digest_json(task.model_dump(mode="json")) != manifest["task_hashes"].get(task.id):
        raise ValueError(f"Official task membership or content drift for task {task.id} in split {split}")
