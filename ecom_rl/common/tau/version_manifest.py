"""Verify official tau2-bench Retail domain data, policy, and 16-tool schema invariants."""
from __future__ import annotations

from pathlib import Path

from tau2.domains.retail.utils import RETAIL_DB_PATH, RETAIL_POLICY_PATH, RETAIL_TASK_SET_PATH

from ecom_rl.common.io import digest_bytes, digest_json, write_json
from ecom_rl.common.tau.schema_export import export_native_schema


def current_retail_hashes() -> dict[str, str]:
    native = export_native_schema()
    split_path = Path(RETAIL_TASK_SET_PATH).with_name("split_tasks.json")
    return {
        "db": digest_bytes(Path(RETAIL_DB_PATH).read_bytes()),
        "policy": digest_bytes(Path(RETAIL_POLICY_PATH).read_bytes()),
        "tasks": digest_bytes(Path(RETAIL_TASK_SET_PATH).read_bytes()),
        "native_split": digest_bytes(split_path.read_bytes()),
        "tool_schema": digest_json(native["tools"]),
    }


def verify_manifest(root, manifest: dict) -> None:
    """Verify pinned Retail DB, policy, tasks, split, and 16-tool schema hashes."""
    expected_hashes = manifest.get("hashes", {})
    actual_hashes = current_retail_hashes()
    if expected_hashes and actual_hashes != expected_hashes:
        changed = [k for k in actual_hashes if actual_hashes[k] != expected_hashes.get(k)]
        raise ValueError(f"Frozen tau2-bench Retail environment drift: {changed}")
    expected_tools = manifest.get("tool_names")
    if expected_tools is not None:
        actual_tools = [t["function"]["name"] for t in export_native_schema()["tools"]]
        if actual_tools != expected_tools:
            raise ValueError("Frozen tau2-bench Retail tool list differs")


__all__ = ["digest_bytes", "digest_json", "write_json", "current_retail_hashes", "verify_manifest"]
