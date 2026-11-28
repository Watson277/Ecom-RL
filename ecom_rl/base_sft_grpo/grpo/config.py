"""Self-contained Method 1 GRPO configuration composition, split validation, and readiness checks."""
from __future__ import annotations

import json
import os
from pathlib import Path

from ecom_rl.common.api import RETAIL_AGENT_RULES
from ecom_rl.common.io import digest_json, sha_file
from ecom_rl.common.splits import TRAIN74_SPLIT, load_split_manifest, task_ids_for_split, validate_task
from ecom_rl.base_sft_grpo.grpo.buffer import batch_policy
from ecom_rl.base_sft_grpo.grpo.refill import sampling_budget

REPO_ROOT = Path(__file__).resolve().parents[3]


def _default_root() -> Path:
    return Path(os.environ.get("ECOM_RL_ROOT", str(REPO_ROOT))).resolve()


def load_config(path: str | Path = "configs/method1_grpo_qwen3_4b.yaml", overrides=()):
    """Compose pinned verl ppo_trainer.yaml with Method 1 GRPO YAML overlay and optional overrides."""
    from omegaconf import OmegaConf
    from tau2.domains.retail.environment import get_environment
    import verl

    root = _default_root()
    os.environ.setdefault("ECOM_RL_ROOT", str(root))
    verl_base = Path(verl.__file__).resolve().parent / "trainer/config/ppo_trainer.yaml"
    cfg_path = Path(path) if Path(path).is_absolute() else (root / path)
    cfg = OmegaConf.merge(
        OmegaConf.load(verl_base),
        OmegaConf.load(cfg_path),
        OmegaConf.from_dotlist(list(overrides)),
    )
    OmegaConf.resolve(cfg)
    OmegaConf.set_struct(cfg, False)
    cfg.retail.root = str(root)
    policy = get_environment().get_policy()
    cfg.retail.teacher_system_prompt = policy + "\n\n" + RETAIL_AGENT_RULES
    return cfg


def binding(config) -> dict[str, str]:
    root = Path(config.retail.root)
    paths = sorted((root / "ecom_rl/base_sft_grpo/grpo").glob("*.py"))
    for rel in [
        "configs/method1_grpo_qwen3_4b.yaml",
        "configs/method1_agent_loops.yaml",
        "configs/official_retail_glm.json",
        "manifests/retail_train60_dev14.json",
        "manifests/tau_version.json",
    ]:
        p = root / rel
        if p.is_file():
            paths.append(p)
    return {str(p.relative_to(root)): sha_file(p) for p in paths}


def contract_digest(root: str | Path) -> str:
    root = Path(root)
    return digest_json(
        {
            name: sha_file(root / name)
            for name in [
                "manifests/tau_version.json",
                "manifests/retail_train60_dev14.json",
                "configs/official_retail_glm.json",
            ]
        }
    )


def assert_binding(config, manifest: dict) -> None:
    if manifest["source_hashes"] != binding(config):
        raise ValueError("GRPO source or config drift detected")
    if manifest["contract_sha256"] != contract_digest(config.retail.root):
        raise ValueError("Official Retail contract drift detected")
    if manifest["train_pool_sha256"] != sha_file(config.data.train_files):
        raise ValueError("Training task pool changed")


def validate_pools(config) -> dict:
    from tau2.data_model.tasks import Task

    root = Path(config.retail.root)
    frozen = load_split_manifest(root)
    train_split = config.retail.get("task_pool", "official_train")
    if train_split not in {"official_train", TRAIN74_SPLIT}:
        raise ValueError(f"Unknown GRPO training pool: {train_split}")
    train74 = train_split == TRAIN74_SPLIT
    pools = [(config.data.train_files, train_split)]
    if not train74:
        pools.append((config.data.val_files, "official_dev"))
    for path, split in pools:
        rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
        ids = []
        for row in rows:
            if row.get("split") != split or "scenario" in row:
                raise ValueError("Synthetic or mispartitioned task forbidden in official RL pool")
            task = Task.model_validate(row["official_task"])
            validate_task(root, task, split)
            ids.append(task.id)
        if len(ids) != len(set(ids)) or set(ids) != set(task_ids_for_split(frozen, split)):
            raise ValueError("Official pool incomplete or contains duplicates")
    if set(frozen["train_ids"]) & (set(frozen["dev_ids"]) | set(frozen["test_ids"])):
        raise ValueError("Official train/dev/test leakage")
    if set(frozen["dev_ids"]) & set(frozen["test_ids"]):
        raise ValueError("Official dev/test leakage")
    training_ids = set(task_ids_for_split(frozen, train_split))
    if not set(batch_policy(config.grpo).bootstrap_mixed_task_ids) <= training_ids:
        raise ValueError("Bootstrap priority task is outside the training pool")
    return {
        "train_split": train_split,
        "train_tasks": len(training_ids),
        "independent_dev_tasks": 0 if train74 else len(frozen["dev_ids"]),
    }


def readiness_4b(cfg, verify_model: bool = True) -> dict:
    root = Path(cfg.retail.root)
    blockers = []
    if cfg.critic.enable or cfg.algorithm.adv_estimator != "grpo":
        raise ValueError("GRPO must not enable Critic")
    if not cfg.actor_rollout_ref.rollout.free_cache_engine:
        raise ValueError("free_cache_engine must be true to prevent OOM during backward")
    if not cfg.retail.get("score_protocol_failures_zero"):
        raise ValueError("score_protocol_failures_zero must be enabled to prevent syntax degradation")
    if cfg.retail.get("max_generated_tokens") != 8192 or cfg.data.max_response_length < 11440:
        raise ValueError("Budget semantics fix required (max_generated_tokens=8192, max_response_length>=11440)")
    if (
        cfg.actor_rollout_ref.rollout.response_length != cfg.data.max_response_length
        or cfg.actor_rollout_ref.rollout.prompt_length != cfg.data.max_prompt_length
    ):
        raise ValueError("rollout prompt/response padding lengths must match data.max_*_length")
    pool = validate_pools(cfg)
    if pool["train_split"] != "official_train" or pool["train_tasks"] != 60 or pool["independent_dev_tasks"] != 14:
        raise ValueError(f"Expected train60/dev14 split, got {pool}")
    model = Path(cfg.actor_rollout_ref.model.path)
    val_path = model.parent / "validation.json"
    if not val_path.exists():
        blockers.append("SFT_MERGE_VALIDATION_MISSING")
    else:
        val = json.loads(val_path.read_text(encoding="utf-8"))
        if val.get("status") != "PASS" or not val.get("tied_head_verified") or not val.get("protocol_rows_exact_bf16"):
            blockers.append("SFT_MERGE_GATE_NOT_PASSED")
        elif verify_model and any(
            not (model / p).is_file() or sha_file(model / p) != h for p, h in val.get("files", {}).items()
        ):
            blockers.append("SFT_EXPORT_FILE_DRIFT")
    resume_info = None
    resume_ckpt_cfg = cfg.grpo.get("resume_checkpoint")
    if resume_ckpt_cfg:
        ckpt = Path(resume_ckpt_cfg).resolve()
        parent = ckpt.parent.resolve()
        if Path(cfg.trainer.default_local_dir).resolve() == parent:
            raise ValueError("Resume continuation must write to a new default_local_dir")
        state_path = ckpt / "grpo_state.json"
        comp_path = ckpt / "grpo_complete.json"
        if not all(
            p.is_file()
            for p in (
                state_path,
                comp_path,
                parent / "run_manifest.json",
                parent / "initial_signatures.json",
                ckpt / "data.pt",
                ckpt / "actor/fsdp_config.json",
            )
        ):
            blockers.append("RESUME_CHECKPOINT_INCOMPLETE")
        else:
            st = json.loads(state_path.read_text(encoding="utf-8"))
            comp = json.loads(comp_path.read_text(encoding="utf-8"))
            fsdp = json.loads((ckpt / "actor/fsdp_config.json").read_text(encoding="utf-8"))
            world = int(cfg.trainer.n_gpus_per_node)
            shards_ok = all(
                (ckpt / f"actor/{kind}_world_size_{world}_rank_{r}.pt").is_file()
                for r in range(world)
                for kind in ("model", "optim", "extra_state")
            )
            if comp.get("status") != "COMPLETE" or fsdp.get("world_size") != world or not shards_ok:
                blockers.append("RESUME_CHECKPOINT_INVALID")
            else:
                resume_info = {
                    "parent_run": str(parent),
                    "checkpoint": str(ckpt),
                    "next_round": int(st["next_round"]),
                    "actor_updates": int(st["actor_updates"]),
                }
    return {
        "status": "READY" if not blockers else "BLOCKED_PREPARATION",
        "blockers": blockers,
        "formal_training": True,
        "world_size": int(cfg.trainer.n_gpus_per_node),
        "minimum_host_gib": int(cfg.grpo.minimum_start_host_gib),
        "arm": cfg.grpo.arm,
        "seed": int(cfg.retail.seed),
        "model": str(model),
        "lora_rank": int(cfg.actor_rollout_ref.model.lora_rank),
        "lora_alpha": int(cfg.actor_rollout_ref.model.lora_alpha),
        "checkpoint_interval": cfg.grpo.get("checkpoint_interval"),
        "max_actor_ckpt_to_keep": cfg.trainer.max_actor_ckpt_to_keep,
        "source_hashes": binding(cfg),
        "sampling_budget": sampling_budget(cfg.grpo),
        "task_pool": pool,
        "contract_sha256": contract_digest(root),
        "train_pool_sha256": sha_file(cfg.data.train_files),
        "model_validation_sha256": sha_file(val_path) if val_path.exists() else None,
        "score_protocol_failures_zero": True,
        "max_generated_tokens": int(cfg.retail.max_generated_tokens),
        "agent_num_workers": int(cfg.actor_rollout_ref.rollout.agent.num_workers),
        "max_concurrent_episodes_per_worker": cfg.retail.get("max_concurrent_episodes_per_worker"),
        "max_concurrent_api_per_worker": cfg.retail.get("max_concurrent_api_per_worker"),
        "resume": resume_info,
    }
