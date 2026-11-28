"""CLI entrypoint for Method 1 Stage 3 online LoRA GRPO (Qwen3-4B-Base SFT -> GRPO)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ecom_rl.common.io import atomic_json
from ecom_rl.base_sft_grpo.grpo.config import load_config, readiness_4b


class GRPOTaskRunner:
    def run(self, config):
        import ray
        import verl.experimental.agent_loop as package
        import verl.trainer.main_ppo as entry
        from verl.trainer.ppo.ray_trainer import Role

        from ecom_rl.base_sft_grpo.grpo.trainer import RetailGRPOTrainer
        from ecom_rl.base_sft_grpo.grpo.transport import agent_loop_manager_class
        from ecom_rl.base_sft_grpo.grpo.worker import GRPOActor

        entry.RayPPOTrainer = RetailGRPOTrainer
        package.AgentLoopManager = agent_loop_manager_class()

        class Runner(entry.TaskRunner):
            def add_actor_rollout_worker(self, cfg):
                _, group = super().add_actor_rollout_worker(cfg)
                self.role_worker_mapping[Role.ActorRollout] = ray.remote(GRPOActor)
                return GRPOActor, group

            def add_critic_worker(self, cfg):
                if cfg.critic.enable:
                    raise ValueError("Critic is forbidden in outcome-GRPO")

        return Runner().run(config)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/method1_grpo_qwen3_4b.yaml")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    report = readiness_4b(cfg)
    if args.check_only:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    if report["status"] != "READY":
        raise RuntimeError("Method 1 GRPO not ready: " + ", ".join(report["blockers"]))
    from omegaconf import OmegaConf
    import ray
    from verl.trainer.main_ppo import run_ppo

    out = Path(cfg.trainer.default_local_dir)
    out.mkdir(parents=True, exist_ok=False)
    report["config"] = OmegaConf.to_container(cfg, resolve=True)
    atomic_json(out / "run_manifest.json", report)
    try:
        run_ppo(cfg, task_runner_class=ray.remote(num_cpus=1)(GRPOTaskRunner))
    except Exception as exc:
        st_path = out / "status.json"
        prev = json.loads(st_path.read_text(encoding="utf-8")) if st_path.exists() else {}
        prev.update(status="FAILED", error_type=type(exc).__name__, error=str(exc)[:400])
        atomic_json(st_path, prev)
        raise


if __name__ == "__main__":
    main()
