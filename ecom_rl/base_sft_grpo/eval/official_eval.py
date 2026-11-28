"""Evaluate a Qwen3-4B-Base SFT (LoRA or merged) or GRPO model on official dev14 or test40."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

import torch
from loguru import logger
from tau2.agent.base_agent import AgentError
from tau2.data_model.simulation import SimulationRun
from tau2.data_model.tasks import Task
from tau2.domains.retail.environment import get_environment, get_tasks
from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation
from tau2.orchestrator.orchestrator import Orchestrator
from tau2.user.user_simulator import UserSimulator
from tau2.user.user_simulator_base import UserError
from transformers import AutoModelForCausalLM, AutoTokenizer

from ecom_rl.common.protocol import ProtocolError
from ecom_rl.common.tau.agent_adapter import TauRetailAgentAdapter
from ecom_rl.common.tau.episode import replay_native, save_episode
from ecom_rl.common.tau.version_manifest import digest_json, verify_manifest
from ecom_rl.common.api import BoundedNativeTransport, RequestGate, TeacherClient, TeacherError, api_payload as orig_api_payload
from ecom_rl.common.io import atomic_json, sha_file
from ecom_rl.base_sft_grpo.sft import student as student_mod
from ecom_rl.base_sft_grpo.sft.adapter import build_model

ROOT = Path(os.environ.get('ECOM_RL_ROOT', Path(__file__).resolve().parents[3])).resolve()
RULES = (
    "You are a retail customer service agent. Use one tool call or one customer-facing reply per turn. "
    "Follow the retail policy. Use only the public conversation and tool results for identity, orders, "
    "product variants, payment methods and costs. Establish identity and order ownership before access. "
    "For every write, present the concrete action and get explicit authorization for those details. "
    "Reconfirm after any material change. Check permitted order status, inventory and applicable costs "
    "before asking for approval. Do not invent outcomes or confuse a request with completed fulfillment. "
    "Handle all compatible requests and explain unsupported requests or constraints clearly."
)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_split_tasks(split_name):
    if split_name == "dev14":
        rows = [json.loads(ln) for ln in (ROOT / "data/rl_splits/official_dev14.jsonl").open()]
        tasks = [Task.model_validate(r["official_task"]) for r in rows]
        if len(tasks) != 14:
            raise ValueError(f"Expected 14 dev tasks, got {len(tasks)}")
        return sorted(tasks, key=lambda t: int(t.id))
    if split_name == "test40":
        tasks = sorted(get_tasks("test"), key=lambda t: int(t.id))
        if len(tasks) != 40:
            raise ValueError(f"Expected 40 test tasks, got {len(tasks)}")
        return tasks
    raise ValueError(f"Unsupported split: {split_name}")


def load_eval_model(model_path, adapter_path, sft_config_path, device):
    if model_path is not None and adapter_path is not None:
        from peft import PeftModel
        base = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
        )
        model = PeftModel.from_pretrained(base, str(adapter_path), local_files_only=True)
        model = model.merge_and_unload().to(device).eval()
        model.config.use_cache = True
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    elif adapter_path is not None:
        cfg = read_json(sft_config_path)
        model = build_model(ROOT, cfg, device, adapter_path)
        model.gradient_checkpointing_disable()
        model.config.use_cache = True
        model.eval()
        tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg["model"], local_files_only=True)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
        ).to(device).eval()
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


class BudgetedStudentBackend(student_mod.StudentBackend):
    def __init__(self, model, tokenizer, config, max_episode_gen_tokens=8192):
        super().__init__(model, tokenizer, config)
        self.max_episode_gen_tokens = max_episode_gen_tokens
        self.total_gen_tokens = 0

    def __call__(self, request):
        rem_ep = self.max_episode_gen_tokens - self.total_gen_tokens
        if rem_ep <= 0:
            raise ProtocolError("Episode generated token budget exhausted")
        orig_max = self.config["evaluation"]["max_new_tokens"]
        self.config["evaluation"]["max_new_tokens"] = min(orig_max, rem_ep)
        try:
            return super().__call__(request)
        finally:
            self.config["evaluation"]["max_new_tokens"] = orig_max
            if self.rows:
                self.total_gen_tokens = sum(r["generated_tokens"] for r in self.rows)


def run_worker(args):
    logger.remove()
    settings = read_json(ROOT / "configs/official_retail_glm.json")
    native = read_json(ROOT / "manifests/tau_version.json")
    verify_manifest(ROOT, {k: v for k, v in native.items() if k != "split_manifest_hash"})
    tasks = load_split_tasks(args.split)
    my_tasks = [t for i, t in enumerate(tasks) if i % args.num_workers == args.worker_rank]
    device = torch.device("cuda", 0)
    model, tokenizer = load_eval_model(args.model, args.adapter, args.sft_config, device)

    eval_cfg = {
        "max_sequence_length": 16384,
        "evaluation": {"max_assistant_turns": settings["max_steps"], "max_new_tokens": 1024},
    }

    def unified_api_payload(request, *a, **kw):
        payload = orig_api_payload(request, *a, **kw)
        payload["messages"][0]["content"] = request.policy + "\n\n" + RULES
        return payload

    out_dir = args.output.resolve()
    rows_dir = out_dir / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True)

    with patch.object(student_mod, "api_payload", unified_api_payload):
        for task in my_tasks:
            row_file = rows_dir / f"{task.id}.json"
            if row_file.exists():
                prev = read_json(row_file)
                if prev.get("episode_status") in ("COMPLETE", "MODEL_ERROR"):
                    continue
            work = out_dir / f"worker-{args.worker_rank}" / f"task-{task.id}"
            work.mkdir(parents=True, exist_ok=True)
            client = TeacherClient(settings, RequestGate(1))
            env = get_environment()
            backend = BudgetedStudentBackend(model, tokenizer, eval_cfg, max_episode_gen_tokens=8192)
            transport = BoundedNativeTransport(client, settings, work / "api")
            transport.expected = task.evaluation_criteria.nl_assertions or []
            user = UserSimulator(llm=settings["user_model"], instructions=str(task.user_scenario), llm_args={"temperature": 0})
            runner = Orchestrator(
                domain="retail",
                agent=TauRetailAgentAdapter(env.get_tools(), env.get_policy(), backend),
                user=user,
                environment=env,
                task=task.model_copy(deep=True),
                seed=args.seed,
                max_steps=settings["max_steps"],
                max_errors=settings["max_errors"],
                timeout=settings["episode_timeout_seconds"],
                validate_communication=True,
            )
            status, reward, term, err, rec_path, partial_path, reward_info = "COMPLETE", 0.0, None, None, None, None, None
            try:
                with patch("tau2.user.user_simulator.generate", transport.generate), \
                        patch("tau2.evaluator.evaluator_nl_assertions.generate", transport.generate):
                    sim = runner.run()
                    sim.policy = env.get_policy()
                    final_hash = replay_native(task, sim).get_db_hash()
                    if final_hash != env.get_db_hash():
                        raise RuntimeError("Live/replay DB mismatch")
                    sim.reward_info = evaluate_simulation(sim, task, EvaluationType.ALL, False, "retail", strict_replay=True)
                    reward_info = sim.reward_info.model_dump(mode="json")
                    reward = float(sim.reward_info.reward)
                    term = sim.termination_reason.value
                    rec = save_episode(work / "episodes", task, sim, {"final_db_hash": final_hash, "reward": reward},
                                       native, split=args.split, metadata={"seed": args.seed})
                    stored = SimulationRun.model_validate(read_json(rec)["simulation"])
                    if replay_native(task, stored).get_db_hash() != final_hash:
                        raise RuntimeError("Saved replay mismatch")
                    rec_path = str(rec)
            except (AgentError, UserError, TeacherError) as exc:
                if isinstance(exc, AgentError) and isinstance(exc.__cause__, ProtocolError):
                    status = "MODEL_ERROR"
                elif isinstance(exc, UserError):
                    status = "USER_ERROR"
                else:
                    status = "INFRA_ERROR"
                err = f"{type(exc).__name__}: {str(exc)[:400]}"
                partial_path = str(work / "partial.json")
                atomic_json(work / "partial.json", {
                    "messages": [m.model_dump(mode="json") for m in runner.get_messages()],
                    "status": status, "error": err,
                })
            finally:
                client.close()

            dec_path = work / "decisions.json"
            atomic_json(dec_path, backend.rows)
            row = {
                "task_id": task.id,
                "split": args.split,
                "seed": args.seed,
                "episode_status": status,
                "official_reward": reward if status == "COMPLETE" else 0.0,
                "termination": term,
                "error": err,
                "agent_decisions": len(backend.rows),
                "generated_tokens": sum(r["generated_tokens"] for r in backend.rows),
                "record": rec_path,
                "partial": partial_path,
                "decisions": str(dec_path),
                "reward_info": reward_info,
            }
            if status in ("COMPLETE", "MODEL_ERROR"):
                atomic_json(row_file, row)
            print(f"[w{args.worker_rank}] task={task.id} status={status} reward={row['official_reward']} term={term} turns={row['agent_decisions']}", flush=True)


def run_master(args):
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = load_split_tasks(args.split)
    t0 = time.monotonic()
    procs = []
    for rank, gpu in enumerate(gpus):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
        cmd = [
            sys.executable, "-u", __file__,
            "--split", args.split, "--output", str(out_dir), "--seed", str(args.seed),
            "--worker-rank", str(rank), "--num-workers", str(len(gpus)),
            "--sft-config", str(args.sft_config),
        ]
        if args.model:
            cmd += ["--model", str(args.model)]
        if args.adapter:
            cmd += ["--adapter", str(args.adapter)]
        log_f = (out_dir / f"worker-{rank}.log").open("a")
        procs.append((rank, subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT), log_f))
    failed = []
    for rank, p, lf in procs:
        rc = p.wait()
        lf.close()
        if rc != 0:
            failed.append((rank, rc))
    if failed:
        raise RuntimeError(f"Evaluation workers failed: {failed}")

    rows = [read_json(out_dir / "rows" / f"{t.id}.json") for t in tasks if (out_dir / "rows" / f"{t.id}.json").exists()]
    if len(rows) != len(tasks):
        raise RuntimeError(f"Incomplete evaluation: {len(rows)}/{len(tasks)} rows")
    successes = sum(1 for r in rows if r["episode_status"] == "COMPLETE" and r["official_reward"] == 1.0)
    summary = {
        "status": "COMPLETE",
        "split": args.split,
        "tasks": len(tasks),
        "successes": successes,
        "official_task_success_rate": successes / len(tasks),
        "episode_statuses": dict(Counter(r["episode_status"] for r in rows)),
        "terminations": dict(Counter(r["termination"] or r["episode_status"] for r in rows)),
        "mean_turns": round(sum(r["agent_decisions"] for r in rows) / len(rows), 2),
        "mean_generated_tokens": round(sum(r["generated_tokens"] for r in rows) / len(rows), 1),
        "task_rewards": {r["task_id"]: r["official_reward"] for r in rows},
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "model": str(args.model) if args.model else None,
        "adapter": str(args.adapter) if args.adapter else None,
    }
    atomic_json(out_dir / "summary.json", summary)
    print("EVAL_SUMMARY:", json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev14", "test40"], default="dev14")
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--adapter", type=Path, default=None)
    parser.add_argument("--sft-config", type=Path, default=ROOT / "configs/method1_sft_qwen3_4b.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpus", default="0,1,2")
    parser.add_argument("--seed", type=int, default=300)
    parser.add_argument("--worker-rank", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    args = parser.parse_args()
    if args.model is None and args.adapter is None:
        parser.error("Provide --model (merged/HF) or --adapter (LoRA checkpoint)")
    if args.worker_rank is not None:
        run_worker(args)
    else:
        run_master(args)


if __name__ == "__main__":
    main()
