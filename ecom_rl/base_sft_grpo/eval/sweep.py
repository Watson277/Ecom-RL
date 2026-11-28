"""Sweep all completed Qwen3-4B-Base Stage 3 GRPO checkpoints on official test40."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from ecom_rl.common.io import atomic_json

ROOT = Path(os.environ.get('ECOM_RL_ROOT', Path(__file__).resolve().parents[3])).resolve()
DEFAULT_BASE_MODEL = ROOT / "artifacts/sft_merged/qwen3-4b-base-sft-v1/step-0750/model"
DEFAULT_OUTPUT = ROOT / "artifacts/eval/qwen3-4b-base-grpo-test40-sweep-v1"
DEFAULT_RUN_DIRS = [
    ROOT / "artifacts/grpo/qwen3-4b-base-grpo-train60-v1",
    ROOT / "artifacts/grpo/qwen3-4b-base-grpo-train60-v1-resume25-async",
    ROOT / "artifacts/grpo/qwen3-4b-base-grpo-train60-v1-resume30-fast",
]
SFT_BASELINE_TEST40 = {"label": "SFT step-0750 (baseline)", "successes": 23, "tasks": 40, "rate": 23 / 40}


def discover_checkpoints(run_dirs, include_step1=True):
    by_step = {}
    for rd in run_dirs:
        rd = Path(rd)
        if not rd.is_dir():
            continue
        for p in sorted(rd.glob("global_step_*")):
            if not p.is_dir():
                continue
            try:
                step = int(p.name.split("_")[-1])
            except ValueError:
                continue
            if step == 1 and not include_step1:
                continue
            comp = p / "grpo_complete.json"
            adapter = p / "actor/lora_adapter"
            if not comp.is_file() or not (adapter / "adapter_model.safetensors").is_file():
                continue
            try:
                if json.loads(comp.read_text(encoding="utf-8")).get("status") != "COMPLETE":
                    continue
            except Exception:
                continue
            # Prefer newer run dir if same step appears twice (resume30-fast > resume25-async > train60-v1).
            by_step[step] = {
                "step": step,
                "name": p.name,
                "checkpoint_dir": str(p),
                "adapter_dir": str(adapter),
                "run_dir": rd.name,
            }
    return [by_step[s] for s in sorted(by_step)]


def select_idle_gpus(max_gpus=3, preferred=(0, 1, 2), max_used_mib=1000):
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        text=True,
        timeout=10,
    )
    idle = []
    for line in out.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 2 and int(parts[1]) < max_used_mib:
            idle.append(int(parts[0]))
    ordered = [g for g in preferred if g in idle] + [g for g in idle if g not in preferred]
    return ordered[:max_gpus]


def render_markdown(results):
    lines = [
        "# Qwen3-4B-Base Stage 3 GRPO Official `test40` Checkpoint Sweep",
        "",
        f"- Updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- Base SFT Model: `{DEFAULT_BASE_MODEL}`",
        f"- SFT Baseline (`step-0750`): **{SFT_BASELINE_TEST40['successes']}/{SFT_BASELINE_TEST40['tasks']} ({SFT_BASELINE_TEST40['rate']*100:.1f}%)**",
        "",
        "| Checkpoint | Run | test40 Success | Rate | Delta vs SFT | MODEL_ERROR | Mean Turns | Elapsed |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        if r["status"] == "COMPLETE":
            s = r["summary"]
            rate = s["official_task_success_rate"] * 100
            delta = (s["official_task_success_rate"] - SFT_BASELINE_TEST40["rate"]) * 100
            me = (s.get("episode_statuses") or {}).get("MODEL_ERROR", 0)
            lines.append(
                f"| `{r['name']}` | `{r['run_dir']}` | **{s['successes']}/{s['tasks']}** | "
                f"**{rate:.1f}%** | {delta:+.1f}% | {me} | {s.get('mean_turns', '-')} | {s.get('elapsed_sec', '-')}s |"
            )
        else:
            lines.append(f"| `{r['name']}` | `{r['run_dir']}` | {r['status']} | - | - | - | - | - |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev14", "test40"], default="test40")
    parser.add_argument("--base-model", type=Path, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--gpus", default=None, help="Explicit GPU list, e.g. 4,5,6; default auto-picks up to 3 idle GPUs.")
    parser.add_argument("--max-gpus", type=int, default=3)
    parser.add_argument("--seed", type=int, default=300)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--skip-step1", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    ckpts = discover_checkpoints(DEFAULT_RUN_DIRS, include_step1=not args.skip_step1)
    if args.gpus:
        gpu_list = [g.strip() for g in args.gpus.split(",") if g.strip()][:args.max_gpus]
    else:
        gpu_list = [str(g) for g in select_idle_gpus(max_gpus=args.max_gpus)]

    print(f"Discovered {len(ckpts)} complete GRPO checkpoints: {[c['name'] for c in ckpts]}", flush=True)
    print(f"Selected GPUs (<= {args.max_gpus}): {gpu_list}", flush=True)
    if args.dry_run:
        return
    if not gpu_list:
        raise RuntimeError("No idle GPUs available for evaluation sweep")

    out_root = args.output.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    gpu_str = ",".join(gpu_list)
    results = []

    for c in ckpts:
        step_dir = out_root / f"step-{c['step']:04d}"
        sum_path = step_dir / "summary.json"
        if sum_path.exists():
            prev = json.loads(sum_path.read_text(encoding="utf-8"))
            if prev.get("status") == "COMPLETE" and prev.get("tasks") == (40 if args.split == "test40" else 14):
                print(f"[SKIP] {c['name']} already COMPLETE: {prev['successes']}/{prev['tasks']}", flush=True)
                results.append({**c, "status": "COMPLETE", "summary": prev})
                continue

        print(f"\n=== Evaluating {c['name']} ({c['run_dir']}) on {args.split} with GPUs {gpu_str} ===", flush=True)
        ok = False
        last_err = None
        for attempt in range(1, args.retries + 1):
            cmd = [
                sys.executable, "-u", "-m", "ecom_rl.base_sft_grpo.eval.official_eval",
                "--split", args.split,
                "--model", str(args.base_model),
                "--adapter", c["adapter_dir"],
                "--output", str(step_dir),
                "--gpus", gpu_str,
                "--seed", str(args.seed),
            ]
            rc = subprocess.run(cmd, cwd=str(ROOT)).returncode
            if rc == 0 and sum_path.exists():
                ok = True
                break
            last_err = f"attempt {attempt} exited with rc={rc}"
            print(f"[RETRY] {c['name']} {last_err}", flush=True)
            time.sleep(5)

        if ok:
            summary = json.loads(sum_path.read_text(encoding="utf-8"))
            results.append({**c, "status": "COMPLETE", "summary": summary})
        else:
            results.append({**c, "status": f"FAILED ({last_err})", "summary": None})

        atomic_json(out_root / "sweep_summary.json", {
            "updated_at": datetime.now().isoformat(),
            "split": args.split,
            "gpus": gpu_str,
            "sft_baseline": SFT_BASELINE_TEST40,
            "completed": sum(1 for r in results if r["status"] == "COMPLETE"),
            "total": len(ckpts),
            "results": results,
        })
        (out_root / "sweep_summary.md").write_text(render_markdown(results), encoding="utf-8")

    print("\n" + render_markdown(results), flush=True)


if __name__ == "__main__":
    main()
