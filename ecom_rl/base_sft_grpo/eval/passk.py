"""Evaluate SFT starting point (step-0750 merged) vs GRPO global_step_40 on official test40 for pass^k and pass@k (k=1..4)."""

import argparse
from collections import Counter
from datetime import datetime
import json
import math
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

import os
from ecom_rl.common.io import atomic_json

ROOT = Path(os.environ.get('ECOM_RL_ROOT', Path(__file__).resolve().parents[3])).resolve()
BASE_SFT_MODEL = ROOT / "artifacts/sft_merged/qwen3-4b-base-sft-v1/step-0750/model"
GRPO_STEP40_ADAPTER = ROOT / "artifacts/grpo/qwen3-4b-base-grpo-train60-v1-resume30-fast/global_step_40/actor/lora_adapter"
EXISTING_GRPO40_SEED300 = ROOT / "artifacts/eval/qwen3-4b-base-grpo-test40-sweep-v1/step-0040"
DEFAULT_OUTPUT = ROOT / "artifacts/eval/qwen3-4b-base-pass4-test40-v1"


def pass_hat_k(n: int, c: int, k: int) -> float:
    """Official tau2-bench pass^k: probability all k draws from n trials succeed."""
    if k > n or k < 1:
        raise ValueError(f"Invalid k={k} for n={n}")
    return math.comb(c, k) / math.comb(n, k) if c >= k else 0.0


def pass_at_k(n: int, c: int, k: int) -> float:
    """Standard unbiased pass@k: probability at least 1 of k draws from n trials succeeds."""
    if k > n or k < 1:
        raise ValueError(f"Invalid k={k} for n={n}")
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def compute_model_metrics(trial_summaries):
    n = len(trial_summaries)
    if n == 0:
        return {}
    task_ids = sorted(trial_summaries[0]["task_rewards"].keys(), key=int)
    per_task_c = {}
    for tid in task_ids:
        per_task_c[tid] = sum(1 for s in trial_summaries if s["task_rewards"].get(tid) == 1.0)
    pass_hat = {k: sum(pass_hat_k(n, per_task_c[t], k) for t in task_ids) / len(task_ids) for k in range(1, n + 1)}
    pass_at = {k: sum(pass_at_k(n, per_task_c[t], k) for t in task_ids) / len(task_ids) for k in range(1, n + 1)}
    trial_rates = [s["official_task_success_rate"] for s in trial_summaries]
    hist = Counter(per_task_c.values())
    return {
        "num_trials": n,
        "tasks": len(task_ids),
        "trial_successes": [s["successes"] for s in trial_summaries],
        "trial_rates": trial_rates,
        "trial_model_errors": [(s.get("episode_statuses") or {}).get("MODEL_ERROR", 0) for s in trial_summaries],
        "avg_rate": statistics.mean(trial_rates),
        "std_rate": statistics.stdev(trial_rates) if n > 1 else 0.0,
        "pass_hat_k": pass_hat,
        "pass_at_k": pass_at,
        "pass_hat_n_count": hist[n],
        "pass_at_n_count": sum(v for c, v in hist.items() if c >= 1),
        "success_count_hist": {str(c): hist[c] for c in range(n + 1)},
        "per_task_success_count": per_task_c,
    }


def render_markdown(models_report, seeds):
    lines = [
        "# Qwen3-4B-Base Official `test40` `pass^4` & `pass@4` 评测报告",
        "",
        f"- Updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- Protocol: Official `tau2-bench` Retail (`test40`, `temperature=0.0` agent & `glm-5.3-flash` user/NL judge, seeds={seeds})",
        "",
        "## 核心对比表（k = 1..4）",
        "",
        "| 模型 | 4 次试验明细 (seeds) | Avg@4 (`pass@1`) | `pass^2` | `pass^3` | **`pass^4` (全过)** | `pass@2` | `pass@3` | **`pass@4` (至少过1)** | 4次总 `MODEL_ERROR` |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for label, rep in models_report.items():
        m = rep.get("metrics") or {}
        if not m:
            lines.append(f"| `{label}` | pending | - | - | - | - | - | - | - | - |")
            continue
        ph, pa = m["pass_hat_k"], m["pass_at_k"]
        trials_str = ", ".join(f"{x}/40" for x in m["trial_successes"])
        me_sum = sum(m["trial_model_errors"])
        lines.append(
            f"| **{label}** | {trials_str} | **{m['avg_rate']*100:.2f}%** ± {m['std_rate']*100:.2f}% | "
            f"{ph[2]*100:.2f}% | {ph[3]*100:.2f}% | **{ph[4]*100:.2f}% ({m['pass_hat_n_count']}/40)** | "
            f"{pa[2]*100:.2f}% | {pa[3]*100:.2f}% | **{pa[4]*100:.2f}% ({m['pass_at_n_count']}/40)** | {me_sum}/160 |"
        )

    if len(models_report) == 2 and all(r.get("metrics") for r in models_report.values()):
        keys = list(models_report.keys())
        m0 = models_report[keys[0]]["metrics"]
        m1 = models_report[keys[1]]["metrics"]
        lines += [
            "",
            f"## 相对 SFT 增益（`{keys[1]}` vs `{keys[0]}`）",
            "",
            f"- **Avg@4 (`pass@1`)**: `{(m1['avg_rate'] - m0['avg_rate'])*100:+.2f}%`",
            f"- **`pass^4`（稳定性/4次全过）**: `{(m1['pass_hat_k'][4] - m0['pass_hat_k'][4])*100:+.2f}%` ({m0['pass_hat_n_count']}/40 → {m1['pass_hat_n_count']}/40)",
            f"- **`pass@4`（能力上限/至少过1次）**: `{(m1['pass_at_k'][4] - m0['pass_at_k'][4])*100:+.2f}%` ({m0['pass_at_n_count']}/40 → {m1['pass_at_n_count']}/40)",
            "",
            "## 单题 4 次通过次数分布（0/4 至 4/4）",
            "",
            "| 模型 | 0/4 (全错) | 1/4 | 2/4 | 3/4 | 4/4 (全对 = pass^4) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
        for label, rep in models_report.items():
            h = rep["metrics"]["success_count_hist"]
            lines.append(f"| **{label}** | {h['0']} | {h['1']} | {h['2']} | {h['3']} | **{h['4']}** |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", default="0,1,2")
    parser.add_argument("--seeds", default="300,301,302,303")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    out_root = args.output.resolve()
    models = [
        {
            "key": "SFT step-0750 (merged)",
            "slug": "sft_step0750",
            "model": BASE_SFT_MODEL,
            "adapter": None,
            "reuse_seed300": None,
        },
        {
            "key": "GRPO global_step_40",
            "slug": "grpo_step0040",
            "model": BASE_SFT_MODEL,
            "adapter": GRPO_STEP40_ADAPTER,
            "reuse_seed300": EXISTING_GRPO40_SEED300,
        },
    ]

    for m in models:
        assert m["model"].is_dir(), f"Missing model {m['model']}"
        if m["adapter"] is not None:
            assert (m["adapter"] / "adapter_model.safetensors").is_file(), f"Missing adapter {m['adapter']}"
    print(f"Ready to evaluate {len(models)} models x {len(seeds)} seeds ({seeds}) on GPUs {args.gpus}", flush=True)
    if args.dry_run:
        # Self-test combinatorial formulas
        assert abs(pass_hat_k(4, 4, 4) - 1.0) < 1e-12 and abs(pass_hat_k(4, 3, 4) - 0.0) < 1e-12
        assert abs(pass_hat_k(4, 3, 2) - 0.5) < 1e-12 and abs(pass_at_k(4, 1, 4) - 1.0) < 1e-12
        assert abs(pass_at_k(4, 0, 4) - 0.0) < 1e-12 and abs(pass_at_k(4, 1, 2) - 0.5) < 1e-12
        print("Formula self-test PASS!", flush=True)
        return

    out_root.mkdir(parents=True, exist_ok=True)
    report = {m["key"]: {"slug": m["slug"], "trials": {}, "metrics": None} for m in models}

    for m in models:
        trial_summaries = []
        for seed in seeds:
            trial_dir = out_root / m["slug"] / f"seed-{seed}"
            sum_path = trial_dir / "summary.json"

            # Reuse today's verified global_step_40 seed=300 summary if present and exact.
            if seed == 300 and m["reuse_seed300"] and not sum_path.exists():
                src_sum = m["reuse_seed300"] / "summary.json"
                if src_sum.is_file():
                    prev = json.loads(src_sum.read_text(encoding="utf-8"))
                    if prev.get("status") == "COMPLETE" and prev.get("tasks") == 40:
                        trial_dir.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(src_sum, sum_path)
                        print(f"[REUSE] {m['key']} seed=300 -> {prev['successes']}/40 (from {src_sum})", flush=True)

            if sum_path.exists():
                prev = json.loads(sum_path.read_text(encoding="utf-8"))
                if prev.get("status") == "COMPLETE" and prev.get("tasks") == 40:
                    print(f"[DONE] {m['key']} seed={seed}: {prev['successes']}/40 ({prev['official_task_success_rate']*100:.1f}%)", flush=True)
                    trial_summaries.append(prev)
                    report[m["key"]]["trials"][str(seed)] = prev
                    continue

            print(f"\n=== Running {m['key']} | test40 | seed={seed} | GPUs={args.gpus} ===", flush=True)
            ok = False
            for attempt in range(1, args.retries + 1):
                cmd = [
                    sys.executable, "-u", "-m", "ecom_rl.base_sft_grpo.eval.official_eval",
                    "--split", "test40",
                    "--model", str(m["model"]),
                    "--output", str(trial_dir),
                    "--gpus", args.gpus,
                    "--seed", str(seed),
                ]
                if m["adapter"] is not None:
                    cmd += ["--adapter", str(m["adapter"])]
                rc = subprocess.run(cmd, cwd=str(ROOT)).returncode
                if rc == 0 and sum_path.exists():
                    ok = True
                    break
                print(f"[RETRY] {m['key']} seed={seed} attempt={attempt} rc={rc}", flush=True)
                time.sleep(5)
            if not ok:
                raise RuntimeError(f"Failed {m['key']} seed={seed}")
            prev = json.loads(sum_path.read_text(encoding="utf-8"))
            trial_summaries.append(prev)
            report[m["key"]]["trials"][str(seed)] = prev

            # Write partial progress after every trial
            atomic_json(out_root / "passk_progress.json", {
                "updated_at": datetime.now().isoformat(),
                "completed_trials": {k: sorted(v["trials"].keys()) for k, v in report.items()},
            })

        report[m["key"]]["metrics"] = compute_model_metrics(trial_summaries)
        atomic_json(out_root / "passk_summary.json", {
            "updated_at": datetime.now().isoformat(),
            "split": "test40",
            "seeds": seeds,
            "gpus": args.gpus,
            "models": report,
        })
        (out_root / "passk_summary.md").write_text(render_markdown(report, seeds), encoding="utf-8")

    print("\n" + render_markdown(report, seeds), flush=True)


if __name__ == "__main__":
    main()
