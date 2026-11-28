#!/usr/bin/env python3
"""Summarize tau2-bench retail evaluation JSON reports with failure-mode breakdown."""

import json
import sys
from collections import Counter
from pathlib import Path


def resolve_report(p: Path) -> Path:
    if p.is_dir():
        return p / "results.json"
    if not p.exists() and (p.with_suffix("") / "results.json").exists():
        return p.with_suffix("") / "results.json"
    return p


def summarize(report_path: Path):
    report_path = resolve_report(report_path)
    data = json.loads(report_path.read_text(encoding="utf-8"))
    sims = data.get("simulations", [])
    total = len(sims)
    if total == 0:
        print(f"[WARN] No simulations found in {report_path}")
        return

    rewards = []
    db_pass = 0
    comm_pass = 0
    comm_total = 0
    term_reasons = Counter()
    fail_reasons = Counter()
    failed_ids = []
    msg_counts = []
    tool_error_sims = 0

    for sim in sims:
        ri = sim.get("reward_info") or {}
        r = float(ri.get("reward", 0.0))
        rewards.append(r)

        db_check = ri.get("db_check") or {}
        if db_check.get("db_match") is True:
            db_pass += 1

        comm_checks = ri.get("communicate_checks") or []
        if comm_checks:
            comm_total += 1
            if all(c.get("met", False) for c in comm_checks):
                comm_pass += 1

        term = str(sim.get("termination_reason", "unknown"))
        term_reasons[term] += 1

        msgs = sim.get("messages") or []
        msg_counts.append(len(msgs))

        has_tool_err = any(
            m.get("role") == "tool" and isinstance(m.get("content"), str) and "Error:" in m.get("content")
            for m in msgs
        )
        if has_tool_err:
            tool_error_sims += 1

        if r < 1.0 - 1e-6:
            failed_ids.append(str(sim.get("task_id")))
            db_ok = db_check.get("db_match") is True
            comm_ok = (not comm_checks) or all(c.get("met", False) for c in comm_checks)
            if "max_steps" in term.lower():
                fail_reasons["max_steps_reached"] += 1
            elif "error" in term.lower():
                fail_reasons["too_many_errors"] += 1
            elif not db_ok and not comm_ok:
                fail_reasons["both_db_and_comm_fail"] += 1
            elif not db_ok:
                fail_reasons["db_mismatch_only"] += 1
            elif not comm_ok:
                fail_reasons["communicate_info_missing_only"] += 1
            else:
                fail_reasons["other"] += 1

    passed = sum(1 for r in rewards if r >= 1.0 - 1e-6)
    acc = passed / total * 100.0
    label = report_path.parent.name if report_path.name == "results.json" else report_path.name
    print("============================================================")
    print(f"Report: {label}")
    print(f"  Total Sims:   {total}")
    print(f"  Pass^1 Acc:   {passed}/{total} ({acc:.2f}%) | Avg Reward: {sum(rewards)/total:.4f}")
    print(f"  DB Match:     {db_pass}/{total} ({db_pass/total*100:.2f}%)")
    if comm_total > 0:
        print(f"  Comm Check:   {comm_pass}/{comm_total} ({comm_pass/comm_total*100:.2f}%)")
    print(f"  Avg Messages: {sum(msg_counts)/total:.1f} | Sims w/ Tool Error: {tool_error_sims}/{total}")
    print(f"  Termination:  {dict(term_reasons)}")
    print(f"  Fail Modes:   {dict(fail_reasons)}")
    print(f"  Failed IDs ({len(failed_ids)}): {failed_ids}")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        summarize(Path(p))


def compute_pass_k_summary(report_path: Path) -> dict:
    """Compute official tau2-bench Pass^k (k=1..n) and Pass@n from multi-trial results.json."""
    import math
    from collections import defaultdict

    report_path = resolve_report(report_path)
    sims = json.loads(report_path.read_text(encoding="utf-8")).get("simulations", [])
    by_task = defaultdict(list)
    for s in sims:
        by_task[str(s["task_id"])].append(s)
    n_tasks = len(by_task)
    if not n_tasks:
        return {}
    n_trials = min(len(v) for v in by_task.values())

    def _pass_hat(c: int, n: int, k: int) -> float:
        return math.comb(c, k) / math.comb(n, k) if c >= k else 0.0

    out = {"n_tasks": n_tasks, "n_sims": len(sims), "trials": n_trials}
    for k in range(1, n_trials + 1):
        vals = [
            _pass_hat(sum(1 for s in ts if float(s["reward_info"]["reward"]) >= 0.5), len(ts), k)
            for ts in by_task.values()
        ]
        out[f"pass^{k}"] = sum(vals) / n_tasks
    out[f"pass@{n_trials}"] = (
        sum(1 for ts in by_task.values() if any(float(s["reward_info"]["reward"]) >= 0.5 for s in ts)) / n_tasks
    )
    out["consistent_all"] = sum(
        1 for ts in by_task.values() if len(ts) >= n_trials and all(float(s["reward_info"]["reward"]) >= 0.5 for s in ts)
    )
    out["never_0"] = sum(1 for ts in by_task.values() if all(float(s["reward_info"]["reward"]) < 0.5 for s in ts))
    out["flaky"] = n_tasks - out["consistent_all"] - out["never_0"]
    return out
