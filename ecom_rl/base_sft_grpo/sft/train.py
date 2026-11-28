"""3-GPU DDP LoRA + tied FP32 protocol-token SFT for Qwen3-4B-Base (Non-CoT)."""

import argparse
from contextlib import nullcontext
from datetime import timedelta
import gzip
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from loguru import logger
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from ecom_rl.common.protocol_tokens import PROTOCOL_TOKENS, protocol_token_ids, tied_token_parameter
from ecom_rl.common.io import atomic_json, digest_json, sha_file
from ecom_rl.base_sft_grpo.sft.data import local_microbatches, make_windows, target_loss
from ecom_rl.base_sft_grpo.sft.adapter import build_model, discover_checkpoint, make_optimizer, restore_adapter_exact, restore_rng, rng_state, sha_file_tensor
from ecom_rl.base_sft_grpo.sft.serializer import QwenDecisionSerializer

ROOT = Path(os.environ.get('ECOM_RL_ROOT', Path(__file__).resolve().parents[3])).resolve()
DEFAULT_CONFIG = ROOT / "configs/method1_sft_qwen3_4b.json"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def verify_and_load(config):
    model_dir = Path(config["model"]) if Path(config["model"]).is_absolute() else (ROOT / config["model"])
    model_files = {}
    if config.get("model_manifest") and (ROOT / config["model_manifest"]).is_file():
        model_manifest = read_json(ROOT / config["model_manifest"])
        for entry in model_manifest.get("files", []):
            name, checksum = entry["Path"], entry["Sha256"]
            if (model_dir / name).is_file() and sha_file(model_dir / name) != checksum:
                raise ValueError(f"Base model file changed: {name}")
            model_files[name] = checksum

    dataset = Path(config["dataset"]) if Path(config["dataset"]).is_absolute() else (ROOT / config["dataset"])
    manifest_path = dataset / "manifest.json" if (dataset / "manifest.json").is_file() else (dataset.parent / "manifest.json")
    report_path = dataset / "report.json"
    ds_manifest = read_json(manifest_path)
    ds_report = read_json(report_path)
    if ds_report.get("status") != "COMPLETE" or ds_report.get("episodes", 0) < 100:
        raise ValueError(f"SFT dataset not ready: status={ds_report.get('status')}, episodes={ds_report.get('episodes')}")
    for name, expected in ds_report.get("files", {}).items():
        if (dataset / name).is_file() and sha_file(dataset / name) != expected:
            raise ValueError(f"Dataset file checksum mismatch: {name}")

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tools = read_json(dataset / "retail_tools.json")
    if len(tools) != config["tool_count"]:
        raise ValueError(f"Expected {config['tool_count']} tools, got {len(tools)}")

    rows = []
    weighting = config.get("weighting", "sqrt")
    tok_cache = dataset / "train.tokens.jsonl.gz"
    if tok_cache.is_file():
        stream_iter = (json.loads(line) for line in gzip.open(tok_cache, "rt", encoding="utf-8"))
    else:
        serializer = QwenDecisionSerializer(tokenizer, tools, max_length=config["max_sequence_length"])
        raw_gz = dataset / "train.jsonl.gz"
        raw_plain = dataset / "train.jsonl"
        src_handle = gzip.open(raw_gz, "rt", encoding="utf-8") if raw_gz.is_file() else raw_plain.open("r", encoding="utf-8")
        def _tokenize_iter():
            with src_handle as fh:
                for line in fh:
                    item = json.loads(line)
                    enc = serializer.encode(item["prompt_messages"], item["completion_message"])
                    enc.update({k: item[k] for k in ("episode_id", "step_id", "weight", "sqrt_weight") if k in item})
                    yield enc
        stream_iter = _tokenize_iter()
    for row in stream_iter:
        ids = row["input_ids"]
        split = row["prompt_tokens"]
        if (not 0 < split < len(ids) <= config["max_sequence_length"]
                or len(ids) != len(row["labels"])
                or row["labels"][:split] != [-100] * split
                or row["labels"][split:] != ids[split:]):
            raise ValueError(f"Invalid SFT sample {row.get('episode_id')}/{row.get('step_id')}")
        if weighting == "sqrt":
            row["_train_weight"] = float(row.get("sqrt_weight", 1.0 / math.sqrt(max(1, row.get("episode_decisions", 1)))))
        elif weighting == "uniform":
            row["_train_weight"] = 1.0
        else:
            row["_train_weight"] = float(row["weight"])
        rows.append(row)

    provenance = {
        "config": config,
        "model_files": model_files,
        "dataset_manifest_sha256": sha_file(manifest_path),
        "dataset_report_sha256": sha_file(report_path),
        "dataset_files": ds_report["files"],
        "episodes": ds_report["episodes"],
        "decisions": len(rows),
        "template_sha256": digest_json(tokenizer.chat_template),
        "student_system_suffix": ds_manifest["student_system_suffix"],
        "protocol_token_ids": protocol_token_ids(tokenizer),
        "script_sha256": sha_file(Path(__file__)),
    }
    inference = {
        "model": config["model"],
        "non_cot": True,
        "enable_thinking": False,
        "student_system_suffix": ds_manifest["student_system_suffix"],
        "tools": tools,
        "chat_template": tokenizer.chat_template,
        "max_sequence_length": config["max_sequence_length"],
        "max_new_tokens": config["max_new_tokens"],
        "protocol_tokens": list(PROTOCOL_TOKENS),
        "protocol_token_ids": protocol_token_ids(tokenizer),
    }
    return rows, tokenizer, provenance, inference


def save_checkpoint(folder, step, raw_model, tokenizer, optimizer, schedule, provenance, inference):
    checkpoint = folder / f"checkpoint-{step:04d}"
    temporary = folder / f".checkpoint-{step:04d}.partial"
    if temporary.exists():
        import shutil
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True, exist_ok=False)
    raw_model.save_pretrained(temporary, safe_serialization=True)
    tokenizer.save_pretrained(temporary)
    atomic_json(temporary / "inference_contract.json", inference)
    torch.save({
        "step": step,
        "optimizer": optimizer.state_dict(),
        "scheduler": schedule.state_dict(),
        "rng": rng_state(),
        "provenance": provenance,
    }, temporary / "training_state.pt")
    files = {p.name: sha_file(p) for p in temporary.iterdir() if p.is_file() and p.name != "complete.json"}
    atomic_json(temporary / "complete.json", {
        "step": step,
        "provenance": provenance,
        "adapter_sha256": files["adapter_model.safetensors"],
        "state_sha256": files["training_state.pt"],
        "files": files,
    })
    temporary.rename(checkpoint)
    atomic_json(folder / "latest.json", {"step": step, "checkpoint": checkpoint.name})


def run_ddp(config, *, smoke=False):
    logger.remove()
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if not smoke and world != config["world_size"]:
        raise ValueError(f"Expected world_size={config['world_size']}, got {world}")
    if config["micro_batch"] != 1 or config["effective_batch"] % world != 0:
        raise ValueError("effective_batch must be divisible by world_size with micro_batch=1")

    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    if world > 1:
        dist.init_process_group("nccl", timeout=timedelta(hours=4))

    folder = ROOT / config["output"]
    if rank == 0:
        folder.mkdir(parents=True, exist_ok=True)
    if world > 1:
        dist.barrier()

    rows, tokenizer, provenance, inference = verify_and_load(config)
    random.seed(config["seed"] + rank)
    np.random.seed((config["seed"] + rank) % (2**32))
    torch.manual_seed(config["seed"] + rank)
    torch.cuda.manual_seed(config["seed"] + rank)

    if smoke:
        # Quick single-rank check on longest sequence + protocol token gradient flow
        if rank == 0:
            longest = max(rows, key=lambda r: len(r["input_ids"]))
            model = build_model(ROOT, config, device, None)
            ids = provenance["protocol_token_ids"]
            master = tied_token_parameter(model, ids)
            before = master.detach().clone()
            opt = make_optimizer(model, config, ids)
            model.train()
            opt.zero_grad(set_to_none=True)
            loss = target_loss(model, longest, device)
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), config["max_grad_norm"])
            opt.step()
            delta = (master.detach() - before).norm(dim=1)
            peak_gib = torch.cuda.max_memory_reserved(device) / (2**30)
            print(json.dumps({
                "smoke": "PASS",
                "longest_seq": len(longest["input_ids"]),
                "loss": float(loss.detach().item()),
                "grad_norm": float(gnorm.item()),
                "protocol_delta_min": float(delta.min().item()),
                "peak_reserved_gib": round(peak_gib, 3),
            }), flush=True)
        if world > 1:
            dist.destroy_process_group()
        return

    status_path = folder / "status.json"
    if status_path.exists() and read_json(status_path).get("status") == "COMPLETE":
        raise ValueError("SFT run already COMPLETE")
    manifest_path = folder / "manifest.json"
    if manifest_path.exists() and read_json(manifest_path) != provenance:
        raise ValueError("SFT run provenance changed; use a new run_id")
    if rank == 0:
        atomic_json(manifest_path, provenance)

    step, adapter = discover_checkpoint(folder)
    if adapter:
        meta = read_json(adapter / "complete.json")
        if meta["provenance"] != provenance:
            raise ValueError("Checkpoint provenance differs")
        for name, checksum in meta["files"].items():
            if sha_file(adapter / name) != checksum:
                raise ValueError(f"Checkpoint file modified: {name}")

    windows = [
        indices
        for epoch in range(config["epochs"])
        for indices in make_windows(len(rows), config["effective_batch"], config["seed"] + epoch)
    ]
    total_steps = len(windows)
    save_every = int(config.get("save_every_steps", 150))
    save_steps = set(range(save_every, total_steps, save_every))
    # Also save at each epoch boundary and final step
    steps_per_epoch = math.ceil(len(rows) / config["effective_batch"])
    for ep in range(1, config["epochs"] + 1):
        save_steps.add(min(total_steps, ep * steps_per_epoch))
    save_steps.add(total_steps)

    raw_model = build_model(ROOT, config, device, adapter)
    ids = provenance["protocol_token_ids"]
    optimizer = make_optimizer(raw_model, config, ids)
    warmup_steps = math.ceil(total_steps * config["warmup_ratio"])
    schedule = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    if adapter:
        state = torch.load(adapter / "training_state.pt", map_location="cpu", weights_only=False)
        if state["step"] != step:
            raise ValueError("Checkpoint step mismatch")
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["scheduler"])
        restore_rng(state["rng"])
    elif rank == 0:
        save_checkpoint(folder, 0, raw_model, tokenizer, optimizer, schedule, provenance, inference)
    if world > 1:
        dist.barrier()

    model = DDP(raw_model, device_ids=[local], broadcast_buffers=False, find_unused_parameters=False) if world > 1 else raw_model
    model.train()
    metrics_file = folder / "metrics.jsonl"
    t0 = time.monotonic()

    if rank == 0:
        print(f"Starting Qwen3-4B-Base SFT: world={world}, rows={len(rows)}, total_steps={total_steps}, resume_step={step}, save_steps={sorted(save_steps)}", flush=True)

    for idx in range(step, total_steps):
        window = windows[idx]
        total_weight = sum(rows[i]["_train_weight"] for i in window)
        pairs = local_microbatches(window, rank, world)
        optimizer.zero_grad(set_to_none=True)
        local_loss = torch.zeros((), device=device)
        for pos, (sample_idx, active) in enumerate(pairs):
            sync_ctx = model.no_sync() if (world > 1 and pos < len(pairs) - 1) else nullcontext()
            with sync_ctx:
                row = rows[sample_idx]
                # DDP averages gradients across world ranks, so scale by world to preserve exact weighted sum.
                scale = (row["_train_weight"] / total_weight) * world if active else 0.0
                loss = target_loss(model, row, device) * scale
                loss.backward()
                if active:
                    local_loss += loss.detach() / world
        if world > 1:
            dist.all_reduce(local_loss, op=dist.ReduceOp.SUM)
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), config["max_grad_norm"])
        if not torch.isfinite(local_loss) or not torch.isfinite(gnorm):
            raise ValueError(f"Nonfinite loss/grad at step {idx + 1}")
        optimizer.step()
        schedule.step()
        cur_step = idx + 1

        if rank == 0:
            peak_gib = torch.cuda.max_memory_reserved(device) / (2**30)
            rec = {
                "step": cur_step,
                "total_steps": total_steps,
                "samples": len(window),
                "loss": float(local_loss.item()),
                "grad_norm": float(gnorm.item()),
                "lr": [float(g["lr"]) for g in optimizer.param_groups],
                "peak_reserved_gib": round(peak_gib, 3),
                "elapsed_sec": round(time.monotonic() - t0, 1),
            }
            with metrics_file.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec) + "\n")
            if cur_step <= 5 or cur_step % 25 == 0 or cur_step in save_steps:
                print(
                    f"[step {cur_step:4d}/{total_steps}] loss={rec['loss']:.4f} "
                    f"gnorm={rec['grad_norm']:.3f} lr={rec['lr'][0]:.2e} peak={rec['peak_reserved_gib']:.2f}GiB",
                    flush=True,
                )
            if cur_step in save_steps:
                save_checkpoint(folder, cur_step, raw_model, tokenizer, optimizer, schedule, provenance, inference)
        if world > 1 and cur_step in save_steps:
            dist.barrier()

    if rank == 0:
        atomic_json(status_path, {
            "status": "COMPLETE",
            "final_step": total_steps,
            "save_steps": sorted(save_steps),
            "elapsed_sec": round(time.monotonic() - t0, 1),
        })
        print(f"SFT_COMPLETE final_step={total_steps}", flush=True)
    if world > 1:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run_ddp(read_json(args.config), smoke=args.smoke)


if __name__ == "__main__":
    main()
