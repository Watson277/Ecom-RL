"""Merge Qwen3-4B-Base LoRA + tied protocol-token adapter with dual FP32/BF16 numerical gates."""

import argparse
import gc
import gzip
import json
import os
from pathlib import Path
import shutil

import torch
import torch.nn.functional as F
from loguru import logger
from transformers import AutoModelForCausalLM, AutoTokenizer

from ecom_rl.common.protocol_tokens import protocol_token_ids, tied_token_parameter
from ecom_rl.common.io import atomic_json, sha_file
from ecom_rl.base_sft_grpo.sft.adapter import build_model
from ecom_rl.base_sft_grpo.sft.serializer import QwenDecisionSerializer

ROOT = Path(os.environ.get('ECOM_RL_ROOT', Path(__file__).resolve().parents[3])).resolve()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def collect_logits(model, prompts, device):
    out = []
    with torch.inference_mode():
        for ids in prompts:
            x = torch.tensor([ids], dtype=torch.long, device=device)
            out.append(model(input_ids=x, use_cache=False, logits_to_keep=1).logits[0, -1].float().cpu())
    return out


def kl_div_from_logits(logits_p, logits_q):
    log_p = F.log_softmax(logits_p, dim=-1)
    log_q = F.log_softmax(logits_q, dim=-1)
    p = log_p.exp()
    return float((p * (log_p - log_q)).sum().item())


def main():
    logger.remove()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/method1_sft_qwen3_4b.json")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to checkpoint-XXXX directory")
    parser.add_argument("--output", type=Path, required=True, help="Output directory for merged HF model")
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()

    config = read_json(args.config)
    ckpt = args.checkpoint.resolve()
    out_dir = args.output.resolve()
    model_dir = out_dir / "model"
    if (out_dir / "validation.json").exists():
        raise ValueError(f"Validated export already exists at {out_dir}")

    tokenizer = AutoTokenizer.from_pretrained(ROOT / config["model"], local_files_only=True)
    pids = protocol_token_ids(tokenizer)
    ds_dir = ROOT / config["dataset"]
    ds_tokens = ds_dir / "train.tokens.jsonl.gz"
    prompts = []
    if ds_tokens.is_file():
        with gzip.open(ds_tokens, "rt", encoding="utf-8") as handle:
            for idx, line in enumerate(handle):
                if idx >= 40:
                    break
                r = json.loads(line)
                prompts.append(r["input_ids"][:r["prompt_tokens"]])
    else:
        tools = read_json(ds_dir / "retail_tools.json")
        serializer = QwenDecisionSerializer(tokenizer, tools, max_length=config["max_sequence_length"])
        with gzip.open(ds_dir / "train.jsonl.gz", "rt", encoding="utf-8") as handle:
            for idx, line in enumerate(handle):
                if idx >= 40:
                    break
                item = json.loads(line)
                r = serializer.encode(item["prompt_messages"], item["completion_message"])
                prompts.append(r["input_ids"][:r["prompt_tokens"]])

    torch.cuda.set_device(args.gpu)
    device = torch.device("cuda", args.gpu)

    # 1. Load PEFT model in BF16 and record BF16 reference logits + exact protocol rows
    model = build_model(ROOT, config, device, ckpt)
    model.gradient_checkpointing_disable()
    model.eval()
    model.requires_grad_(False)
    orig_bf16 = collect_logits(model, prompts, device)
    protocol_bf16 = tied_token_parameter(model, pids).detach().to(torch.bfloat16).cpu()

    # 2. Gate A: Compare FP32 logits with SDPA on both sides of the merge.
    fp32_prompts = prompts[:16]
    model_fp32 = model.float()
    model_fp32.get_base_model().set_attn_implementation("sdpa")
    fp32_attention = model_fp32.config._attn_implementation
    orig_fp32 = collect_logits(model_fp32, fp32_prompts, device)
    merged_fp32 = model_fp32.merge_and_unload(safe_merge=True)
    merged_fp32_logits = collect_logits(merged_fp32, fp32_prompts, device)
    fp32_max_diff = max((a - b).abs().max().item() for a, b in zip(orig_fp32, merged_fp32_logits))
    fp32_top1 = sum(int(a.argmax() == b.argmax()) for a, b in zip(orig_fp32, merged_fp32_logits)) / len(fp32_prompts)

    # 3. Cast cleanly to BF16 and save standalone HF model
    merged = merged_fp32.to(torch.bfloat16)
    merged.config.use_cache = True
    end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    merged.generation_config.eos_token_id = end
    merged.generation_config.pad_token_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    out_dir.mkdir(parents=True, exist_ok=True)
    partial = out_dir / "model.partial"
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    merged.save_pretrained(partial, safe_serialization=True, max_shard_size="5GB")
    tokenizer.save_pretrained(partial)
    if (ckpt / "inference_contract.json").exists():
        shutil.copy2(ckpt / "inference_contract.json", partial / "inference_contract.json")

    del merged, merged_fp32, model_fp32, model
    gc.collect()
    torch.cuda.empty_cache()

    # 4. Gate B: Reload BF16 standalone model and verify tied head, protocol rows, top-1, and KL
    reloaded = AutoModelForCausalLM.from_pretrained(
        partial, dtype=torch.bfloat16, attn_implementation=config["attention"], local_files_only=True
    ).to(device).eval()
    tied_ok = reloaded.get_input_embeddings().weight.data_ptr() == reloaded.get_output_embeddings().weight.data_ptr()
    proto_ok = bool(torch.equal(reloaded.get_input_embeddings().weight[pids].detach().cpu(), protocol_bf16))
    after_bf16 = collect_logits(reloaded, prompts, device)
    bf16_max_diff = max((a - b).abs().max().item() for a, b in zip(orig_bf16, after_bf16))
    bf16_top1 = sum(int(a.argmax() == b.argmax()) for a, b in zip(orig_bf16, after_bf16)) / len(prompts)
    bf16_kls = [kl_div_from_logits(a, b) for a, b in zip(orig_bf16, after_bf16)]
    mean_kl = sum(bf16_kls) / len(bf16_kls)
    max_kl = max(bf16_kls)

    passed = (
        tied_ok
        and proto_ok
        and all(torch.isfinite(x).all() for x in orig_fp32 + merged_fp32_logits + orig_bf16 + after_bf16)
        and fp32_max_diff <= 0.01
        and fp32_top1 == 1.0
        and bf16_top1 >= 0.975
        and mean_kl <= 0.005
    )
    report = {
        "status": "PASS" if passed else "FAIL",
        "checkpoint": str(ckpt),
        "adapter_sha256": sha_file(ckpt / "adapter_model.safetensors"),
        "tied_head_verified": tied_ok,
        "protocol_rows_exact_bf16": proto_ok,
        "fp32_attention": fp32_attention,
        "fp32_prompts": len(fp32_prompts),
        "fp32_max_abs_logit_diff": fp32_max_diff,
        "fp32_top1_agreement": fp32_top1,
        "bf16_attention": reloaded.config._attn_implementation,
        "bf16_prompts": len(prompts),
        "bf16_max_abs_logit_diff": bf16_max_diff,
        "bf16_top1_agreement": bf16_top1,
        "bf16_mean_kl": mean_kl,
        "bf16_max_kl": max_kl,
    }
    if not passed:
        atomic_json(out_dir / "validation_failed.json", report)
        raise RuntimeError(f"Dual merge gate FAILED: {json.dumps(report)}")

    partial.rename(model_dir)
    report["model_directory"] = str(model_dir)
    report["files"] = {str(p.relative_to(model_dir)): sha_file(p) for p in sorted(model_dir.rglob("*")) if p.is_file()}
    atomic_json(out_dir / "validation.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "files"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
