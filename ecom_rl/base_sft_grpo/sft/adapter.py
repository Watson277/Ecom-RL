"""LoRA + tied FP32 protocol-token model builder, optimizer, and exact checkpoint recovery."""
from __future__ import annotations

import hashlib
from pathlib import Path
import random

import numpy as np
import torch
from peft.utils.save_and_load import (
    get_peft_model_state_dict,
    load_peft_weights,
    set_peft_model_state_dict,
)
from transformers import AutoModelForCausalLM, AutoTokenizer

from ecom_rl.common.protocol_tokens import (
    PROTOCOL_TOKENS,
    build_protocol_adapter,
    protocol_token_ids,
    tied_token_parameter,
)


def sha_file_tensor(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()


def rng_state() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
    }


def restore_rng(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state(state["cuda"])


def discover_checkpoint(folder: str | Path) -> tuple[int, Path | None]:
    folder = Path(folder)
    candidates = []
    for p in folder.glob("checkpoint-*"):
        if p.is_dir() and (p / "complete.json").is_file():
            try:
                step = int(p.name.split("-")[-1])
            except ValueError:
                continue
            candidates.append((step, p))
    if not candidates:
        return 0, None
    candidates.sort(key=lambda x: x[0])
    return candidates[-1]


def restore_adapter_exact(model, adapter: str | Path) -> None:
    state = load_peft_weights(str(Path(adapter)), device="cpu")
    current = get_peft_model_state_dict(model)
    if set(state) != set(current):
        raise ValueError("Recovery adapter parameter names differ")
    result = set_peft_model_state_dict(model, dict(state))
    if result.unexpected_keys:
        raise ValueError("Unexpected recovery parameters")
    restored = get_peft_model_state_dict(model)
    for name, value in state.items():
        actual = restored[name].detach().cpu()
        if actual.dtype != value.dtype or not torch.equal(actual, value):
            raise ValueError("Recovery lost parameter precision: " + name)


def build_model(root: str | Path, config: dict, device, adapter: str | Path | None = None):
    model_path = Path(config["model"])
    if not model_path.is_absolute():
        model_path = Path(root) / model_path
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if list(PROTOCOL_TOKENS) != config["protocol"]["tokens"]:
        raise ValueError("Configured protocol token list differs")
    base = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        attn_implementation=config["attention"],
    ).to(device)
    model = build_protocol_adapter(base, config["lora"], protocol_token_ids(tokenizer))
    if adapter is not None:
        restore_adapter_exact(model, adapter)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    return model


def make_optimizer(model, config: dict, token_ids: list[int]) -> torch.optim.AdamW:
    token_parameter = tied_token_parameter(model, token_ids)
    if token_parameter.dtype != torch.float32:
        raise ValueError("Protocol rows must use an FP32 master parameter")
    lora = [p for p in model.parameters() if p.requires_grad and p is not token_parameter]
    return torch.optim.AdamW(
        [
            {"params": lora, "lr": config["learning_rate"], "weight_decay": config["weight_decay"]},
            {"params": [token_parameter], "lr": config["protocol"]["learning_rate"], "weight_decay": 0.0},
        ]
    )
