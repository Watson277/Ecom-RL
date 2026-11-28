"""Memory-efficient supervised causal CE loss and DDP micro-batch windowing."""
from __future__ import annotations

import torch


def target_loss(model, row: dict, device) -> torch.Tensor:
    """Microbatch=1: compute vocabulary logits ONLY at supervised assistant token positions."""
    ids = torch.tensor([row["input_ids"]], dtype=torch.long, device=device)
    labels = torch.tensor(row["labels"], dtype=torch.long, device=device)
    positions = torch.where(labels[1:] != -100)[0]
    logits = model(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        use_cache=False,
        logits_to_keep=positions,
    ).logits[0]
    return torch.nn.functional.cross_entropy(logits.float(), labels[positions + 1], reduction="mean")


def make_windows(count: int, effective_batch: int, seed: int) -> list[list[int]]:
    order = torch.randperm(count, generator=torch.Generator().manual_seed(seed)).tolist()
    return [order[i : i + effective_batch] for i in range(0, count, effective_batch)]


def local_microbatches(window: list[int], rank: int, world: int) -> list[tuple[int, bool]]:
    """All ranks execute equal backwards; final-window padding receives zero loss weight."""
    return [
        (window[i + rank] if i + rank < len(window) else window[0], i + rank < len(window))
        for i in range(0, len(window), world)
    ]
