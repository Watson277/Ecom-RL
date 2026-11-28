"""Official task transport dataset (private scenario JSON never enters policy tokenization)."""
from __future__ import annotations

import json
from pathlib import Path
import torch
from torch.utils.data import Dataset


class RetailDataset(Dataset):
    def __init__(self, data_files, tokenizer, processor=None, config=None, max_samples: int = -1):
        files = [data_files] if isinstance(data_files, str) else list(data_files)
        self.rows = []
        self.limit = int(config.max_prompt_length)
        self.pad = tokenizer.pad_token_id
        for filename in files:
            self.rows.extend(
                json.loads(line) for line in Path(filename).read_text(encoding="utf-8").splitlines() if line.strip()
            )
        if max_samples > 0:
            self.rows = self.rows[:max_samples]
        if not self.rows:
            raise ValueError("Empty Retail task pool")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        return {
            "input_ids": torch.full((self.limit,), self.pad, dtype=torch.long),
            "attention_mask": torch.zeros(self.limit, dtype=torch.long),
            "position_ids": torch.zeros(self.limit, dtype=torch.long),
            "official_task_json": json.dumps(row["official_task"], ensure_ascii=False),
            "official_split": row["split"],
            "index": index,
            "agent_name": "tau_retail_official",
            "data_source": "tau_retail_official",
        }
