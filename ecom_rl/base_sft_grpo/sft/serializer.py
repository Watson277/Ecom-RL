"""Use the installed Qwen template, with an inference-identical fixed prefix."""
from copy import deepcopy
import json

from ecom_rl.common.io import digest_json


def normalize_messages(messages):
    result = deepcopy(messages)
    calls = set()
    for m in result:
        if m["role"] not in {"system", "assistant", "user", "tool"}:
            raise ValueError("Nonpublic role in SFT history")
        m["content"] = m.get("content") or ""
        if set(m) - {"role", "content", "tool_calls", "tool_call_id"}:
            raise ValueError("Private/provider fields in SFT history")
        for call in m.get("tool_calls", []):
            if call["id"] in calls:
                raise ValueError("Duplicate tool call ID")
            calls.add(call["id"])
        if m["role"] == "tool" and m["tool_call_id"] not in calls:
            raise ValueError("Orphan tool result in SFT history")
    return result


class QwenDecisionSerializer:
    def __init__(self, tokenizer, tools, max_length=16384):
        self.tokenizer, self.tools, self.max_length = tokenizer, tools, max_length
        self.template_hash = digest_json(tokenizer.chat_template)

    def encode(self, messages, target):
        history = normalize_messages(messages)
        answer = normalize_messages([target])[0]
        if answer["role"] != "assistant":
            raise ValueError("SFT target must be one assistant decision")
        prefix = self.tokenizer.apply_chat_template(history, tools=self.tools, tokenize=False,
            add_generation_prompt=True, enable_thinking=False)
        full = self.tokenizer.apply_chat_template(history + [answer], tools=self.tools, tokenize=False,
            add_generation_prompt=False, enable_thinking=False)
        if not full.startswith(prefix):
            raise ValueError("Qwen template changed earlier history or generation prefix")
        completion = full[len(prefix):]
        if not completion.endswith("<|im_end|>\n") or "<think>" in completion or "</think>" in completion:
            raise ValueError("Invalid target boundary or thinking leaked into supervision")
        # Keep exactly the tokens used to begin generation. Boundary whitespace can
        # merge differently if the complete string is re-tokenized in one operation.
        prompt_ids = self.tokenizer.encode(prefix, add_special_tokens=False)
        target_ids = self.tokenizer.encode(completion, add_special_tokens=False)
        ids = prompt_ids + target_ids
        if self.tokenizer.decode(ids, skip_special_tokens=False) != full:
            raise ValueError("Tokenized prefix/target did not preserve the template text")
        if len(ids) > self.max_length:
            raise ValueError(f"Complete decision requires {len(ids)} tokens, budget {self.max_length}; no truncation")
        return {"input_ids": ids, "labels": [-100] * len(prompt_ids) + target_ids,
                "attention_mask": [1] * len(ids), "prompt_tokens": len(prompt_ids),
                "target_tokens": len(target_ids), "template_hash": self.template_hash}


def completion_message(decision, index):
    if decision["type"] == "text":
        return {"role": "assistant", "content": decision["content"]}
    return {"role": "assistant", "content": "", "tool_calls": [{"id": f"sft_call_{index:03d}",
        "type": "function", "function": {"name": decision["name"], "arguments": json.dumps(decision["arguments"], ensure_ascii=False)}}]}
