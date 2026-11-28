"""Durable OpenAI-compatible HTTP client and journaled native tau2 UserSimulator / NL-Judge transport."""
from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import random
import threading
import time
from uuid import uuid4

import httpx
from tau2.data_model.message import AssistantMessage
from tau2.utils.llm_utils import to_litellm_messages

from ecom_rl.common.io import atomic_json, digest_json
from ecom_rl.common.protocol import ProtocolError, parse_response

RETAIL_AGENT_RULES = (
    "You are a retail customer service agent. Use one tool call or one customer-facing reply per turn. "
    "Follow the retail policy. Use only the public conversation and tool results for identity, orders, "
    "product variants, payment methods and costs. Establish identity and order ownership before access. "
    "For every write, present the concrete action and get explicit authorization for those details. "
    "Reconfirm after any material change. Check permitted order status, inventory and applicable costs "
    "before asking for approval. Do not invent outcomes or confuse a request with completed fulfillment. "
    "Handle all compatible requests and explain unsupported requests or constraints clearly."
)


class TeacherError(RuntimeError):
    def __init__(self, category: str, message: str):
        super().__init__(message)
        self.category = category


class RequestGate:
    """Thread-safe concurrency gate with automatic 429 cooldown throttling."""

    def __init__(self, limit: int):
        self.limit = limit
        self.active = 0
        self.cooldown = 0.0
        self.rate_limits = 0
        self.condition = threading.Condition()
        self.stopped = False

    def enter(self) -> None:
        with self.condition:
            while self.active >= self.limit or time.monotonic() < self.cooldown:
                if self.stopped:
                    raise TeacherError("RUN_ABORTED", "Run stopped before a new API request")
                self.condition.wait(timeout=0.5)
            if self.stopped:
                raise TeacherError("RUN_ABORTED", "Run stopped before a new API request")
            self.active += 1

    def leave(self) -> None:
        with self.condition:
            self.active -= 1
            self.condition.notify_all()

    def throttle(self, seconds: float) -> None:
        with self.condition:
            self.rate_limits += 1
            self.limit = max(1, self.limit // 2)
            self.cooldown = max(self.cooldown, time.monotonic() + seconds)


class TeacherClient:
    """Journaled HTTP client with exponential backoff, credential redaction, and retry budgets."""

    def __init__(self, config: dict, gate: RequestGate, *, transport=None, api_key: str | None = None):
        self.key = (
            api_key
            if api_key is not None
            else (os.environ.get("TEACHER_API_KEY") or os.environ.get("ZHIPU_API_KEY") or "")
        )
        if not self.key:
            raise TeacherError("API_ERROR", "Missing TEACHER_API_KEY / ZHIPU_API_KEY environment variable")
        base_url = (
            os.environ.get("TEACHER_BASE_URL")
            or os.environ.get("ZHIPU_API_BASE")
            or "https://open.bigmodel.cn/api/paas/v4"
        ).rstrip("/")
        if not base_url.startswith("https://") or base_url.endswith("/chat/completions"):
            raise TeacherError("API_ERROR", f"Invalid API Base URL: {base_url}")
        self.base = base_url
        self.config = config
        self.gate = gate
        self.http = httpx.Client(
            timeout=config["request_timeout_seconds"],
            transport=transport,
            follow_redirects=False,
        )

    def close(self) -> None:
        self.http.close()

    def complete(self, payload: dict, directory: str | Path) -> dict:
        directory = Path(directory)
        retries = self.config["rollout"]["max_http_retries"]
        offset = len(list(directory.glob("attempt-*.json")))
        if offset > retries:
            raise TeacherError("API_ERROR", "Persisted HTTP retry budget exhausted")
        for retry in range(retries + 1 - offset):
            path = directory / f"attempt-{offset + retry:03d}.json"
            identifier = f"ecom_{uuid4().hex}"
            value = {"request_id": identifier, "status": "STARTED", "usage_unknown": True}
            self.gate.enter()
            started = time.monotonic()
            response = None
            try:
                atomic_json(path, value)
                response = self.http.post(
                    self.base + "/chat/completions",
                    headers={"Authorization": "Bearer " + self.key},
                    json=dict(payload, request_id=identifier),
                )
            except httpx.HTTPError:
                value["status"] = "NETWORK_ERROR"
            finally:
                self.gate.leave()
            value["latency_seconds"] = time.monotonic() - started
            if response is not None:
                value["http_status"] = response.status_code
                value["status"] = "RECEIVED" if response.status_code == 200 else "HTTP_ERROR"
                if response.status_code == 200:
                    try:
                        data = response.json()
                    except ValueError:
                        atomic_json(path, value)
                        raise TeacherError("API_ERROR", "Provider returned non-JSON content") from None
                    if not isinstance(data, dict):
                        atomic_json(path, value)
                        raise TeacherError("API_ERROR", "Provider returned an invalid response envelope")
                    safe = json.loads(
                        json.dumps(
                            {k: data[k] for k in ["id", "request_id", "model", "created", "choices", "usage"] if k in data}
                        ).replace(self.key, "[REDACTED]")
                    )
                    value.update(response=safe, usage_unknown=not bool(safe.get("usage")))
                    atomic_json(path, value)
                    return safe
                if response.status_code == 429:
                    self.gate.throttle(min(30, 2 ** retry + random.random()))
            atomic_json(path, value)
            retryable = response is None or response.status_code in {408, 429, 500, 502, 503, 504}
            if not retryable or offset + retry == retries:
                raise TeacherError("API_ERROR", "HTTP request failed after retries")
            time.sleep(min(30, 2 ** retry + random.random()))
        raise AssertionError("Unreachable retry state")


def api_payload(request, config: dict, model: str, *, system_suffix: str = RETAIL_AGENT_RULES) -> dict:
    messages = [{"role": "system", "content": request.policy + "\n\n" + system_suffix}]
    for item in request.messages:
        message = {"role": item["role"], "content": item.get("content")}
        if item.get("tool_calls"):
            message["tool_calls"] = [
                {
                    "id": c["id"],
                    "type": "function",
                    "function": {"name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False)},
                }
                for c in item["tool_calls"]
            ]
        if item["role"] == "tool":
            message["tool_call_id"] = item["tool_call_id"]
        messages.append(message)
    return dict(
        config.get("api_parameters", {}),
        model=model,
        messages=messages,
        tools=list(request.tools),
        tool_choice="auto",
    )


def decode_response(data: dict, schemas) -> dict:
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate function argument")
            result[key] = value
        return result

    try:
        choices = data.get("choices") or []
        if len(choices) != 1 or choices[0].get("finish_reason") not in {"stop", "tool_calls"}:
            raise ValueError("Truncated or invalid completion")
        message = choices[0]["message"]
        calls, content = message.get("tool_calls") or [], message.get("content") or ""
        if calls:
            if len(calls) != 1 or content.strip() or calls[0].get("type") != "function" or not calls[0].get("id"):
                raise ValueError("Mixed, parallel, or unidentified tool call")
            function = calls[0]["function"]
            arguments = function["arguments"]
            if isinstance(arguments, str):
                arguments = json.loads(arguments, object_pairs_hook=unique)
            decision = {"type": "tool_call", "name": function["name"], "arguments": arguments}
        else:
            if content.strip() == "###STOP###":
                raise ValueError("Agent cannot bypass the user with a stop token")
            decision = {"type": "text", "content": content}
        parse_response(decision, list(schemas))
        return decision
    except (ValueError, TypeError, KeyError, AttributeError, ProtocolError):
        raise TeacherError("MODEL_FAILURE", "Teacher output violated the completion or native tool protocol") from None


def validate_assertions(text: str, expected: list[str]) -> None:
    data = json.loads(text)
    results = data.get("results") if isinstance(data, dict) else None
    if not isinstance(results, list) or len(results) != len(expected):
        raise ValueError("NL judge omitted assertions; empty results cannot pass")
    if Counter(r.get("expectedOutcome") for r in results) != Counter(expected):
        raise ValueError("NL judge assertion coverage differs")
    if any(type(r.get("metExpectation")) is not bool or not isinstance(r.get("reasoning"), str) for r in results):
        raise ValueError("NL judge invalid boolean/reasoning")


class NativeTransport:
    """Journaled adapter mapping tau2 UserSimulator / NL Judge generate() to TeacherClient."""

    def __init__(self, client: TeacherClient, config: dict, directory: str | Path):
        self.client = client
        self.config = config
        self.directory = Path(directory)
        self.expected: list[str] = []
        self.calls = 0

    def generate(self, *, model, messages, tools=None, call_name=None, **kwargs):
        if tools:
            raise ValueError("Retail native user transport must have no user tools")
        role = "judge" if call_name == "nl_assertions_eval" else "user"
        selected_model = self.config["nl_judge_model" if role == "judge" else "user_model"]
        payload = dict(
            self.config["api_parameters"],
            model=selected_model,
            messages=to_litellm_messages(messages),
        )
        if role == "judge":
            payload["response_format"] = {"type": "json_object"}
        signature = digest_json({"role": role, "payload": payload})
        folder = self.directory / role / signature
        request_path = folder / "request.json"
        if request_path.exists() and json.loads(request_path.read_text(encoding="utf-8"))["sha256"] != signature:
            raise ValueError("API request cache drift")
        atomic_json(request_path, {"sha256": signature, "payload": payload})
        attempts = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("attempt-*.json"))]
        received = next((r["response"] for r in reversed(attempts) if r.get("status") == "RECEIVED" and "response" in r), None)
        if received is None:
            used = sum(1 for _ in self.directory.parent.parent.glob("*/api/*/*/attempt-*.json"))
            if used + self.config["rollout"]["max_http_retries"] + 1 > self.config["max_http_attempts_per_worker"]:
                raise TeacherError("API_ERROR", "Worker HTTP attempt budget exhausted")
            received = self.client.complete(payload, folder)
            self.calls += 1
        choices = received.get("choices") or []
        if len(choices) != 1 or choices[0].get("finish_reason") != "stop":
            raise ValueError("Native user/judge response truncated or invalid")
        message = choices[0].get("message", {})
        text = message.get("content")
        if not isinstance(text, str) or not text.strip() or message.get("tool_calls"):
            raise ValueError("Native user/judge response must be visible text")
        if role == "judge":
            validate_assertions(text, self.expected)
        return AssistantMessage(role="assistant", content=text, usage=received.get("usage"), raw_data=received)


class BoundedNativeTransport(NativeTransport):
    """Retries malformed JSON / truncated NL-judge responses once while preserving audit trail."""

    def generate(self, *, model, messages, tools=None, call_name=None, **kwargs):
        for validation_attempt in range(2):
            try:
                return super().generate(model=model, messages=messages, tools=tools, call_name=call_name, **kwargs)
            except ValueError as exc:
                allowed = isinstance(exc, json.JSONDecodeError) or str(exc).startswith(
                    ("NL judge ", "Native user/judge response")
                )
                if not allowed:
                    raise
                role = "judge" if call_name == "nl_assertions_eval" else "user"
                payload = dict(
                    self.config["api_parameters"],
                    model=self.config["nl_judge_model" if role == "judge" else "user_model"],
                    messages=to_litellm_messages(messages),
                )
                if role == "judge":
                    payload["response_format"] = {"type": "json_object"}
                folder = self.directory / role / digest_json({"role": role, "payload": payload})
                candidates = [(p, json.loads(p.read_text(encoding="utf-8"))) for p in sorted(folder.glob("attempt-*.json"))]
                bad = next(((p, o) for p, o in reversed(candidates) if o.get("status") == "RECEIVED" and "response" in o), None)
                if bad is None:
                    raise
                path, record = bad
                record.update(
                    status="REJECTED_NATIVE_RESPONSE",
                    prior_status="RECEIVED",
                    validation_error=type(exc).__name__,
                    validation_attempt=validation_attempt + 1,
                )
                atomic_json(path, record)
                if validation_attempt == 1:
                    raise
