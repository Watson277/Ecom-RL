from copy import deepcopy
from dataclasses import dataclass, field
from typing import Callable

from tau2.agent.base_agent import AgentError, HalfDuplexAgent, is_valid_agent_history_message
from tau2.data_model.message import MultiToolMessage
from tau2.user.user_simulator_base import STOP

from ecom_rl.common.protocol import ProtocolError, parse_response, serialize_message


@dataclass(frozen=True)
class GenerationRequest:
    policy: str
    tools: tuple[dict, ...]
    messages: tuple[dict, ...]


@dataclass
class AgentState:
    messages: list = field(default_factory=list)


class TauRetailAgentAdapter(HalfDuplexAgent):
    """Backend receives public data only, including schemas rather than bound tools."""

    def __init__(self, tools, domain_policy: str, backend: Callable[[GenerationRequest], dict | str]):
        super().__init__(tools=tools, domain_policy=domain_policy)
        self.schemas = [deepcopy(tool.openai_schema) for tool in tools]
        self.backend = backend

    def get_init_state(self, message_history=None):
        history = message_history or []
        if not all(is_valid_agent_history_message(m) for m in history):
            raise AgentError("Private user/tool messages in agent history")
        return AgentState(messages=deepcopy(history))

    def generate_next_message(self, message, state):
        incoming = message.tool_messages if isinstance(message, MultiToolMessage) else [message]
        for item in incoming:
            if not is_valid_agent_history_message(item):
                raise AgentError("Message is not visible to agent")
        state.messages.extend(deepcopy(incoming))
        visible = [serialize_message(m) for m in deepcopy(state.messages)]
        calls = {call["id"]: call["name"] for item in visible for call in item.get("tool_calls", [])}
        for item in visible:
            if item["role"] == "tool":
                if item["tool_call_id"] not in calls:
                    raise AgentError("Tool response has no visible matching call")
                item["name"] = calls[item["tool_call_id"]]
        request = GenerationRequest(
            policy=self.domain_policy,
            tools=tuple(deepcopy(self.schemas)),
            messages=tuple(visible),
        )
        try:
            response = parse_response(self.backend(request), self.schemas)
        except ProtocolError as exc:
            raise AgentError(f"Invalid backend response: {exc}") from exc
        state.messages.append(response)
        return response, state

    @classmethod
    def is_stop(cls, message):
        return not message.is_tool_call() and (message.content or "").strip() == STOP

    def set_seed(self, seed):
        self.seed = seed
