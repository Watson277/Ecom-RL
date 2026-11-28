"""Strict wire format for model backends; native tool schemas are unchanged."""
import json
from uuid import uuid4

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError
from tau2.data_model.message import AssistantMessage, ToolCall


class ProtocolError(ValueError):
    pass


def parse_response(value: dict | str, schemas: list[dict]) -> AssistantMessage:
    try:
        if isinstance(value, str):
            def unique_keys(pairs):
                result = {}
                for key, item in pairs:
                    if key in result:
                        raise ProtocolError(f"Duplicate JSON key: {key}")
                    result[key] = item
                return result
            value = json.loads(value, object_pairs_hook=unique_keys)
        if not isinstance(value, dict):
            raise ProtocolError("Response must be a JSON object")
        kind = value.get("type")
        if kind == "text":
            if set(value) != {"type", "content"} or not isinstance(value["content"], str) or not value["content"].strip():
                raise ProtocolError("Text response requires non-empty content only")
            return AssistantMessage(role="assistant", content=value["content"])
        if kind != "tool_call" or set(value) != {"type", "name", "arguments"}:
            raise ProtocolError("Expected one text response OR one tool_call")
        functions = {schema["function"]["name"]: schema["function"] for schema in schemas}
        name = value["name"]
        if not isinstance(name, str) or name not in functions:
            raise ProtocolError(f"Unknown tool: {name}")
        arguments = value["arguments"]
        if not isinstance(arguments, dict):
            raise ProtocolError("Tool arguments must be an object")
        params = functions[name]["parameters"]
        # The schema stays native; extra kwargs are rejected before Python invocation.
        unknown = set(arguments) - set(params.get("properties", {}))
        if unknown:
            raise ProtocolError(f"Unknown arguments: {sorted(unknown)}")
        Draft202012Validator(params).validate(arguments)
        return AssistantMessage(
            role="assistant", content=None,
            tool_calls=[ToolCall(id=f"call_{uuid4().hex}", name=name, arguments=arguments)],
        )
    except ProtocolError:
        raise
    except ValidationError as exc:
        raise ProtocolError(exc.message) from exc
    except (ValueError, TypeError, KeyError) as exc:
        raise ProtocolError(str(exc)) from exc


def serialize_message(message) -> dict:
    """Expose only conversational content, never provider raw_data or Task fields."""
    result = {"role": message.role, "content": message.content}
    if message.role == "tool":
        result.update(tool_call_id=message.id, error=message.error)
    elif message.tool_calls:
        result["tool_calls"] = [
            {"id": call.id, "name": call.name, "arguments": call.arguments}
            for call in message.tool_calls
        ]
    return result
