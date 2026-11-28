from copy import deepcopy

from tau2.domains.retail.environment import get_environment


def export_native_schema() -> dict:
    env = get_environment()
    return {
        "domain": "retail",
        "policy": env.get_policy(),
        "tools": deepcopy([tool.openai_schema for tool in env.get_tools()]),
    }
