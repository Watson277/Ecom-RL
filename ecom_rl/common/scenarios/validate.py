"""Reference validation and independent desired-outcome checks."""
from collections import Counter
from copy import deepcopy
import math

from tau2.domains.retail.data_model import Order, User, Variant
from tau2.domains.retail.environment import get_environment

from ecom_rl.common.protocol import parse_response
from ecom_rl.common.scenarios.families import CASES
from ecom_rl.common.scenarios.generator import public_catalog
from ecom_rl.common.tau.evaluator_adapter import validate_criteria
from ecom_rl.common.io import digest_json


def validate_scenario(scenario, manifest, config, splits):
    meta, task = scenario.metadata, scenario.task
    if meta.generator_version != config["generator_version"] or meta.config_hash != digest_json(config):
        raise ValueError("Generator configuration drift")
    if meta.source != "procedural_native_public_catalog" or meta.source_hashes != manifest["hashes"]:
        raise ValueError("Native provenance drift")
    if meta.seed != config["seeds"][meta.split]:
        raise ValueError("Scenario seed does not belong to its declared split")
    if meta.family not in CASES or meta.case not in CASES[meta.family]:
        raise ValueError("Unknown family/case")
    prefix = f"synth_v1_{meta.split}_{meta.family}_{meta.case}_"
    if task.id != prefix + meta.lineage_id[:12]:
        raise ValueError("Task identity/provenance mismatch")
    if meta.parent_train_task_id is not None:
        allowed = splits["official_train_work"] if meta.split == "synthetic_train" else splits["official_dev"]
        if meta.parent_train_task_id not in allowed:
            raise ValueError("Parent task leaked across frozen splits")
    expected_quarantine = "native_mixed_variant_assignment" if meta.case == "mixed_targets_quarantine" else None
    if meta.expected_quarantine != expected_quarantine:
        raise ValueError("Invalid quarantine declaration")
    validate_criteria(task)
    state = task.initial_state
    if state is None or state.initialization_data is None or state.initialization_actions or state.message_history:
        raise ValueError("Procedural scenario requires data-only native initialization")
    patch = state.initialization_data.agent_data
    if patch is None or set(patch) != {"users", "orders", "products"} or state.initialization_data.user_data is not None:
        raise ValueError("Invalid synthetic DB patch")
    base = public_catalog()
    if set(patch["users"]) != set(meta.new_user_ids) or set(patch["orders"]) != set(meta.new_order_ids):
        raise ValueError("Synthetic entity manifest mismatch")
    if set(patch["users"]) & set(base.users) or set(patch["orders"]) & set(base.orders):
        raise ValueError("Synthetic scenario overwrites an official entity")
    if not set(patch["products"]) <= set(base.products):
        raise ValueError("Synthetic variants must reuse the native product types")
    variants = {}
    for pid, update in patch["products"].items():
        if set(update) != {"variants"}:
            raise ValueError("Only adding native variants is permitted")
        for iid, raw in update["variants"].items():
            variant = Variant.model_validate(raw)
            if iid != variant.item_id or iid in variants or any(iid in p.variants for p in base.products.values()):
                raise ValueError("Variant ID collision or mismatch")
            if set(variant.options) != set(next(iter(base.products[pid].variants.values())).options):
                raise ValueError("Variant option keys differ from the native product")
            if not math.isfinite(variant.price) or variant.price <= 0:
                raise ValueError("Invalid variant price")
            variants[iid] = (pid, variant)
    if set(variants) != set(meta.new_item_ids):
        raise ValueError("Synthetic item manifest mismatch")
    users = {key: User.model_validate(value) for key, value in patch["users"].items()}
    orders = {key: Order.model_validate(value) for key, value in patch["orders"].items()}
    for uid, user in users.items():
        if uid != user.user_id or any(key != method.id for key, method in user.payment_methods.items()):
            raise ValueError("User/payment ID mismatch")
        if len(user.orders) != len(set(user.orders)):
            raise ValueError("Duplicate order ownership reference")
        if any(order not in orders or orders[order].user_id != uid for order in user.orders):
            raise ValueError("User/order ownership reference mismatch")
        for method in user.payment_methods.values():
            if method.source == "gift_card" and (not math.isfinite(method.balance) or method.balance < 0):
                raise ValueError("Invalid gift card balance")
    for oid, order in orders.items():
        if oid != order.order_id or order.user_id not in users or oid not in users[order.user_id].orders:
            raise ValueError("Order/user reference mismatch")
        for item in order.items:
            if item.item_id not in variants:
                raise ValueError("Order item is outside the generated variant set")
            pid, variant = variants[item.item_id]
            if item.product_id != pid or item.name != base.products[pid].name or item.options != variant.options or item.price != variant.price:
                raise ValueError("Order item/product/variant reference mismatch")
        quantities = Counter(i.item_id for i in order.items)
        for fulfillment in order.fulfillments:
            if Counter(fulfillment.item_ids) - quantities:
                raise ValueError("Fulfillment references absent items")
        for payment in order.payment_history:
            if payment.payment_method_id not in users[order.user_id].payment_methods or not math.isfinite(payment.amount) or payment.amount < 0:
                raise ValueError("Invalid payment ownership/amount")
        total = round(sum(i.price for i in order.items), 2)
        if len(order.payment_history) != 1 or not math.isclose(order.payment_history[0].amount, total, abs_tol=1e-8):
            raise ValueError("Initial order payment does not match item total")
    plan = scenario.user_plan
    customer = users.get(plan.user_id)
    if customer is None or customer.email != plan.email or customer.name.first_name != plan.first_name or customer.name.last_name != plan.last_name or customer.address.zip != plan.zip:
        raise ValueError("Private user identity is inconsistent with initial DB")
    schemas = [t.openai_schema for t in get_environment().get_tools()]
    for action in task.evaluation_criteria.actions or []:
        if action.requestor != "assistant":
            raise ValueError("M2 targets must be agent actions")
        parse_response({"type": "tool_call", "name": action.name, "arguments": action.arguments}, schemas)


def initialized_environment(task):
    env = get_environment()
    initial = task.initial_state
    env.set_state(deepcopy(initial.initialization_data) if initial else None,
        deepcopy(initial.initialization_actions) if initial else None,
        deepcopy(initial.message_history or []) if initial else [], strict=True)
    return env


def equivalent(actual, expected):
    if isinstance(expected, bool):
        return actual is expected
    if isinstance(expected, (int, float)):
        return isinstance(actual, (int, float)) and math.isclose(actual, expected, rel_tol=0, abs_tol=1e-6)
    if isinstance(expected, dict):
        return isinstance(actual, dict) and set(actual) == set(expected) and all(equivalent(actual[k], v) for k, v in expected.items())
    if isinstance(expected, list):
        return isinstance(actual, list) and len(actual) == len(expected) and all(equivalent(a, b) for a, b in zip(actual, expected))
    return actual == expected


def goal_errors(scenario, final_environment):
    """Compare semantic desired fields; never derive these by running gold actions."""
    errors = []
    if scenario.goal.unchanged and initialized_environment(scenario.task).get_db_hash() != final_environment.get_db_hash():
        errors.append("Expected unchanged initialized DB")
    db = final_environment.tools.db.model_dump()
    for kind, targets in [("orders", scenario.goal.order_fields), ("users", scenario.goal.user_fields)]:
        for entity_id, fields in targets.items():
            for path, expected in fields.items():
                actual = db[kind][entity_id]
                for key in path.split("."):
                    actual = actual.get(key) if isinstance(actual, dict) else None
                if not equivalent(actual, expected):
                    errors.append(f"{kind}.{entity_id}.{path}: desired outcome mismatch")
    for oid, expected in scenario.goal.item_fields.items():
        if not equivalent(db["orders"][oid]["items"], expected):
            errors.append(f"orders.{oid}.items: desired item price/options/quantity mismatch")
    return errors
