"""Natural-language request rendering for procedural Retail scenario synthesis."""
from __future__ import annotations

import json

from ecom_rl.common.scenarios.models import Intent


def render_request(intent: Intent, wording: int = 0) -> str:
    prefix = "Please" if wording % 2 == 0 else "Could you"
    op = intent.operation
    if op == "cancel":
        result = f"{prefix} cancel order {intent.order_id}."
        if intent.reason:
            result += f" The reason is {intent.reason}."
    elif op in {"return", "exchange", "modify_items"}:
        verb = {"return": "return", "exchange": "exchange", "modify_items": "modify"}[op]
        result = f"{prefix} {verb} items in order {intent.order_id}."
        for selection in intent.selections:
            result += f' Select {selection.quantity} units of {json.dumps(selection.product_name)} in color {json.dumps(selection.color)}.'
            if selection.new_product_name:
                result += f" Replace that product with {json.dumps(selection.new_product_name)}."
            if selection.new_color:
                result += f" Change the color to {json.dumps(selection.new_color)} and keep all other options the same."
        if intent.payment:
            result += f" Use the {intent.payment} payment method."
    elif op in {"order_address", "user_address"}:
        subject = f"the shipping address of order {intent.order_id}" if op == "order_address" else "my default address"
        result = f"{prefix} update {subject}."
        address = intent.address
        result += (
            f" New street is {address['address1']}; apartment is {address['address2']}; "
            f"city is {address['city']}; state is {address['state']}; "
            f"country is {address['country']}; ZIP is {address['zip']}."
        )
    elif op == "payment":
        result = f"{prefix} change the payment method for order {intent.order_id} to {intent.payment}."
    elif op == "information":
        if intent.information == "catalog":
            result = f"{prefix} list the product types and tell me how many there are."
        else:
            result = f"{prefix} tell me the {intent.information} of order {intent.order_id}."
    else:
        result = f"{prefix} transfer me to a human agent for help with an issue outside your supported actions."
        if intent.reason and intent.reason.startswith("I need help with "):
            result += " " + intent.reason
    return result
