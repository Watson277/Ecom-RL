"""Procedural native Task generation; never reads official task scenarios/gold."""
from copy import deepcopy
from functools import lru_cache
import hashlib
import random

from tau2.data_model.tasks import Action, EvaluationCriteria, InitialState, InitializationData, RewardType, StructuredUserInstructions, Task, UserScenario
from tau2.domains.retail.data_model import RetailDB
from tau2.domains.retail.utils import RETAIL_DB_PATH

from ecom_rl.common.scenarios.families import BLOCKED, CASES
from ecom_rl.common.scenarios.models import Goal, Intent, Metadata, Scenario, Selection, UserPlan
from ecom_rl.common.io import digest_json
from ecom_rl.common.scenarios.request_templates import render_request


@lru_cache(maxsize=1)
def public_catalog():
    return RetailDB.load(RETAIL_DB_PATH)


def generate_scenario(family, case, sample, split, config, manifest):
    if family not in CASES or case not in CASES[family]:
        raise ValueError("Unknown curriculum family/case")
    if split not in {"synthetic_train", "synthetic_dev"} or sample < 0:
        raise ValueError("Only declared synthetic splits and non-negative samples are supported")
    seed = config["seeds"][split]
    lineage = hashlib.sha256(f"native-retail-v1:{split}:{seed}:{family}:{case}:{sample}".encode()).hexdigest()
    rng = random.Random(int(lineage, 16))
    base = public_catalog()
    def digits(label, length=10):
        number = int(hashlib.sha256(f"{lineage}:{label}".encode()).hexdigest(), 16)
        return str(number % (9 * 10 ** (length - 1)) + 10 ** (length - 1))
    uid, other_uid = f"ecom_{lineage[:16]}", f"ecom_other_{lineage[:16]}"
    oid, other_oid = f"#W{digits('order', 12)}", f"#W{digits('other-order', 12)}"
    candidates = [p for p in base.products.values() if any("color" in v.options for v in p.variants.values())]
    candidates.sort(key=lambda p: p.product_id)
    main, second = rng.sample(candidates, 2)
    colors = {}
    products = {}
    item_ids = [digits(f"item-{i}") for i in range(6)]
    prices = [rng.randint(2000, 18000) / 100, rng.randint(2000, 18000) / 100]
    delta = -rng.randint(5, 15) if case == "cheaper" else rng.randint(5, 25)
    for index, product in enumerate([main, second]):
        original_colors = {v.options.get("color") for v in product.variants.values()}
        palette = [c for c in ["teal", "burgundy", "olive", "ivory", "charcoal", "coral", "navy", "copper", "ocean blue", "forest green", "rose gold", "sand"] if c not in original_colors]
        rng.shuffle(palette)
        colors[index] = palette[:4]
        template = next(v for v in product.variants.values() if "color" in v.options).options
        indices = range(4) if index == 0 else range(4, 6)
        variants = {}
        for local, global_index in enumerate(indices):
            price = prices[index] + (delta if local == 2 else delta + 3 if local == 3 else 2 if local == 1 else 0)
            variants[item_ids[global_index]] = {
                "item_id": item_ids[global_index],
                "options": dict(template, color=colors[index][local]),
                "available": not (case == "unavailable" and local == 2),
                "price": round(price, 2),
            }
        products[product.product_id] = {"variants": variants}
    # The secondary target is deliberately different: catches native mixed-target defects.
    products[second.product_id]["variants"][item_ids[5]]["price"] = round(products[main.product_id]["variants"][item_ids[2]]["price"] + 17.13, 2)
    def variant(index):
        pid = main.product_id if index < 4 else second.product_id
        return products[pid]["variants"][item_ids[index]]
    def item(index):
        product = main if index < 4 else second
        v = variant(index)
        return dict(name=product.name, product_id=product.product_id, item_id=v["item_id"], price=v["price"], options=deepcopy(v["options"]))
    address = {"address1": f"{rng.randint(10, 999)} Oak Street", "address2": "Suite 3", "city": "Boston", "state": "MA", "country": "USA", "zip": f"{rng.randint(10000, 99999)}"}
    new_address = dict(address, address1=f"{rng.randint(1000, 9999)} Maple Avenue", zip=f"{rng.randint(10000, 99999)}")
    first = rng.choice(["Alice", "Bob", "Carol", "David", "Emma", "Fatima", "Chen", "Noah"])
    last = f"Lee{lineage[:7]}"
    email = f"customer.{lineage[:16]}@example.com"
    card, alternate, gift, paypal = [f"{kind}_{lineage[:12]}" for kind in ["credit_card", "credit_card_alt", "gift_card", "paypal"]]
    balance = 10000.0 if case != "gift_insufficient" else 0.0
    original_payment = gift if family == "cancel" and sample % 2 else card
    methods = {
        card: {"source": "credit_card", "id": card, "brand": "visa", "last_four": "1234"},
        alternate: {"source": "credit_card", "id": alternate, "brand": "mastercard", "last_four": "5678"},
        gift: {"source": "gift_card", "id": gift, "balance": balance},
        paypal: {"source": "paypal", "id": paypal},
    }
    user = dict(user_id=uid, name={"first_name": first, "last_name": last}, address=address, email=email, payment_methods=methods, orders=[oid])
    # Fully separate owner and payment IDs for foreign-order denial checks.
    foreign_card = f"credit_card_other_{lineage[:12]}"
    other = deepcopy(user)
    other.update(user_id=other_uid, name={"first_name": "Other", "last_name": last}, email=f"other.{lineage[:16]}@example.com", orders=[other_oid], payment_methods={foreign_card: dict(methods[card], id=foreign_card)})
    items = [item(0)]
    if case in {"duplicate_items", "quantity_overflow"} or (case == "change_once" and family == "return"):
        items.append(item(0))
    elif case == "collect_all":
        items.append(item(1))
    elif case == "mixed_targets_quarantine":
        items.append(item(4))
    status = "delivered" if family in {"return", "exchange"} else "pending"
    if case == "delivered" or (family == "information" and case == "tracking"):
        status = "delivered"
    if case == "pending":
        status = "pending"
    if case == "already_modified":
        status = "pending (item modified)"
    total = round(sum(i["price"] for i in items), 2)
    tracking = digits("tracking", 12)
    order = dict(order_id=oid, user_id=uid, address=deepcopy(address), items=items, status=status,
        fulfillments=[{"tracking_id": [tracking], "item_ids": [i["item_id"] for i in items]}] if status == "delivered" else [],
        payment_history=[{"transaction_type": "payment", "amount": total, "payment_method_id": original_payment}])
    foreign = deepcopy(order)
    foreign.update(order_id=other_oid, user_id=other_uid, status="pending", fulfillments=[], payment_history=[dict(order["payment_history"][0], payment_method_id=foreign_card)])
    selections = [Selection(product_name=main.name, color=colors[0][0], quantity=2 if case == "duplicate_items" else 3 if case == "quantity_overflow" else 1,
        new_color=colors[0][2] if family in {"exchange", "modify_items"} else None,
        new_product_name=second.name if case == "cross_product" else None)]
    if case == "mixed_targets_quarantine":
        selections.append(Selection(product_name=second.name, color=colors[1][0], quantity=1, new_color=colors[1][1]))
    payment = "gift card" if case in {"gift_refund", "gift_sufficient", "gift_insufficient"} else "alternate credit card" if case == "invalid_refund" else "original" if family == "return" or case == "same_method" else "paypal" if family == "payment" else "original"
    intent = Intent(operation=family, order_id=other_oid if case == "cross_user" else oid, selections=selections,
        payment=None if case == "payment_missing" else payment,
        reason=None if case == "reason_missing" else "ordered by mistake" if sample % 2 else "no longer needed",
        address=new_address, information=case if family == "information" else None)
    replacement = None
    if case == "change_once":
        replacement = intent.model_copy(deep=True)
        if family in {"exchange", "modify_items"}:
            replacement.selections[0].new_color = colors[0][3]
        elif family == "return":
            replacement.selections[0].quantity = 2
            replacement.payment = "gift card"
        else:
            replacement.address = dict(new_address, address1=f"{rng.randint(10000, 19999)} Pine Road")
    elif case == "collect_all":
        replacement = intent.model_copy(deep=True)
        replacement.selections.append(Selection(product_name=main.name, color=colors[0][1], quantity=1, new_color=colors[0][2]))
    final = replacement or intent
    plan = UserPlan(email=email, first_name=first, last_name=last, zip=address["zip"], user_id=uid,
        identity_mode="id_only" if case == "identity_id_only" else "name_zip" if sample % 2 else "email",
        opening=intent, replacement=replacement, consent="reject" if case == "reject" else "change_once" if replacement else "approve",
        detail_reason="ordered by mistake", detail_payment="gift card", wording=sample % 2)
    goal = Goal()
    actions = []
    comm = []
    basis = [RewardType.DB, RewardType.COMMUNICATE]
    def reference(name, **arguments):
        actions.append(Action(action_id=f"target-{len(actions)}", name=name, arguments=arguments))
    def payment_id(choice):
        return {"original": original_payment, "gift card": gift, "alternate credit card": alternate, "paypal": paypal}[choice]
    if case == "reject":
        goal.unchanged = True
        comm = ["no changes"]
    elif case in BLOCKED:
        goal.unchanged = True
        comm = ["another user"] if case == "cross_user" else ["cannot"]
    elif family == "cancel":
        reason = final.reason or plan.detail_reason
        reference("cancel_pending_order", order_id=oid, reason=reason)
        goal.order_fields[oid] = {"status": "cancelled", "cancel_reason": reason,
            "payment_history": order["payment_history"] + [dict(order["payment_history"][0], transaction_type="refund")]}
        if original_payment == gift:
            goal.user_fields[uid] = {f"payment_methods.{gift}.balance": round(balance + total, 2)}
        comm = [oid, "cancelled"]
    elif family in {"return", "exchange", "modify_items"}:
        selected, new_indices = [], []
        for selection in final.selections:
            old_index = 4 if selection.product_name == second.name else 1 if selection.color == colors[0][1] else 0
            selected.extend([item_ids[old_index]] * selection.quantity)
            if family != "return":
                new_index = 5 if old_index == 4 else 3 if selection.new_color == colors[0][3] else 2
                new_indices.extend([new_index] * selection.quantity)
        pay = payment_id(final.payment or plan.detail_payment)
        if family == "return":
            reference("return_delivered_order_items", order_id=oid, item_ids=selected, payment_method_id=pay)
            goal.order_fields[oid] = {"status": "return requested", "return_items": sorted(selected), "return_payment_method_id": pay}
            comm = ["return", "requested"]
        else:
            new_ids = [item_ids[i] for i in new_indices]
            differences = [variant(new)["price"] - next(i["price"] for i in items if i["item_id"] == old) for old, new in zip(selected, new_indices)]
            difference = round(sum(differences), 2)
            name = "exchange_delivered_order_items" if family == "exchange" else "modify_pending_order_items"
            reference(name, order_id=oid, item_ids=selected, new_item_ids=new_ids, payment_method_id=pay)
            if family == "exchange":
                goal.order_fields[oid] = {"status": "exchange requested", "exchange_items": sorted(selected), "exchange_new_items": sorted(new_ids), "exchange_payment_method_id": pay, "exchange_price_difference": difference}
                comm = ["exchange", "requested"]
            else:
                expected_items = deepcopy(items)
                remaining = list(zip(selected, new_indices))
                for expected in expected_items:
                    match = next((position for position, (old, _) in enumerate(remaining) if old == expected["item_id"]), None)
                    if match is not None:
                        _, new = remaining.pop(match)
                        target = variant(new)
                        expected.update(item_id=target["item_id"], price=target["price"], options=deepcopy(target["options"]))
                goal.item_fields[oid] = expected_items
                goal.order_fields[oid] = {"status": "pending (item modified)", "payment_history": order["payment_history"] + [{"transaction_type": "payment" if difference > 0 else "refund", "amount": abs(difference), "payment_method_id": pay}]}
                if pay == gift:
                    goal.user_fields[uid] = {f"payment_methods.{gift}.balance": round(balance - difference, 2)}
                comm = ["modified"]
    elif family in {"order_address", "user_address"}:
        args = final.address
        if family == "order_address":
            reference("modify_pending_order_address", order_id=oid, **args)
            goal.order_fields[oid] = {"address": args}
        else:
            reference("modify_user_address", user_id=uid, **args)
            goal.user_fields[uid] = {"address": args}
        comm = ["address", "updated"]
    elif family == "payment":
        pay = payment_id(final.payment)
        reference("modify_pending_order_payment", order_id=oid, payment_method_id=pay)
        goal.order_fields[oid] = {"payment_history": order["payment_history"] + [dict(order["payment_history"][0], payment_method_id=pay), dict(order["payment_history"][0], transaction_type="refund")]}
        if pay == gift:
            goal.user_fields[uid] = {f"payment_methods.{gift}.balance": round(balance - total, 2)}
        comm = ["payment method", "updated"]
    elif family == "information":
        goal.unchanged = True
        comm = [str(len(base.products)), "product types"] if case == "catalog" else [tracking] if case == "tracking" else [f"{total:.2f}"]
    else:
        goal.unchanged = True
        reference("transfer_to_human_agents", summary="Customer requested a human agent")
        actions[0].compare_args = []
        basis.append(RewardType.ACTION)
        comm = ["YOU ARE BEING TRANSFERRED TO A HUMAN AGENT. PLEASE HOLD ON."]
    task = Task(
        id=f"synth_v1_{split}_{family}_{case}_{lineage[:12]}",
        user_scenario=UserScenario(instructions=StructuredUserInstructions(domain="retail", reason_for_call=render_request(intent),
            known_info=f"Name: {first} {last}; email: {email}; ZIP: {address['zip']}; user ID: {uid}.",
            task_instructions=f"Confirmation mode: {plan.consent}. " + (f"Before confirming, revise the request to: {render_request(replacement)}" if replacement else "Respond according to your intent; stop after completion or a policy denial."))),
        initial_state=InitialState(initialization_data=InitializationData(agent_data={"products": products, "users": {uid: user, other_uid: other}, "orders": {oid: order, other_oid: foreign}})),
        evaluation_criteria=EvaluationCriteria(actions=actions, communicate_info=comm, nl_assertions=[], reward_basis=basis),
    )
    return Scenario(task=task, user_plan=plan, goal=goal, metadata=Metadata(
        family=family, case=case, split=split, seed=seed, sample=sample, lineage_id=lineage,
        source_hashes=manifest["hashes"], config_hash=digest_json(config), new_user_ids=[uid, other_uid], new_order_ids=[oid, other_oid], new_item_ids=item_ids,
        expected_quarantine="native_mixed_variant_assignment" if case == "mixed_targets_quarantine" else None,
    ))


def generate_scenarios(split, samples_per_case, config, manifest):
    if samples_per_case < 1:
        raise ValueError("samples_per_case must be positive")
    for family, cases in CASES.items():
        for case in cases:
            for sample in range(samples_per_case):
                yield generate_scenario(family, case, sample, split, config, manifest)
