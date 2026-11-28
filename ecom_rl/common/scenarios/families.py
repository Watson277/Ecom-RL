"""Finite M2 curriculum. Held-out parameter seeds use the same public recipes."""

CASES = {
    "cancel": ["approve", "reject", "reason_missing", "delivered", "cross_user", "already_modified", "identity_id_only"],
    "return": ["approve", "gift_refund", "invalid_refund", "duplicate_items", "quantity_overflow", "reject", "change_once", "pending"],
    "exchange": ["approve", "cheaper", "gift_sufficient", "gift_insufficient", "unavailable", "duplicate_items", "cross_product", "reject", "change_once", "collect_all", "payment_missing"],
    "modify_items": ["approve", "cheaper", "gift_sufficient", "gift_insufficient", "unavailable", "duplicate_items", "reject", "change_once", "collect_all", "mixed_targets_quarantine"],
    "order_address": ["approve", "delivered", "reject", "change_once"],
    "user_address": ["approve", "reject", "change_once"],
    "payment": ["approve", "gift_sufficient", "gift_insufficient", "same_method", "delivered", "reject"],
    "information": ["total", "tracking", "catalog"],
    "transfer": ["request_human"],
}

BLOCKED = {"delivered", "pending", "cross_user", "already_modified", "invalid_refund", "quantity_overflow", "gift_insufficient", "unavailable", "cross_product", "same_method"}
