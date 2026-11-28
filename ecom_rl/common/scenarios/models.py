"""Private generation/user/evaluation records, separate from the Agent request."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from tau2.data_model.tasks import Task

SyntheticSplit = Literal["synthetic_train", "synthetic_dev"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Selection(StrictModel):
    product_name: str
    color: str
    quantity: int = Field(ge=1, le=20)
    new_color: str | None = None
    new_product_name: str | None = None


class Intent(StrictModel):
    operation: Literal["cancel", "return", "exchange", "modify_items", "order_address", "user_address", "payment", "information", "transfer"]
    order_id: str | None = None
    selections: list[Selection] = Field(default_factory=list)
    payment: Literal["original", "gift card", "alternate credit card", "paypal"] | None = None
    reason: str | None = None
    address: dict[str, str] | None = None
    information: Literal["total", "tracking", "catalog"] | None = None


class UserPlan(StrictModel):
    email: str
    first_name: str
    last_name: str
    zip: str
    user_id: str
    identity_mode: Literal["email", "name_zip", "id_only"] = "email"
    opening: Intent
    replacement: Intent | None = None
    consent: Literal["approve", "reject", "change_once"] = "approve"
    detail_reason: str = "no longer needed"
    detail_payment: str = "gift card"
    wording: int = 0


class Goal(StrictModel):
    unchanged: bool = False
    order_fields: dict[str, dict] = Field(default_factory=dict)
    user_fields: dict[str, dict] = Field(default_factory=dict)
    item_fields: dict[str, list[dict]] = Field(default_factory=dict)


class Metadata(StrictModel):
    generator_version: str = "native-retail-v1"
    source: str = "procedural_native_public_catalog"
    family: str
    case: str
    split: SyntheticSplit
    seed: int
    sample: int
    lineage_id: str
    parent_train_task_id: str | None = None
    source_hashes: dict[str, str]
    config_hash: str
    new_user_ids: list[str]
    new_order_ids: list[str]
    new_item_ids: list[str]
    expected_quarantine: str | None = None


class Scenario(StrictModel):
    task: Task
    user_plan: UserPlan
    goal: Goal
    metadata: Metadata
