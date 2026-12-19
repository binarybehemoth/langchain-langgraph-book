"""The triage schema of Chapter 9, in three forms (9.2).

Later chapters may import it: from ch09.triage import Triage
"""
from typing import Annotated, Literal, TypedDict, get_args

from pydantic import BaseModel, Field

Category = Literal["account", "defect", "delivery", "loyalty",
                   "other", "product", "refund", "return"]
Urgency = Literal["low", "normal", "high", "urgent"]


class Triage(BaseModel):
    """Labels for one customer support ticket."""

    category: Category = Field(
        description="The team that should handle the ticket")
    urgency: Urgency = Field(
        description="urgent: safety risk or account takeover; "
        "high: lost parcel, defect or refund awaiting approval")
    order_id: str | None = Field(
        default=None, description="Order id like LL-12006")


class TriageDict(TypedDict):
    """Labels for one customer support ticket."""

    category: Annotated[Category, ..., "The team for the ticket"]
    urgency: Annotated[Urgency, ..., "low, normal, high, urgent"]
    order_id: Annotated[str | None, None, "Order id, if any"]


TRIAGE_SCHEMA = {                       # JSON Schema, by hand
    "title": "Triage", "type": "object",
    "properties": {
        "category": {"enum": list(get_args(Category))},
        "urgency": {"enum": list(get_args(Urgency))},
        "order_id": {"type": ["string", "null"]}},
    "required": ["category", "urgency"]}
