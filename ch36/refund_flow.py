"""The refund workflow of Larch & Lantern: look up, decide,
approve (above USD 100.00), refund, tell the customer.

Importable without side effects: build() compiles a new graph
each time. Chapters 37, 53 and 57 import it.
"""
import operator
from typing import Annotated, Any, Callable, Literal

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, RetryPolicy, interrupt
from pydantic import BaseModel
from typing_extensions import TypedDict

from larch import shop as shop_module

AUTO_LIMIT = 100.00             # above this a person decides
POINTS = ("lookup", "decide", "refund:before", "refund:after",
          "notify:before", "notify:after")
S6 = {"order_id": "LL-10423", "sku": "STV-3310",
      "reason": "stove arrived dented"}
S3 = {"order_id": "LL-10877", "sku": "TNT-2041",
      "reason": "tent pole snapped"}


class RefundState(TypedDict, total=False):
    order_id: str           # the first three are the input
    sku: str
    reason: str
    amount: float           # written by lookup
    email: str
    decision: str           # auto, needs_approval, approved,
    approved_by: str        # rejected or not_refundable
    refund_id: str          # proof that the refund happened
    message_id: str         # proof that the email went out
    log: Annotated[list[str], operator.add]


class Approval(BaseModel):
    """What a reviewer answers."""
    approved: bool
    reviewer: str           # "ST-03" or "ST-01"
    note: str = ""


def refund_key(state: RefundState) -> str:
    """The idempotency key: one refund per order line."""
    return f"refund:{state['order_id']}:{state['sku']}"


def build(shop: Any = None, *, checkpointer=None,
          idempotent: bool = True,
          hook: Callable[[str], None] | None = None,
          retry: RetryPolicy | None = None,
          name: str = "refund_flow"):
    """Compile the workflow.

    shop:       a larch Shop; None: the default shop, looked
                up at call time
    idempotent: send refund_key(state), so that a repeat
                returns the first refund instead of paying
    hook:       called with each name of POINTS as the run
                reaches it (tests kill, fail or log there)
    retry:      RetryPolicy of the two nodes with effects
    """
    def s():
        return shop or shop_module.default()

    def at(point: str) -> None:
        if hook is not None:
            hook(point)

    def lookup(state: RefundState) -> dict:
        at("lookup")
        order = s().get_order(state["order_id"])
        lines = {i["sku"]: i["line_total"]
                 for i in order["items"]}
        amount = lines.get(state["sku"])
        if amount is None or amount > order["refundable"]:
            return {"decision": "not_refundable",
                    "log": ["lookup"]}
        return {"amount": amount, "email": order["email"],
                "log": ["lookup"]}

    def decide(state: RefundState) -> dict:
        at("decide")
        if state.get("decision") == "not_refundable":
            return {"log": ["decide"]}
        auto = state["amount"] <= AUTO_LIMIT
        return {"decision": "auto" if auto else "needs_approval",
                "log": ["decide"]}

    def route(state: RefundState) -> str:
        nxt = {"auto": "refund", "needs_approval": "approve"}
        return nxt.get(state["decision"], END)

    def approve(state: RefundState) -> Command[
            Literal["refund", "__end__"]]:
        answer = interrupt(                 # Chapter 37
            {"action": "approve_refund",
             "order_id": state["order_id"],
             "amount": state["amount"],
             "reason": state["reason"]},
            response_schema=Approval)
        if not answer.approved:
            return Command(goto=END, update={
                "decision": "rejected", "log": ["approve"]})
        return Command(goto="refund", update={
            "decision": "approved",
            "approved_by": answer.reviewer, "log": ["approve"]})

    def refund(state: RefundState) -> dict:
        at("refund:before")
        paid = s().refund_order(
            state["order_id"], state["amount"], state["reason"],
            approved_by=state.get("approved_by"),
            idempotency_key=(refund_key(state) if idempotent
                             else None))
        at("refund:after")              # the money has moved
        return {"refund_id": paid["refund_id"],
                "log": ["refund"]}

    def notify(state: RefundState) -> dict:
        at("notify:before")
        mail = s().send_email(
            state["email"], f"Refund for {state['order_id']}",
            f"We refunded USD {state['amount']:.2f}"
            f" (reference {state['refund_id']}).")
        at("notify:after")
        return {"message_id": mail["message_id"],
                "log": ["notify"]}

    b = StateGraph(RefundState)
    b.add_node("lookup", lookup)
    b.add_node("decide", decide)
    b.add_node("approve", approve)
    b.add_node("refund", refund, retry_policy=retry)
    b.add_node("notify", notify, retry_policy=retry)
    b.add_edge(START, "lookup")
    b.add_edge("lookup", "decide")
    b.add_conditional_edges("decide", route,
                            ["refund", "approve", END])
    b.add_edge("refund", "notify")
    b.add_edge("notify", END)
    return b.compile(checkpointer=checkpointer, name=name)
