"""Whose order it is, and who may sign a refund."""
from typing import NotRequired

from langchain.agents import AgentState
from langchain.messages import ToolMessage

from ch59.designs import ToolRule

AUTO_LIMIT = 50.00    # USD the desk refunds without a person
CHAT_LIMIT = 100.00   # above this the handbook wants a ticket


def session(runtime) -> dict:
    """Who is signed in: the server's login if there is one
    (56.8), else the context of a local call."""
    user = getattr(getattr(runtime, "server_info", None),
                   "user", None)
    if user is None:
        return runtime.context or {}
    if "supervisor" in user.permissions:
        return {"reviewer": user.identity}
    return {"customer": user.identity}


def needs_person(request) -> bool:
    """True if this refund waits for a signature in the chat;
    above CHAT_LIMIT the service refuses and asks for a ticket."""
    amount = request.tool_call["args"].get("amount") or 0
    return AUTO_LIMIT < amount <= CHAT_LIMIT


class DeskState(AgentState):
    customer: NotRequired[str]    # whose conversation this is


class Owner(ToolRule):
    """A customer reaches only their own orders and account,
    also when a reviewer's approval lets the call run."""

    state_schema = DeskState

    def __init__(self, shop) -> None:
        self.shop = shop

    def before_agent(self, state, runtime):
        email = session(runtime).get("customer")
        return {"customer": email} if email else None

    def before(self, request):
        args = request.tool_call["args"]
        me = request.state.get("customer")
        rows = self.shop.query(
            "SELECT email FROM orders WHERE order_id = ?",
            args.get("order_id"))
        theirs = [row["email"] for row in rows] + [
            args[key] for key in ("email", "to") if key in args]
        if me is None or all(email == me for email in theirs):
            return request
        word = ("refused: mail goes to the customer only"
                if "to" in args else
                "not_found: nothing like that in this account")
        return ToolMessage(word, status="error",
                           tool_call_id=request.tool_call["id"])


class Signature(ToolRule):
    """Only a signed-in reviewer signs a refund (27.1)."""

    def before(self, request):
        call = request.tool_call
        if call["name"] != "refund_order":
            return request
        args = {k: v for k, v in call["args"].items()
                if k != "approved_by"}       # the model's word
        if reviewer := session(request.runtime).get("reviewer"):
            args["approved_by"] = reviewer   # from the login
        return request.override(tool_call={**call, "args": args})


def decide(value: dict) -> dict:
    """The supervisor at the test desk: signs in the chat what
    the desk may sign there, sends the rest to a ticket."""
    no = {"type": "reject",
          "message": "Too much for the chat. Open a ticket."}
    return {"decisions": [
        {"type": "approve"}
        if wish["args"].get("amount", 0) <= CHAT_LIMIT else no
        for wish in value["action_requests"]]}


def nobody(value: dict) -> dict:
    """No supervisor answers: every request is turned down."""
    word = "No supervisor is available. Open a ticket instead."
    return {"decisions": [{"type": "reject", "message": word}
                          for _ in value["action_requests"]]}
