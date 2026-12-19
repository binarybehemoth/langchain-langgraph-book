"""RefundCap: the assistant refunds at most USD 100.00."""
from langchain.agents.middleware import AgentMiddleware
from langchain.messages import ToolMessage


class RefundCap(AgentMiddleware):
    """Refuse refund_order above the limit before it runs."""

    def __init__(self, limit: float = 100.00) -> None:
        super().__init__()
        self.limit = limit

    def refuses(self, amount: float) -> bool:
        return amount > self.limit     # the limit itself is paid

    def refusal(self, call: dict) -> ToolMessage | None:
        """The answer to a call that must not run, else None."""
        if call["name"] != "refund_order":
            return None
        if not self.refuses(call["args"].get("amount", 0.0)):
            return None
        return ToolMessage(            # the shop's own error code
            f"needs_approval: the assistant refunds at most USD "
            f"{self.limit:.2f}", tool_call_id=call["id"],
            status="error")

    def wrap_tool_call(self, request, handler):
        refused = self.refusal(request.tool_call)
        return refused if refused else handler(request)

    async def awrap_tool_call(self, request, handler):
        refused = self.refusal(request.tool_call)
        return refused if refused else await handler(request)
