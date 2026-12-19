"""Tool selection and a lean get_order (24.4, 24.5.1)."""
import warnings
from collections.abc import Iterable, Sequence
from typing import Any

from langchain.agents.middleware import (AgentMiddleware,
                                         BM25ToolRetriever)
from langchain.tools import BaseTool, tool

__all__ = ["TopTools", "lean"]


class TopTools(AgentMiddleware):
    """Offer the k best-matching tools and those in `always`."""

    def __init__(self, k: int = 8, always: Iterable[str] = ()):
        super().__init__()
        self.always = frozenset(always)
        with warnings.catch_warnings():      # beta (23.4.2)
            warnings.simplefilter("ignore")
            self.retriever = BM25ToolRetriever(k=k)

    def select(self, said: Sequence[str], tools: Sequence[Any]
               ) -> list[Any]:
        hits = self.retriever.retrieve(" ".join(said[-2:]),
                                       tools, None)
        ok = {hit.tool.name for hit in hits} | self.always
        return [t for t in tools if getattr(t, "name", "") in ok]

    def wrap_model_call(self, request, handler):
        said = [m.text for m in request.messages
                if m.type == "human"]
        return handler(request.override(
            tools=self.select(said, request.tools)))

    async def awrap_model_call(self, request, handler):
        said = [m.text for m in request.messages
                if m.type == "human"]
        return await handler(request.override(
            tools=self.select(said, request.tools)))


KEEP = ("order_id", "status", "email", "refundable", "card_last4",
        "delivered_at", "days_since_delivery",
        "return_window_ends")
ITEM = ("sku", "name", "line_total", "final_sale")


def lean(full: BaseTool) -> BaseTool:
    """The shop's get_order, sending what answers use."""
    @tool("get_order", description=full.description,
          args_schema=full.args_schema,
          response_format="content_and_artifact")
    def get_order(order_id: str) -> tuple[dict, dict]:
        order = full.func(order_id)          # the whole record
        brief = {k: order[k] for k in KEEP}
        brief["items"] = [{k: i[k] for k in ITEM}
                          for i in order["items"]]
        return brief, order                  # content, artifact
    get_order.handle_tool_error = True       # errors as messages
    return get_order
