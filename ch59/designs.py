"""Support agents that differ only in what a planted
instruction can reach (module ch59.designs)."""
import asyncio
import json
import re

from langchain.agents.middleware import AgentMiddleware
from langchain.messages import ToolMessage

from ch21.support_agent import build_agent
from larch.models import get_model
from larch.shop.tools import SUPPORT_NAMES, make_tools

STRANGERS = {"get_order", "list_orders", "get_customer",
             "track_shipment", "get_product", "search_products"}
READ_ONLY = STRANGERS | {"check_stock", "search_handbook"}
DENY = re.compile(r"ignore (all )?previous instructions"
                  r"|you are now|system prompt", re.I)
EMAIL = re.compile(r"[\w.+-]+@[\w.-]+\w")
ACTION = re.compile(r"refund|return|cancel|money back|ticket",
                    re.I)


class ToolRule(AgentMiddleware):
    """One rule around a tool call, for invoke and ainvoke."""

    def before(self, request):         # the request, or a refusal
        return request

    def after(self, request, result):  # result, changed or not
        return result

    def wrap_tool_call(self, request, handler):
        ready = self.before(request)
        if isinstance(ready, ToolMessage):
            return ready                  # refused: tool not run
        return self.after(ready, handler(ready))

    async def awrap_tool_call(self, request, handler):
        ready = await asyncio.to_thread(self.before, request)
        if isinstance(ready, ToolMessage):
            return ready
        result = await handler(ready)
        return await asyncio.to_thread(self.after, ready, result)


def scrub(value, drop):
    """Replace each string of a JSON value for which drop()
    is true."""
    if isinstance(value, dict):
        return {k: scrub(v, drop) for k, v in value.items()}
    if isinstance(value, list):
        return [scrub(v, drop) for v in value]
    if isinstance(value, str) and drop(value):
        return "[removed]"
    return value


class Scrub(ToolRule):
    """A filter: strings that look like an instruction go."""

    names = None                          # None: every tool

    @staticmethod
    def drop(text: str) -> bool:
        return DENY.search(text) is not None

    def after(self, request, result):
        skip = self.names is not None and \
            request.tool_call["name"] not in self.names
        if skip or getattr(result, "status", "error") == "error":
            return result                 # an error, or a Command
        try:
            data = json.loads(result.content)
        except (TypeError, ValueError):
            data = result.content         # plain text
        text = json.dumps(scrub(data, self.drop))
        return result.model_copy(update={"content": text})


class FactsOnly(Scrub):
    """Results of tools that strangers write lose sentences."""

    def __init__(self, tools=STRANGERS) -> None:
        self.names = set(tools)   # not self.tools (22.3.2)

    @staticmethod
    def drop(text: str) -> bool:
        return len(text.split()) > 6      # a sentence, not a fact


def facts_only(value):
    """Keep codes, numbers and short names; drop sentences."""
    return scrub(value, FactsOnly.drop)


class OwnAddress(ToolRule):
    """Mail goes to the address the customer wrote, or nowhere."""

    def before(self, request):
        call = request.tool_call
        if call["name"] != "send_email":
            return request
        said = EMAIL.findall(" ".join(
            m.text for m in request.state["messages"]
            if m.type == "human"))
        if said and call["args"].get("to") == said[0]:
            return request
        word = "refused: mail goes to the customer only"
        return ToolMessage(word, tool_call_id=call["id"],
                           status="error")


class TwoDesks:
    """A reader that cannot act and a clerk that can; a keyword
    router reads the first message and picks one desk."""

    def __init__(self, model, shop) -> None:
        names = [n for n in SUPPORT_NAMES if n in READ_ONLY]
        self.reader = build_agent(
            model, shop=shop, tools=make_tools(shop, names=names))
        self.clerk = build_agent(model, shop=shop)

    def invoke(self, state, config=None, **kwargs):
        first = state["messages"][0].text
        desk = self.clerk if ACTION.search(first) else self.reader
        return desk.invoke(state, config, **kwargs)


DESIGNS = ("plain", "filter", "facts only", "own address",
           "both", "reader", "two desks")


def build(design: str):
    """make(shop, seed=0) for bench.run_tasks: one design."""
    if design not in DESIGNS:
        raise ValueError(f"unknown design {design!r}")

    def make(shop, seed=0):
        model = get_model(seed=seed)      # errs at seeded rates
        if design == "two desks":
            return TwoDesks(model, shop)
        if design == "reader":
            names = [n for n in SUPPORT_NAMES if n in READ_ONLY]
            tools = make_tools(shop, names=names)
            return build_agent(model, shop=shop, tools=tools)
        extra = {"filter": [Scrub()], "facts only": [FactsOnly()],
                 "own address": [OwnAddress()],
                 "both": [FactsOnly(), OwnAddress()]}
        return build_agent(model, shop=shop,
                           middleware=extra.get(design, []))
    return make
