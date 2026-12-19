"""The shop's support agent: one call to create_agent."""
from collections.abc import Sequence
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware
from langchain.chat_models import BaseChatModel
from langchain.messages import SystemMessage
from langchain.tools import BaseTool
from langgraph.graph.state import CompiledStateGraph
from larch.models import get_model
from larch.shop import Shop
from larch.shop.tools import SUPPORT_NAMES, make_tools
from larch.sim import SUPPORT_PROMPT

PROMPT: str = SUPPORT_PROMPT      # four rules, twelve policies


def build_agent(model: BaseChatModel | None = None, *,
                shop: Shop | None = None,
                tools: Sequence[BaseTool] | None = None,
                system_prompt: str | SystemMessage = PROMPT,
                middleware: Sequence[AgentMiddleware] = (),
                name: str = "support", **kwargs: Any
                ) -> CompiledStateGraph:
    """The support agent; kwargs go to create_agent unchanged."""
    model = model or get_model()      # LARCH_MODEL, else the sim
    if tools is None:                 # the 12 tools, on shop
        tools = make_tools(shop, names=SUPPORT_NAMES)
    return create_agent(model, list(tools),
                        system_prompt=system_prompt,
                        middleware=list(middleware),
                        name=name, **kwargs)
