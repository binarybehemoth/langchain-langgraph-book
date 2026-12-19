"""The agent loop as a graph: model, tools, model again."""
from collections.abc import Callable, Sequence
from typing import Annotated, Any, Literal

from langchain.chat_models import BaseChatModel
from langchain.messages import (AIMessage, AnyMessage,
                                SystemMessage, ToolMessage)
from langchain.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.managed import RemainingSteps
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, interrupt
from typing_extensions import NotRequired, TypedDict

from larch.models import get_model
from larch.shop import Shop
from larch.shop.tools import SUPPORT_NAMES, make_tools
from larch.sim import SUPPORT_PROMPT

SYSTEM_PROMPT = SUPPORT_PROMPT        # the prompt of 21.2.1
BUDGET = "Sorry, I ran out of steps. A colleague will follow up."


class AgentGraphState(TypedDict):
    """What the loop carries from step to step."""
    messages: Annotated[list[AnyMessage], add_messages]
    remaining_steps: NotRequired[RemainingSteps]  # by the engine


def model_node(model: BaseChatModel, tools: Sequence[BaseTool],
               system_prompt: str | Callable = SYSTEM_PROMPT):
    """Return the node that asks the model for the next step."""
    bound = model.bind_tools(tools)       # once, not per call

    def call_model(state) -> dict:        # unannotated on purpose
        if state.get("remaining_steps", 99) < 3:  # no room left
            return {"messages": [AIMessage(BUDGET)]}
        prompt = (system_prompt(state) if callable(system_prompt)
                  else system_prompt)     # per call, not saved
        reply = bound.invoke([SystemMessage(prompt),
                              *state["messages"]])
        return {"messages": [reply]}      # add_messages appends

    return call_model


def wants_tools(state) -> Literal["tools", "end"]:
    """The route after the model: act, or stop."""
    return "tools" if state["messages"][-1].tool_calls else "end"

def add_loop(builder: StateGraph, model, tools,
             system_prompt=SYSTEM_PROMPT, *, done: str = END,
             review: Sequence[str] = ()) -> StateGraph:
    """Add the nodes model and tools to builder, as a loop."""
    builder.add_node("model", model_node(model, tools,
                                         system_prompt))
    builder.add_node("tools", ToolNode(tools))
    after = "tools"
    if review:                            # a person first (37)
        after = "review"
        builder.add_node("review", review_node(set(review)))
    builder.add_conditional_edges("model", wants_tools,
                                  {"tools": after, "end": done})
    builder.add_edge("tools", "model")    # the edge back
    return builder


def build(model: BaseChatModel | None = None,
          tools: Sequence[BaseTool] | None = None, *,
          shop: Shop | None = None, system_prompt=SYSTEM_PROMPT,
          review: Sequence[str] = (), checkpointer: Any = None,
          store: Any = None, name: str = "agent_graph"
          ) -> CompiledStateGraph:
    """The shop's agent as a graph of two nodes."""
    if tools is None:                     # the 12 tools, on shop
        tools = make_tools(shop, names=SUPPORT_NAMES)
    builder = StateGraph(AgentGraphState)
    add_loop(builder, model or get_model(), tools, system_prompt,
             review=review)
    builder.add_edge(START, "model")
    return builder.compile(checkpointer=checkpointer,
                           store=store, name=name)


def review_node(names: set[str]):
    """Return a node that shows chosen tool calls to a person.

    It asks interrupt({"action": "review_tool_calls",
    "tool_calls": [...]}) and expects {"approved": bool,
    "note": str}. A rejection answers every call of the step
    with an error ToolMessage, so the model hears why.
    """
    def review(state: AgentGraphState) -> Command[
            Literal["tools", "model"]]:
        calls = state["messages"][-1].tool_calls
        asked = [c for c in calls if c["name"] in names]
        if not asked:
            return Command(goto="tools")
        answer = interrupt({"action": "review_tool_calls",
                            "tool_calls": asked})
        if answer.get("approved"):
            return Command(goto="tools")
        note = answer.get("note") or "A reviewer said no."
        return Command(goto="model", update={"messages": [
            ToolMessage(note, tool_call_id=c["id"],
                        name=c["name"], status="error")
            for c in calls]})

    return review
