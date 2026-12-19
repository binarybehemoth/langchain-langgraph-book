"""The same agent as a LangGraph graph: two nodes, one route."""
import larch
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from larch.models import get_model
from larch.shop.tools import make_tools

from ch05.s1_task import QUESTION, SYSTEM, TOOL_NAMES, passes

tools = make_tools(names=TOOL_NAMES)
model = get_model().bind_tools(tools)   # schemas go with calls

def call_model(state: MessagesState) -> dict:
    """Node 'model': the history, with the system prompt first."""
    reply = model.invoke([("system", SYSTEM), *state["messages"]])
    return {"messages": [reply]}        # add_messages appends it

builder = StateGraph(MessagesState)
builder.add_node("model", call_model)
builder.add_node("tools", ToolNode(tools))  # runs every call
builder.add_edge(START, "model")
builder.add_conditional_edges("model", tools_condition)
builder.add_edge("tools", "model")      # results go back

if __name__ == "__main__":
    larch.reset()
    graph = builder.compile()
    out = graph.invoke({"messages": [("user", QUESTION)]})
    print([m.type for m in out["messages"]],
          "| passes the check:", passes(out["messages"][-1].text))
