"""Both tool nodes on five calls, one to a runtime tool."""
from langchain.messages import AIMessage
from langchain.tools import ToolRuntime, tool
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from larch.models import call

from ch34.s3_by_hand import FOUR, TOOLS, tool_node

@tool
def note_for_staff(note: str, runtime: ToolRuntime) -> str:
    """Attach a note for the staff to this conversation."""
    n = len(runtime.state["messages"])     # the graph's state
    return f"noted after {n} message(s)"

TOOLS[note_for_staff.name] = note_for_staff  # known to both nodes
FIVE = [*FOUR, call("note_for_staff", note="VIP customer")]
ask = {"messages": [AIMessage("", tool_calls=[
    {**c, "id": f"c{i}"} for i, c in enumerate(FIVE, 1)])]}
graph = (StateGraph(MessagesState)
         .add_node("tools", ToolNode(list(TOOLS.values())))
         .add_edge(START, "tools").compile())
mine = tool_node(ask)["messages"]
theirs = graph.invoke(ask)["messages"][1:]
for a, b in zip(mine, theirs):
    text = b.content.replace("\n", " ")[:40]
    print(f"{a.tool_call_id} {a.status:7} {b.status:7} {text}"
          .rstrip())
