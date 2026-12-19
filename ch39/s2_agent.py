"""The support agent of 21.2 as a node: messages shared."""
import operator
from typing import Annotated

from langchain.messages import AnyMessage, HumanMessage
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

import larch
from ch21.support_agent import build_agent

ASK = ("The stove in my order LL-10423 arrived broken. Refund "
       "please. maya.ortiz@fernmail.example")

class Chat(TypedDict):                   # merges by message id
    messages: Annotated[list[AnyMessage], add_messages]

class Appending(TypedDict):              # appends whatever comes
    messages: Annotated[list[AnyMessage], operator.add]

support = build_agent()                  # create_agent, 21.2
for schema in (Chat, Appending):
    graph = (StateGraph(schema).add_node("support", support)
             .add_edge(START, "support").compile())
    larch.reset()
    out = graph.invoke({"messages": [HumanMessage(ASK)]})
    msgs = out["messages"]
    print(f"{schema.__name__:9}: {len(msgs)} messages,",
          f"{len({m.id for m in msgs})} ids:",
          *(m.type for m in msgs))
