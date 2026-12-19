"""Streaming through a subgraph: the agent as one node of a desk."""
from collections import Counter

from langchain.messages import AIMessage
from langgraph.graph import START, MessagesState, StateGraph

from ch38.s1_agent import ASK, agent


def close(state) -> dict:
    return {"messages": [AIMessage("Anything else?")]}


def desk():
    return (StateGraph(MessagesState)
            .add_node("agent", agent())   # a graph as a node
            .add_node(close)
            .add_edge(START, "agent").add_edge("agent", "close")
            .compile())

modes = ["updates", "custom", "messages"]
for nested in (False, True):
    seen = Counter()
    for part in desk().stream(ASK, stream_mode=modes,
                              subgraphs=nested, version="v2"):
        where = (part["ns"] or ("()",))[0].split(":")[0]
        seen[where, part["type"]] += 1
    print(f"subgraphs={nested}")
    for ns in sorted({where for where, _ in seen}):
        print("  ", ns, {t: n for (w, t), n
                         in sorted(seen.items()) if w == ns})
