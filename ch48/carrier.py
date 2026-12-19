"""The carrier's agent: the trace desk of Pinecrest Parcel.

Another company's agent, played by the scripted model: its rule
`clerk` finds the parcel and asks before it relabels one.
"""
import re

from langchain.agents import create_agent
from langchain.tools import tool
from langgraph.types import interrupt

from larch.models import call, scripted

SCANS = {"PP5895484918": "Salt Lake City, UT, bay 14, "
                         "label damaged"}


@tool
def find_parcel(tracking: str) -> str:
    """Search the hubs for a parcel."""
    return SCANS.get(tracking, "no trace of it")


@tool
def relabel(tracking: str) -> str:
    """Print a new label; the sender must agree."""
    answer = interrupt(f"May we open {tracking} and put a new "
                       "label on it?")
    if answer.strip().lower().startswith("yes"):
        return "relabeled, due on December 3"
    return "kept in bay 14"


def clerk(turn):
    asked = " ".join(m.text for m in turn.messages
                     if m.type == "human")
    number = re.search(r"PP\d{10}", asked)
    if not number:
        return "Which parcel? Please send the tracking number."
    done = [m.name for m in turn.messages if m.type == "tool"]
    if "find_parcel" not in done:
        return call("find_parcel", tracking=number[0])
    last = turn.tool_results[-1].text
    if "label damaged" in last and "relabel" not in done:
        return call("relabel", tracking=number[0])
    return f"Parcel {number[0]}: {last}."


trace_desk = create_agent(scripted(clerk, loop=True),
                          [find_parcel, relabel],
                          name="trace_desk")
