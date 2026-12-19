"""A misspelled node name, with and without a path map."""
import textwrap
import unittest

from ch33.s1_branch import Ticket, build


def sloppy(state: Ticket) -> str:         # names nodes directly,
    refund = state["label"] == "refund"   # and misspells one
    return "refund_dsk" if refund else "general_desk"

names = ["refund_desk", "general_desk"]   # a path map as a list
try:
    build(sloppy, names).invoke({"text": "Refund please."})
except KeyError as e:
    print("with a map:", type(e).__name__, e)
with unittest.TestCase().assertLogs("langgraph") as logs:
    out = build(sloppy).invoke({"text": "Refund please."})
print("without a map:", out)
print(textwrap.fill(logs.output[0], 66))
