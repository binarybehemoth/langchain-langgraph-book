"""Overwrite on a key WITHOUT a reducer (32.4): no error, the
Overwrite object itself becomes the value."""
from typing_extensions import TypedDict

from ch32.s1_collision import fan_out
from langgraph.types import Overwrite


class Ticket(TypedDict, total=False):
    status: str                                  # no reducer

def mark(state: Ticket) -> dict:
    return {"status": Overwrite("new")}

print(fan_out(Ticket, mark).invoke({"status": "open"}))
