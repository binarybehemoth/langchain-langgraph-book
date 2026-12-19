import operator
from typing import Annotated

from typing_extensions import TypedDict

import larch
from ch32.s1_collision import fan_out, read_order, read_policy


class Answer(TypedDict, total=False):
    question: str
    found: Annotated[list[str], operator.add]   # the rule

def broken(state: Answer) -> dict:
    return {"found": None}                      # not a list

larch.reset()
graph = fan_out(Answer, read_policy, read_order)  # policy first
out = graph.invoke({"question": "Where is LL-12006?"})
for line in out["found"]:
    print("found:", line)
try:
    fan_out(Answer, broken).invoke({})
except TypeError as e:
    print("TypeError:", e)
