import operator
from typing import Annotated, Any

from typing_extensions import TypedDict

from ch32.s1_collision import fan_out
from langgraph.channels import EphemeralValue, UntrackedValue
from langgraph.errors import InvalidUpdateError


class Kinds(TypedDict, total=False):
    status: str
    found: Annotated[list[str], operator.add]
    client: Annotated[Any, UntrackedValue]
    hint: Annotated[str, EphemeralValue]

for key in Kinds.__annotations__:
    def a(state): return {key: ["a"]}        # two writers
    def b(state): return {key: ["b"]}        # of one key
    graph = fan_out(Kinds, a, b)
    kind = type(graph.channels[key]).__name__
    try:
        result = graph.invoke({})[key]
    except InvalidUpdateError as e:
        result = str(e).split(": ", 1)[1][:21] + "..."
    print(f"{key:6} {kind:23} {result}")
