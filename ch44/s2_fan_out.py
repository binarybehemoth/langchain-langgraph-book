"""Split a message, ask two desks side by side, reply once."""
import operator
from textwrap import shorten
from typing import Annotated, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel

import larch
from larch import clock
from larch.models import get_model, scripted

from ch44.front_desk import desk


class Part(BaseModel):
    desk: Literal["orders", "money", "catalog"]
    question: str


class Parts(BaseModel):
    """The separate questions inside one customer message."""
    parts: list[Part]


class Fan(TypedDict, total=False):
    said: str
    answers: Annotated[list[tuple[str, float, str]], operator.add]
    reply: str


splitter = scripted({"parts": [          # stands in for a model
    {"desk": "orders", "question": "Where is my order LL-10423? "
     "maya.ortiz@fernmail.example"},
    {"desk": "catalog",
     "question": "How long is the warranty on stoves?"}]}
    ).with_structured_output(Parts)
writer = scripted(lambda turn: " ".join(   # the synthesis call
    line.split(": ", 1)[1]
    for line in turn.last_human.split("\n")))
model = get_model()                    # the desks' model


def split(state: Fan) -> list[Send]:   # one Send per question
    parts = splitter.invoke(state["said"]).parts
    return [Send("specialist", part) for part in parts]


def specialist(part: Part) -> Fan:     # runs once per Send
    with clock.timer() as took:        # virtual seconds
        out = desk(part.desk, None, model).invoke(
            {"messages": [("user", part.question)]})
    text = out["messages"][-1].text
    return {"answers": [(part.desk, took.seconds, text)]}


def synthesize(state: Fan) -> Fan:     # one call writes the reply
    joined = "\n".join(f"{d}: {text}"
                       for d, _, text in state["answers"])
    return {"reply": writer.invoke(joined).text}


graph = StateGraph(Fan)
graph.add_node("specialist", specialist)
graph.add_node("synthesize", synthesize)
graph.add_conditional_edges(START, split, ["specialist"])
graph.add_edge("specialist", "synthesize")
graph.add_edge("synthesize", END)
fan = graph.compile()

larch.reset()
out = fan.invoke({"said": "Where is LL-10423, and how long is "
                  "the warranty on stoves? maya.ortiz@fernmail."
                  "example"}, {"max_concurrency": 1})  # in turn
times = [s for _, s, _ in out["answers"]]
for name, seconds, text in out["answers"]:
    print(f"{name:8}{seconds:4.1f} s ", shorten(text, 48))
total = clock.elapsed()                # split + branches + reply
print(f"to answer: one branch after the other {total:.1f} s, "
      f"side by side {total - sum(times) + max(times):.1f} s")
print("reply:", shorten(out["reply"], 58))
