"""Compacting a long conversation, and checking what survived."""
import re

import larch
from langchain.agents.middleware import SummarizationMiddleware
from langchain.messages import HumanMessage
from larch import tokens
from larch.models import scripted
from larch.sim import summarizer_model

from ch21.support_agent import build_agent

KEEP = """Summarize this support conversation for the assistant
that continues it. Keep every order id, amount and date, each
decision with its reason, and the open question. Leave out
greetings, tool output and ideas that were dropped.
<messages>
{messages}
</messages>"""


def ids(messages: list) -> set[str]:       # order ids in the text
    text = " ".join(m.text for m in messages)
    return set(re.findall(r"LL-\d{5}", text))


larch.reset()
history: list = []                  # three turns of S8, joined
for ask in ("The stove in LL-10423 broke. Refund please.",
            "Has my order LL-11873 shipped yet?",
            "What happened to my order LL-11090?"):
    history += build_agent().invoke({"messages": [(
        "user", f"{ask} maya.ortiz@fernmail.example")]}
        )["messages"]
history.append(HumanMessage("Which refunds did I get, and why?"))

FLUENT = "Maya asked about a stove refund and an order."
for name, writer in (("simulated", summarizer_model()),
                     ("fluent", scripted(FLUENT))):
    out = build_agent(scripted("(the answer)"), middleware=[
        SummarizationMiddleware(writer, trigger=("messages", 10),
            keep=("messages", 4), summary_prompt=KEEP,
            trim_tokens_to_summarize=None)]).invoke(
        {"messages": history})
    lost = ids(history) - ids(out["messages"])
    after = tokens.count_messages(out["messages"][:-1])
    print(f"{name:9} {tokens.count_messages(history):,} -> "
          f"{after:,} tokens; lost:", ", ".join(sorted(lost))
          or "no order id")
