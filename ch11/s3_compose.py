"""Sequences, parallel maps, assign, routes, and streaming."""
import time

import larch
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import (
    RunnableBranch, RunnableGenerator, RunnableLambda,
    RunnableParallel, RunnablePassthrough, chain)
from larch.models import echo, scripted

larch.reset()


def step(task: str, reply: str):          # prompt | model | text
    prompt = ChatPromptTemplate.from_template(task + " {ticket}")
    return prompt | scripted(reply, loop=True) | StrOutputParser()


summarize = step("Summarize the ticket.", "Parcel stuck 8 days.")
print([type(part).__name__ for part in summarize.steps])
try:
    (lambda d: d) | (lambda s: s)         # no Runnable on a side
except TypeError as e:
    print(e)

classify = step("Reply with one category.", "delivery")
slow = lambda d: time.sleep(0.2) or d     # 0.2 s on the network
both = RunnableParallel(summary=slow | summarize,
                        category=slow | classify)
ticket = {"ticket": "Order LL-12006 has not moved since Nov 23."}
start = time.perf_counter()
out = both.invoke(ticket)
print(f"{time.perf_counter() - start:.1f} s for both branches")
print(out)

enrich = RunnablePassthrough.assign(category=classify)
print(type(enrich).__name__, list(enrich.invoke(ticket)))
print(enrich.pick("category").invoke(ticket))

refunds = RunnableLambda(lambda d: "to the refunds desk")


@chain
def route(d: dict):                       # refunds go to people
    if "refund" in d["ticket"].lower():
        return refunds                    # a Runnable runs next
    return summarize


branch = RunnableBranch(                  # the declarative form
    (lambda d: "refund" in d["ticket"].lower(), refunds),
    summarize)                            # the default comes last
print(route.invoke({"ticket": "Refund LL-10423, please."}), "|",
      branch.invoke({"ticket": "Refund LL-10423, please."}))
print(route.name, list(route.stream({"ticket": "Where is it?"})))

said = echo() | StrOutputParser()         # streams word by word


def shout(pieces):                        # a generator of pieces
    for piece in pieces:
        yield piece.upper()


ask = "where is my order?"
print(list((said | RunnableLambda(str.upper)).stream(ask)))
print(list((said | RunnableGenerator(shout)).stream(ask)))
