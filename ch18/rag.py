"""RAG chains and a RAG agent over the handbook (Chapter 18).

two_step, agentic and graded each return a Runnable that turns a
question into an Answer; Chapters 20, 51 and 62 import them.
"""
import json
import re
from typing import TypedDict

from langchain.agents import create_agent
from langchain.tools import BaseTool, tool
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable, RunnableLambda
from larch import clock
from larch.models import get_model
from larch.shop import handbook

from ch14.split import body
from ch16.retrievers import best

SYSTEM = ("You are the shop assistant of Larch & Lantern. "
          "Answer only from the context. Cite the source ids in "
          "square brackets. If the context does not contain the "
          "answer, say that you do not know. Answer in at most 3 "
          "sentences.")
ABSTAIN = "I do not know: the handbook does not cover this."
REWRITE = ("Rewrite the question as a short search query. "
           "Reply with the query only.")
CITE = re.compile(r"\[(hb-\d{3})\]")
DONT_KNOW = re.compile(r"\b(do not|don't) know\b", re.I)


class Answer(TypedDict):
    question: str
    answer: str
    sources: list[str]          # ids cited, in order
    documents: list[Document]   # the chunks behind the answer
    abstained: bool
    usage: dict[str, int]       # tokens in and out, model calls
    seconds: float              # virtual seconds (larch.clock)


def format_context(docs: list[Document]) -> str:
    """One line per chunk, '[doc_id] text', without the header."""
    return "\n".join(f"[{d.metadata['doc_id']}] "
                     + " ".join(body(d).split()) for d in docs)


def prompt(question: str, docs: list[Document]) -> list:
    """Instructions first, then the context, the question last."""
    system = SYSTEM + "\nContext:\n" + format_context(docs)
    return [("system", system), ("human", question)]


def two_step(model=None, retriever=None, *, k: int = 4
             ) -> Runnable[str, Answer]:
    """Retrieve for every question, then call the model once."""
    model = model or get_model()
    retriever = retriever or best(k)

    def run(question: str) -> Answer:
        start = clock.elapsed()
        docs = retriever.invoke(question)[:k]          # 1. search
        reply = model.invoke(prompt(question, docs))   # 2. answer
        return finish(question, reply.text, docs, [reply], start)
    return RunnableLambda(run, name="two_step")


def finish(question: str, text: str, docs: list[Document],
           replies: list[AIMessage], start: float,
           gave_up: bool = False) -> Answer:
    """The answer, the ids it cites, and what it cost."""
    usage = {"input_tokens": 0, "output_tokens": 0,
             "model_calls": len(replies)}
    for reply in replies:
        used = reply.usage_metadata or {}
        usage["input_tokens"] += used.get("input_tokens", 0)
        usage["output_tokens"] += used.get("output_tokens", 0)
    return Answer(
        question=question, answer=text,
        sources=list(dict.fromkeys(CITE.findall(text))),
        documents=docs,
        abstained=gave_up or bool(DONT_KNOW.search(text)),
        usage=usage, seconds=round(clock.elapsed() - start, 2))


def search_tool(retriever=None, *, k: int = 4) -> BaseTool:
    """The handbook search as a tool that keeps its documents."""
    retriever = retriever or best(k)

    @tool("search_handbook",
          response_format="content_and_artifact")
    def search_handbook(query: str) -> tuple[str, list]:
        """Search the shop's handbook: policies, shipping,
        returns, warranty, products, care. Returns passages
        with their source ids."""
        docs = retriever.invoke(query)[:k]
        rows = [{"id": d.metadata["doc_id"],
                 "title": d.metadata["title"],
                 "text": " ".join(body(d).split())} for d in docs]
        return json.dumps({"results": rows}), docs
    return search_handbook


def agentic(model=None, retriever=None, *, k: int = 4
            ) -> Runnable[str, Answer]:
    """The model decides whether, what and how often to search."""
    agent = create_agent(model or get_model(),
                         [search_tool(retriever, k=k)],
                         system_prompt=SYSTEM)

    def run(question: str) -> Answer:
        start = clock.elapsed()
        out = agent.invoke({"messages": [("human", question)]})
        msgs = out["messages"]
        docs = [d for m in msgs if m.type == "tool"
                for d in m.artifact or []]       # what it read
        replies = [m for m in msgs if m.type == "ai"]
        return finish(question, msgs[-1].text, docs, replies,
                      start)
    return RunnableLambda(run, name="agentic")


def coverage(query: str, doc: Document) -> float:
    """Share of the query's content words found in the chunk."""
    words = set(handbook.tokenize(query))
    found = words & set(handbook.tokenize(doc.page_content))
    return len(found) / len(words) if words else 0.0


def graded(model=None, retriever=None, *, k: int = 4,
           threshold: float = 0.4, max_tries: int = 2,
           rewriter=None) -> Runnable[str, Answer]:
    """Grade the search; with a rewriter, search again; abstain,
    without asking the model, when no chunk passes the grade."""
    model = model or get_model()
    retriever = retriever or best(k)
    tries = max_tries if rewriter else 1

    def run(question: str) -> Answer:
        start, replies, query = clock.elapsed(), [], question
        for attempt in range(tries):
            if attempt:                        # a second search
                replies.append(rewriter.invoke(
                    [("system", REWRITE), ("human", question)]))
                query = replies[-1].text
            docs = retriever.invoke(query)[:k]
            if any(coverage(query, d) >= threshold for d in docs):
                break                          # the gate opens
        else:                                  # no search passed
            return finish(question, ABSTAIN, docs, replies, start,
                          gave_up=True)
        replies.append(model.invoke(prompt(question, docs)))
        return finish(question, replies[-1].text, docs, replies,
                      start)
    return RunnableLambda(run, name="graded")
