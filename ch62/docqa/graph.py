"""Retrieve, write, check; then accept, write again or abstain."""
from typing import TypedDict

from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph

from ch16.retrievers import best
from ch18.rag import ABSTAIN, DONT_KNOW, prompt
from ch62.docqa.cite import cited, problems
from larch.models import get_model

UNKNOWN = "the model says it does not know"


class QA(TypedDict, total=False):
    question: str
    documents: list[Document]   # the chunks shown to the model
    draft: str                  # the model's latest answer
    problems: list[str]         # what the check found in it
    tries: int                  # drafts written so far
    answer: str                 # what the reader sees
    sources: list[str]          # the ids cited in it
    abstained: bool


def build(model=None, retriever=None, *, max_tries: int = 2,
          checkpointer=None):
    """The checked answering graph; defaults as in 18.1."""
    model = model or get_model()
    retriever = retriever or best(4)

    def retrieve(state: QA) -> dict:
        docs = retriever.invoke(state["question"])
        return {"documents": docs, "tries": 0, "problems": []}

    def write(state: QA) -> dict:
        ask = state["question"]
        if state["problems"]:                   # a second try
            ask += ("\n\nYour last answer had these problems: "
                    + "; ".join(state["problems"]) + ".")
        reply = model.invoke(prompt(ask, state["documents"]))
        return {"draft": reply.text, "tries": state["tries"] + 1}

    def check(state: QA) -> dict:
        draft = state["draft"]
        if DONT_KNOW.search(draft):          # nothing to repair
            return {"problems": [UNKNOWN]}
        return {"problems": problems(draft, state["documents"],
                                     state["question"])}

    def verdict(state: QA) -> str:           # a router (33.1)
        if not state["problems"]:
            return "accept"
        if UNKNOWN in state["problems"] or \
                state["tries"] >= max_tries:
            return "abstain"
        return "write"

    def accept(state: QA) -> dict:
        return {"answer": state["draft"], "abstained": False,
                "sources": cited(state["draft"])}

    def abstain(state: QA) -> dict:
        return {"answer": ABSTAIN, "sources": [],
                "abstained": True}

    graph = StateGraph(QA)
    for node in (retrieve, write, check, accept, abstain):
        graph.add_node(node)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "write")
    graph.add_edge("write", "check")
    graph.add_conditional_edges("check", verdict,
                                ["accept", "write", "abstain"])
    graph.add_edge("accept", END)
    graph.add_edge("abstain", END)
    return graph.compile(checkpointer=checkpointer, name="docqa")
