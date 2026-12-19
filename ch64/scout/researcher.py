"""One question in, one checked note out."""
import os
import re

KEYS = "" if os.environ.get("LARCH_MODEL") else \
    r"KEY|(?<!TIK)TOKEN|SECRET|PASSWORD|"
for name in list(os.environ):       # no key, no tracing variable
    if re.search(KEYS + r"^OTEL_|^LANGSMITH_|^LANGCHAIN_", name):
        del os.environ[name]
os.environ["LANGSMITH_ENDPOINT"] = "http://127.0.0.1:9"
os.environ["LANGCHAIN_ENDPOINT"] = "http://127.0.0.1:9"
os.environ["LANGSMITH_CONFIG_FILE"] = "no-login-profile.json"

from deepagents.backends.utils import create_file_data
from langchain.messages import AIMessage
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from ch16 import retrievers
from ch62.docqa import graph
from ch64.scout.notes import Note, path_for
from larch.shop import handbook

ABOUT = ("Answers one question from the shop's handbook and"
         " saves a note with the sources it read.")


def reading(sources: int = 2, hits: int = 4):
    """Search finds passages; reading takes whole sources."""
    find = retrievers.best(hits)
    whole = {d.metadata["id"]: d for d in handbook.as_documents()}

    def read(question: str) -> list[Document]:
        found = dict.fromkeys(d.metadata["doc_id"]
                              for d in find.invoke(question))
        return [Document(whole[i].page_content,
                         metadata={"doc_id": i})
                for i in list(found)[:sources]]
    return RunnableLambda(read, name="reading")


def researcher(model=None, retriever=None) -> dict:
    """The checked graph of Chapter 62 as a subagent."""
    qa = graph.build(model, retriever or reading())

    def research(state: dict) -> dict:
        question = state["messages"][-1].text
        out = qa.invoke({"question": question})
        answer = " ".join(out["answer"].replace("#", "").split())
        read = [d.metadata["doc_id"] for d in out["documents"]]
        note = Note(question, answer, list(dict.fromkeys(read)),
                    "open" if out["abstained"] else "answered")
        path = path_for(question)
        return {"files": {path: create_file_data(note.text())},
                "messages": [AIMessage(f"{note.status}: {path}")]}
    return {"name": "researcher", "description": ABOUT,
            "runnable": RunnableLambda(research)}
