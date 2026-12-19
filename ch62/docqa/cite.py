"""Is each claim of an answer backed by a passage it was shown?"""
import re

from langchain_core.documents import Document

from ch14.split import body
from ch18.rag import CITE

NUMBER = re.compile(r"\d+(?:[.,:]\d+)*")


def cited(text: str) -> list[str]:
    """The source ids an answer names, in order, once each."""
    return list(dict.fromkeys(CITE.findall(text)))


def passages(documents: list[Document]) -> dict[str, str]:
    """The text shown of each source: all of its chunks."""
    shown: dict[str, str] = {}
    for d in documents:
        doc_id = d.metadata["doc_id"]
        shown[doc_id] = shown.get(doc_id, "") + "\n" + body(d)
    return shown


def problems(text: str, documents: list[Document],
             question: str = "") -> list[str]:
    """What the answer claims that its citations do not back."""
    shown, ids = passages(documents), cited(text)
    found = [] if ids else ["no source is cited"]
    found += [f"{i} was not in the context"
              for i in ids if i not in shown]
    backing = [question] + [shown.get(i, "") for i in ids]
    have = set(NUMBER.findall(" ".join(backing)))
    found += [f"{n} is in no cited source"
              for n in NUMBER.findall(CITE.sub("", text))
              if n not in have]
    return list(dict.fromkeys(found))
