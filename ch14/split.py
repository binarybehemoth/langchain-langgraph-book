"""The handbook as chunks with metadata, for Chapters 15 to 20."""
from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter)
from larch.shop import handbook

KEEP = ("title", "category", "audience", "status", "updated",
        "version")                  # front-matter keys to copy
HEADINGS = MarkdownHeaderTextSplitter([("#", "h1"),
                                       ("##", "section")])


def handbook_chunks(size: int = 800, overlap: int = 100, *,
                    headings: bool = True, context: bool = True,
                    audience: str | None = None,
                    current_only: bool = False) -> list[Document]:
    """The handbook in chunks: 432 with the defaults."""
    by_size = RecursiveCharacterTextSplitter(
        chunk_size=size, chunk_overlap=overlap)
    chunks = []
    for doc in handbook.load():
        meta = doc.metadata
        if (audience and meta["audience"] != audience
                or current_only and meta["status"] != "current"):
            continue
        parts = (HEADINGS.split_text(doc.text) if headings
                 else [Document(doc.text)])
        n = 0
        for part in parts:
            sec = part.metadata.get("section", "")
            head = doc.title + (" > " + sec if sec else "")
            header = head + "\n" if context else ""
            for text in by_size.split_text(part.page_content):
                cid = f"{doc.id}#{n:02d}"
                md = dict(doc_id=doc.id, chunk=n, chunk_id=cid,
                          section=sec, head=len(header))
                md |= {key: meta[key] for key in KEEP}
                chunks.append(
                    Document(header + text, id=cid, metadata=md))
                n += 1
    return chunks


def body(chunk: Document) -> str:
    """The text of a chunk without its header line."""
    return chunk.page_content[chunk.metadata.get("head", 0):]
