"""The handbook's vector index, for Chapters 16 to 20 and 62."""
import os
from collections.abc import Sequence
from typing import Literal

from langchain.embeddings import init_embeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import (InMemoryVectorStore,
                                         VectorStore)
from larch import shop
from larch.embed import LsaEmbeddings

from ch14.split import handbook_chunks

Kind = Literal["memory", "chroma"]
_built: dict[str, VectorStore] = {}     # the default, per process


def handbook_store(kind: Kind = "memory", *,
                   chunks: Sequence[Document] | None = None,
                   embeddings: Embeddings | None = None
                   ) -> VectorStore:
    """The handbook's chunks (432 by default) in a store."""
    default = chunks is None and embeddings is None
    if kind == "memory" and default and "memory" in _built:
        return _built["memory"]         # shared: do not change it
    name = os.environ.get("LARCH_EMBEDDINGS")      # a real model?
    emb = embeddings or (init_embeddings(name) if name
                         else LsaEmbeddings.for_handbook())
    if kind == "chroma":
        store = Chroma("handbook", emb,
                       str(shop.cache_dir() / "ch15-chroma"),
                       collection_configuration={
                           "hnsw": {"space": "cosine"}})
        store.reset_collection()        # same store on every call
    else:
        store = InMemoryVectorStore(emb)
    store.add_documents(list(chunks or handbook_chunks()))
    if kind == "memory" and default:
        _built["memory"] = store
    return store


if __name__ == "__main__":
    for kind in ("memory", "chroma"):
        store = handbook_store(kind)
        hit = store.similarity_search("restocking fee", k=1)[0]
        print(kind, type(store).__name__, hit.id)
    print(handbook_store() is handbook_store())
