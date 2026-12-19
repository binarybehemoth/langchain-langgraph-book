"""A second index for a new embedding model, side by side."""
from langchain_core.indexing import InMemoryRecordManager, index
from langchain_core.vectorstores import InMemoryVectorStore
from larch.embed import HashEmbeddings, LsaEmbeddings
from larch.show import show

from ch14.s5_experiment import measure
from ch14.split import handbook_chunks

chunks, stores = handbook_chunks(), {}
for dims in (128, 384):
    emb = LsaEmbeddings.for_handbook(dims=dims)
    ns = f"handbook/lsa-{dims}"         # a namespace per model
    stores[ns] = InMemoryVectorStore(emb)
    r = index(chunks, InMemoryRecordManager(ns), stores[ns],
              cleanup="full", source_id_key="doc_id",
              key_encoder="sha256")
    m = measure(chunks, embeddings=emb)
    print(f"{ns}: added {r['num_added']}, doc@4 {m['doc@4']:.3f},"
          f" fact@4 {m['fact@4']:.3f}, stale {m['stale']}")
ACTIVE = "handbook/lsa-384"                 # the switch: one name
old = stores["handbook/lsa-128"]     # queried by other models
question = "How many days do I have to return an item?"
for model in (LsaEmbeddings.for_handbook(dims=384),
              HashEmbeddings(dims=128)):
    try:
        hits = old.similarity_search_by_vector(
            model.embed_query(question), k=2)
        print(type(model).__name__, model.dims,
              [h.metadata["chunk_id"] for h in hits])
    except ValueError as e:
        show(f"{type(e).__name__}: {e}")
