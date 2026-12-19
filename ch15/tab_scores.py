"""Table 15.2: the score each store reports for the same top hit.

Not printed in the book; the numbers of the table come from this run.
"""
import sqlite3
import uuid

import faiss
import numpy as np
import sqlite_vec
from langchain_chroma import Chroma
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_qdrant import QdrantVectorStore
from larch.embed import LsaEmbeddings
from qdrant_client import QdrantClient, models

from ch14.split import handbook_chunks

emb, chunks = LsaEmbeddings.for_handbook(), handbook_chunks()
question = "Is there a restocking fee on opened electronics?"
rows = []

memory = InMemoryVectorStore(emb)
memory.add_documents(chunks)
rows.append(("memory", memory))
for name, config in (("chroma cosine", {"hnsw": {"space": "cosine"}}),
                     ("chroma default", None)):
    store = Chroma(collection_name=name.replace(" ", "-"),
                   embedding_function=emb,
                   collection_configuration=config)
    store.add_documents(chunks)
    rows.append((name, store))
client = QdrantClient(":memory:")
client.create_collection("handbook", vectors_config=models.VectorParams(
    size=128, distance=models.Distance.COSINE))
qdrant = QdrantVectorStore(client=client, collection_name="handbook",
                           embedding=emb)
qdrant.add_documents(chunks, ids=[str(uuid.uuid5(uuid.NAMESPACE_URL,
                                                 c.id)) for c in chunks])
rows.append(("qdrant cosine", qdrant))

for name, store in rows:
    doc, score = store.similarity_search_with_score(question, k=1)[0]
    try:
        rel = store.similarity_search_with_relevance_scores(
            question, k=1)[0][1]
        rel = f"{rel:.3f}"
    except NotImplementedError:
        rel = "NotImplementedError"
    print(f"{name:15} {doc.metadata['chunk_id']} score {score:.3f} "
          f"relevance {rel}")

vectors = np.array(emb.embed_documents([c.page_content for c in chunks]),
                   dtype="float32")
query = np.array([emb.embed_query(question)], dtype="float32")
for name, index in (("faiss flat ip", faiss.IndexFlatIP(128)),
                    ("faiss flat l2", faiss.IndexFlatL2(128))):
    index.add(vectors)
    dist, idx = index.search(query, 1)
    print(f"{name:15} {chunks[idx[0][0]].id} score {dist[0][0]:.3f}")
db = sqlite3.connect(":memory:")
db.enable_load_extension(True)
sqlite_vec.load(db)
db.execute("create virtual table v using vec0(embedding float[128])")
db.executemany("insert into v(rowid, embedding) values (?, ?)",
               [(i, sqlite_vec.serialize_float32(list(map(float, v))))
                for i, v in enumerate(vectors)])
row, dist = db.execute(
    "select rowid, distance from v where embedding match ? "
    "order by distance limit 1",
    [sqlite_vec.serialize_float32(list(map(float, query[0])))]).fetchone()
print(f"{'sqlite-vec':15} {chunks[row].id} score {dist:.3f}")
db.close()
client.close()
