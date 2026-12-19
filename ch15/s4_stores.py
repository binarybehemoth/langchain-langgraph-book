import uuid

from langchain_chroma import Chroma
from langchain_qdrant import QdrantVectorStore
from larch import shop
from larch.embed import LsaEmbeddings
from qdrant_client import QdrantClient, models

from ch14.split import handbook_chunks

emb, chunks = LsaEmbeddings.for_handbook(), handbook_chunks()
question = "Is there a restocking fee on opened electronics?"
folder = str(shop.cache_dir() / "ch15-chroma-demo")
where = dict(collection_name="handbook", embedding_function=emb,
             persist_directory=folder)
cosine = {"hnsw": {"space": "cosine"}}
writer = Chroma(**where, collection_configuration=cosine)
writer.reset_collection()               # empty on every run
writer.add_documents(chunks)
reader = Chroma(**where)                # no configuration given
rule = {"$and": [{"status": "current"}, {"audience": "public"}]}
hits = reader.similarity_search_with_score(question, k=2,
                                           filter=rule)
print([(doc.id, round(distance, 3)) for doc, distance in hits])

client = QdrantClient(":memory:")      # or path=..., or url=...
client.create_collection("handbook", models.VectorParams(
    size=128, distance=models.Distance.COSINE))
qdrant = QdrantVectorStore(client, "handbook", embedding=emb)
ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, c.id)) for c in chunks]
qdrant.add_documents(chunks, ids=ids)  # point ids must be UUIDs
current = models.MatchValue(value="current")
cond = models.FieldCondition(key="metadata.status", match=current)
hits = qdrant.similarity_search_with_score(
    question, k=2, filter=models.Filter(must=[cond]))
for doc, score in hits:
    print(f"{score:.3f}", doc.id, doc.metadata["chunk_id"],
          doc.metadata["_id"])
client.close()
