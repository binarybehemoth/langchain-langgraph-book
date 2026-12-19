"""index() with a record manager, on the 432 handbook chunks."""
from langchain_core.indexing import InMemoryRecordManager, index
from langchain_core.vectorstores import InMemoryVectorStore
from larch.embed import LsaEmbeddings

from ch14.split import handbook_chunks

store = InMemoryVectorStore(LsaEmbeddings.for_handbook())
records = InMemoryRecordManager(namespace="handbook/lsa-128")
records.create_schema()                   # a no-op in memory

def run(label, chunks):
    result = index(chunks, records, store, cleanup="full",
                   source_id_key="doc_id", key_encoder="sha256")
    print(f"{label:9}", *(f"{n:>8}" for n in result.values()))

print(" " * 9, "   added  updated  skipped  deleted")
chunks = handbook_chunks()
run("first", chunks)
run("again", chunks)
edit = [chunk.model_copy(deep=True) for chunk in chunks]
edit[1].page_content = edit[1].page_content.replace("30", "45")
run("one edit", edit)                        # hb-001#01 changed
for chunk in edit[:12]:                      # hb-001: version 3.0
    chunk.metadata |= {"version": "3.0", "updated": "2027-01-04"}
run("version", edit)
key, row = next(iter(records.records.items()))
print(row["group_id"], key[:20] + "...", key in store.store,
      store.get_by_ids(["hb-002#00"]))
