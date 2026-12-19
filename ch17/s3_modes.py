"""The four cleanup modes on the same three steps."""
from langchain_core.indexing import InMemoryRecordManager, index
from langchain_core.vectorstores import InMemoryVectorStore
from larch.embed import LsaEmbeddings

from ch17.s1_rot import V1, V2, chunks

steps = [V1, V2, {"hb-001": V2["hb-001"]}]   # last: partial
print("cleanup            V1       V2  hb-001 only  left")
for mode in (None, "incremental", "scoped_full", "full"):
    store = InMemoryVectorStore(LsaEmbeddings.for_handbook())
    records = InMemoryRecordManager(namespace=f"toy/{mode}")
    cells = []
    for source in steps:
        r = index(chunks(source), records, store, cleanup=mode,
                  source_id_key="doc_id", key_encoder="sha256")
        cells.append(f"+{r['num_added']} -{r['num_deleted']}")
    print(f"{mode!s:12}{cells[0]:>9}{cells[1]:>9}{cells[2]:>13}",
          f"{len(store.store):5}")
