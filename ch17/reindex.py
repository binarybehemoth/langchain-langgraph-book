"""The indexing job of 17.5: load, guard, index, save, log."""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.indexing import InMemoryRecordManager, index
from langchain_core.vectorstores import InMemoryVectorStore
from larch import shop
from larch.embed import LsaEmbeddings

from ch14.split import handbook_chunks

STATE = shop.cache_dir() / "ch17-index"


def reindex(chunks: list[Document], state: Path = STATE,
            namespace="handbook/lsa-128", min_share=0.8) -> dict:
    emb = LsaEmbeddings.for_handbook()
    store = InMemoryVectorStore(emb)
    records = InMemoryRecordManager(namespace)
    saved, ledger = state / "store.json", state / "records.json"
    last = {"documents": 0, "records": {}}
    if ledger.exists():                        # a restart
        last = json.loads(ledger.read_text())
        records.records.update(last["records"])
        store = InMemoryVectorStore.load(str(saved), emb)
    docs = len({c.metadata["doc_id"] for c in chunks})
    if docs < min_share * last["documents"]:   # a broken source
        return {"refused": docs, "last": last["documents"]}
    result = index(chunks, records, store, cleanup="full",
                   source_id_key="doc_id", key_encoder="sha256")
    state.mkdir(parents=True, exist_ok=True)
    store.dump(str(saved))                     # the store first,
    ledger.write_text(json.dumps({"documents": docs,  # ledger
                                  "records": records.records}))
    return {"documents": docs, **result}


if __name__ == "__main__":
    withdrawn = set(sys.argv[1:])     # files gone from the source
    result = reindex([c for c in handbook_chunks()
                      if c.metadata["doc_id"] not in withdrawn])
    stamp = datetime.now(timezone.utc).isoformat()
    with open(STATE / "reindex.log", "a") as log:   # for watching
        log.write(json.dumps({"at": stamp, **result}) + "\n")
    print(" ".join(f"{k.removeprefix('num_')}={v}"
                   for k, v in result.items()))
    sys.exit(2 if "refused" in result else 0)
