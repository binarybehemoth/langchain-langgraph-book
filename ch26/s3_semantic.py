"""Finding a fact about Maya by meaning."""
from langgraph.store.memory import InMemoryStore
from larch.embed import LsaEmbeddings

FACTS = {
    "boots": "Takes size 41 in hiking boots; wide feet.",
    "parcel": "Leave parcels with the neighbor at number 12.",
    "contact": "Prefers email to phone calls.",
    "points": "Saving Lantern Club points for a voucher."}
QUESTIONS = ["What shoe size does she take?",
             "Where should the driver leave the parcel?",
             "How does she want to be contacted?",
             "Which card does she pay with?"]

embeddings = LsaEmbeddings.for_handbook()       # the stand-in
dims = len(embeddings.embed_query("x"))         # 128
store = InMemoryStore(index={"embed": embeddings, "dims": dims,
                             "fields": ["text"]})
for key, text in FACTS.items():
    store.put(("customers", "1", "facts"), key, {"text": text})
for question in QUESTIONS:
    best = store.search(("customers", "1"), query=question,
                        limit=1)[0]
    print(f"{best.score:.2f}  {best.key:8} {question}")
