"""A Document: text, metadata and an optional id."""
from langchain_core.documents import Document

doc = Document(page_content="Returns within 30 days.",
               metadata={"doc_id": "hb-001"}, id="hb-001#00")
print(list(Document.model_fields), doc.id)
try:
    Document("Returns within 30 days.", {"doc_id": "hb-001"})
except TypeError as e:
    print("TypeError:", str(e).split(" but")[0])
typo = Document(page_content="Returns within 30 days.",
                meta={"doc_id": "hb-001"})  # misspelled
print("metadata after a typo:", typo.metadata)
