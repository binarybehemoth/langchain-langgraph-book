import shutil

from langchain_classic.embeddings import CacheBackedEmbeddings
from langchain_classic.storage import LocalFileStore
from langchain_core.embeddings import Embeddings
from larch import shop, tokens
from larch.embed import LsaEmbeddings

from ch14.split import handbook_chunks


class Counting(Embeddings):            # counts what reaches inner
    def __init__(self, inner: Embeddings) -> None:
        self.inner, self.texts, self.tokens = inner, 0, 0

    def embed_documents(self, texts):
        self.texts += len(texts)
        self.tokens += sum(map(tokens.count, texts))
        return self.inner.embed_documents(texts)

    def embed_query(self, text):
        return self.embed_documents([text])[0]


folder = shop.cache_dir() / "ch15-embedding-cache"
shutil.rmtree(folder, ignore_errors=True)    # start cold
model = Counting(LsaEmbeddings.for_handbook())
cached = CacheBackedEmbeddings.from_bytes_store(
    model, LocalFileStore(folder), namespace="lsa-128-v1",
    key_encoder="sha256")
texts = [chunk.page_content for chunk in handbook_chunks()]
for i in (1, 2):
    model.texts = model.tokens = 0
    cached.embed_documents(texts)
    print(f"run {i}: texts {model.texts}, tokens {model.tokens}")
    texts[5] += " Updated on December 1."    # one chunk changes
