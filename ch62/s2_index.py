"""The index the project answers from, and one search in it."""
import larch
from larch import tokens
from larch.shop import gold

from ch14.split import handbook_chunks
from ch15.index import handbook_store
from ch16.retrievers import best

larch.reset()
chunks = handbook_chunks()                # 14.5: 800 characters
store = handbook_store()                  # 15.7: LSA, in memory
sources = {c.metadata["doc_id"] for c in chunks}
size = sum(tokens.count(c.page_content) for c in chunks)
print(f"{len(sources)} sources, {len(chunks)} chunks,",
      f"{size:,} tokens, {type(store).__name__}")
search = best(4)                          # 16.8: hybrid, current
question = gold.questions[28].question    # q29
for hit in search.invoke(question):
    print(f"  {hit.id:10} {hit.metadata['score']:.4f}",
          hit.metadata["title"])
shared = sum(len({d.metadata["doc_id"] for d in search.invoke(
    q.question)}) < 4 for q in gold.questions)
print(f"{shared} of 80 questions get two chunks of one source")
