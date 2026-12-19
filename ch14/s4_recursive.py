"""Splitting hb-001 by length: characters first, then tokens."""
import tiktoken
from langchain_text_splitters import (
    CharacterTextSplitter, RecursiveCharacterTextSplitter)
from larch import tokens
from larch.shop import handbook

text = handbook.get("hb-001").text            # 4,988 characters
blind = CharacterTextSplitter(separator="", chunk_size=600,
                              chunk_overlap=0).split_text(text)
print(repr(blind[0][-12:]), "|", repr(blind[1][:20]))
splitter = RecursiveCharacterTextSplitter(
    chunk_size=600, chunk_overlap=80, add_start_index=True)
chunks = splitter.create_documents([text], [{"doc_id": "hb-001"}])
print(len(chunks), "chunks:",
      *[len(c.page_content) for c in chunks])
print(chunks[1].metadata, repr(chunks[1].page_content[:22]))

by_count = RecursiveCharacterTextSplitter(
    chunk_size=150, chunk_overlap=20,
    length_function=tokens.count)              # larch's rule
n = [tokens.count(c) for c in by_count.split_text(text)]
print("larch.tokens:", len(n), "chunks of", min(n), "to", max(n))
enc = tiktoken.get_encoding("o200k_base")
by_tik = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    encoding_name="o200k_base", chunk_size=150, chunk_overlap=20)
n = [len(enc.encode(c)) for c in by_tik.split_text(text)]
print("o200k_base:  ", len(n), "chunks of", min(n), "to", max(n))
print("hb-001 in tokens:", tokens.count(text), "and",
      len(enc.encode(text)))
