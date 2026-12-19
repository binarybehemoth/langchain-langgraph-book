from langchain.embeddings import init_embeddings

hosted = init_embeddings("openai:text-embedding-3-small",
                         api_key="sk-placeholder")  # no request
print(type(hosted).__name__, hosted.model, hosted.dimensions,
      hosted.chunk_size, hosted.embedding_ctx_length)
local = init_embeddings("ollama:nomic-embed-text")  # no server
print(type(local).__name__, local.model)
try:
    init_embeddings("text-embedding-3-small")       # no provider
except ValueError as e:
    print("ValueError:", str(e).splitlines()[1])
