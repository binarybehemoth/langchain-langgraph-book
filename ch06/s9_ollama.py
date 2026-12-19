from langchain_ollama import ChatOllama

model = ChatOllama(model="qwen3:4b", num_ctx=16384,
                   validate_model_on_init=True)
print(model.invoke("Where is my order LL-12006?").text)
