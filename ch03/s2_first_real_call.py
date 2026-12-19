"""A first call to a hosted model (needs OPENAI_API_KEY)."""
from langchain.chat_models import init_chat_model

model = init_chat_model("openai:gpt-6-luna", max_retries=2,
                        timeout=30)
reply = model.invoke("In one sentence: what does a tent "
                     "footprint protect?")
print(reply.text)
print(reply.usage_metadata)
