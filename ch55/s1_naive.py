"""Ten lines of web service, and what goes wrong with them."""
import larch
from ch34 import agent_graph
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

larch.reset()
graph = agent_graph.build(review=("refund_order",),
                          checkpointer=InMemorySaver())
app = FastAPI()


@app.post("/chat")
async def chat(body: dict) -> dict:
    config = {"configurable": {"thread_id": body["thread"]}}
    out = await graph.ainvoke(
        {"messages": [("user", body["text"])]}, config)
    return {"answer": out["messages"][-1].text}


http = TestClient(app)              # calls the app, no port
maya = "I am maya.ortiz@fernmail.example. "
for who, text in [
        ("maya", maya + "Where is my order LL-10423?"),
        ("jonah", "Which order did I ask about?"),
        ("maya", maya + "The stove in LL-10423 arrived dented."
                        " Please refund it.")]:
    reply = http.post("/chat", json={"thread": "1", "text": text})
    print(f"{who}: {reply.json()['answer'][:54]!r}")
