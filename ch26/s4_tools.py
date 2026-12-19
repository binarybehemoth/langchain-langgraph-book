"""Two memory tools: the customer comes from the context."""
import hashlib

import larch
from langchain.tools import ToolRuntime, tool
from langgraph.store.memory import InMemoryStore
from larch import tokens
from larch.embed import LsaEmbeddings
from larch.models import call, scripted

from ch21.support_agent import build_agent
from ch26.memory import Customer


@tool
def remember(fact: str, runtime: ToolRuntime[Customer]) -> str:
    """Store one lasting fact that the customer told you."""
    ns = ("customers", runtime.context.customer_id, "facts")
    key = hashlib.sha256(fact.encode()).hexdigest()[:12]
    runtime.store.put(ns, key, {"text": fact})
    return "Stored."


@tool
def recall(query: str, runtime: ToolRuntime[Customer]) -> str:
    """Look up what is known about the customer."""
    ns = ("customers", runtime.context.customer_id, "facts")
    hits = runtime.store.search(ns, query=query, limit=3)
    texts = [h.value["text"] for h in hits]
    return "\n".join(texts) or "Nothing known."


embeddings = LsaEmbeddings.for_handbook()     # as in 26.3.2
store = InMemoryStore(index={"embed": embeddings, "dims": 128,
                             "fields": ["text"]})
RECALL = call("recall", query="boot size")
model = scripted(call("remember", fact="Takes size 41 in boots."),
                 "Noted.", RECALL, "(answer)", RECALL, "(answer)")
agent = build_agent(model, tools=[remember, recall], store=store,
                    context_schema=Customer)
larch.reset()
for who, text in (("1", "I take size 41 in boots."),
                  ("1", "Which boot size do I take?"),
                  ("2", "Which boot size do I take?")):
    out = agent.invoke({"messages": [("user", text)]},
                       context=Customer(who))
    print(f"customer {who}: {out['messages'][2].text}")
print("schema tokens:", tokens.count_tools([remember, recall]))
