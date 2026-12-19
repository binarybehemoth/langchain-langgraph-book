"""Summarization rewrites the conversation in the state."""
import larch
from langchain.agents.middleware import SummarizationMiddleware
from larch.models import scripted
from larch.show import show

from ch21.support_agent import build_agent

HISTORY = [
    ("user", "Hi, it's Maya, maya.ortiz@fernmail.example."),
    ("ai", "Hello Maya, how can I help?"),
    ("user", "The Spark 2 stove in LL-10423 stopped clicking."),
    ("ai", "I refunded USD 54.00 to your card ending in 4417."),
    ("user", "Thanks. Is the footprint TNT-2407 in stock?"),
    ("ai", "Yes, TNT-2407 is in stock."),
    ("user", "Good. What did you refund me again?")]

larch.reset()
summarizer = scripted("Maya Ortiz: USD 54.00 refunded for the "
                      "Spark 2 stove of LL-10423.")
agent = build_agent(scripted("USD 54.00, for the stove."),
                    middleware=[SummarizationMiddleware(
                        summarizer, trigger=("messages", 6),
                        keep=("messages", 2))])
out = agent.invoke({"messages": HISTORY})
show(out["messages"])
print(f"summarizer: {summarizer.calls} call, "
      f"{summarizer.last_turn.input_tokens:,} tokens in")
