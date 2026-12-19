"""Older turns folded into a summary that the thread keeps."""
import larch
from langchain.agents.middleware import SummarizationMiddleware
from langgraph.checkpoint.memory import InMemorySaver
from larch.shop.tools import make_tools
from larch.sim import summarizer_model

from ch21.support_agent import build_agent
from ch25.turns import LOOKUP, conversation

for trigger in (16, 8):                 # messages in the thread
    larch.reset()
    fold = SummarizationMiddleware(
        model=summarizer_model(), trigger=("messages", trigger),
        keep=("messages", 4))
    answers = conversation(build_agent(
        tools=make_tools(names=LOOKUP), middleware=[fold],
        checkpointer=InMemorySaver()))
    print("third: ", answers[2].split(":")[0])
