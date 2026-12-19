"""The whole thread on every call, then only its last two turns."""
import larch
from langchain.agents.middleware import wrap_model_call
from langgraph.checkpoint.memory import InMemorySaver
from larch.shop.tools import make_tools

from ch21.support_agent import build_agent
from ch25.turns import LOOKUP, conversation


def last_turns(messages: list, n: int = 2) -> list:
    """From the n-th last human message on."""
    starts = [i for i, m in enumerate(messages)
              if m.type == "human"]
    return messages[starts[-n]:] if len(starts) > n else messages


@wrap_model_call
def recent(request, handler):           # cuts the request only
    return handler(request.override(
        messages=last_turns(request.messages)))


if __name__ == "__main__":
    for middleware in ([], [recent]):   # whole thread, then cut
        larch.reset()
        conversation(build_agent(
            tools=make_tools(names=LOOKUP), middleware=middleware,
            checkpointer=InMemorySaver()))
