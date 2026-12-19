"""Tests that pin the settings of pytest.ini (49.7)."""
import pytest
from langgraph.warnings import LangGraphDeprecationWarning
from larch.models import scripted

from ch21.support_agent import build_agent


async def test_async_needs_no_decorator():   # asyncio_mode = auto
    agent = build_agent(scripted("Hello, how can I help?"))
    out = await agent.ainvoke({"messages": [("user", "Hi")]})
    assert out["messages"][-1].text == "Hello, how can I help?"


def test_a_deprecated_api_is_an_error():     # filterwarnings
    from langgraph.prebuilt import create_react_agent
    with pytest.raises(LangGraphDeprecationWarning) as e:
        create_react_agent(scripted("Hi."), [])
    assert "create_agent" in str(e.value)


@pytest.mark.integration
def test_a_real_model_answers():          # deselected by default
    from langchain.chat_models import init_chat_model
    model = init_chat_model("openai:gpt-6-luna")   # needs a key
    agent = build_agent(model, tools=[])
    out = agent.invoke({"messages": [("user", "Say OK.")]})
    assert out["messages"][-1].text


if __name__ == "__main__":
    from ch49.check import check
    check(__file__)
