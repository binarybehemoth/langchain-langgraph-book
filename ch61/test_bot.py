"""The same three checks for the old and the new bot."""
import importlib
import os

import larch
from larch import shop
from larch.models import get_model, scripted

BOT = os.environ.get("BOT", "ch61.new_bot")     # which module
bot = importlib.import_module(BOT)


def test_chat_remembers():
    model = scripted("Hello Maya.", "Your name is Maya.")
    say = bot.chat(model)
    say("Hi, I am Maya.")
    assert say("What is my name?") == "Your name is Maya."
    assert "I am Maya" in str(model.last_turn.messages)


def test_agent_tracks():
    larch.reset()
    helper = bot.agent(get_model(), shop.open())
    out = helper.invoke(
        {"messages": [("user", "Where is my order LL-12006?")]})
    called = [c["name"] for m in out["messages"]
              for c in getattr(m, "tool_calls", [])]
    assert "track_shipment" in called
    assert "LL-12006" in out["messages"][-1].content


def test_polite():
    model = scripted("We are sorry for the delay.")
    assert bot.polite(model, "ur parcel is late") == (
        "We are sorry for the delay.")
    assert "ur parcel is late" in str(model.last_turn.messages)


if __name__ == "__main__":                  # run by the gate of 61.4
    from ch61.s4_gate import run_tests
    print(BOT, run_tests(BOT))
