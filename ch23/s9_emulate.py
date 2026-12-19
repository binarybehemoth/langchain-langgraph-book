"""A model plays a tool that does not exist yet (23.9)."""
import larch
from langchain.agents.middleware import LLMToolEmulator
from larch import shop
from larch.models import call, scripted

from ch21.support_agent import build_agent

ASK = {"messages": [("user", "Track LL-12006, refund LL-10423.")]}
CALLS = [call("track_shipment", order_id="LL-12006"),
         call("refund_order", order_id="LL-10423", amount=54.0,
              reason="defective igniter")]      # two in parallel
for tools in (["track_shipment"], None):
    larch.reset()
    carrier = scripted('{"status": "in_transit", "eta": "Dec 3"}',
                       loop=True)               # the emulator
    emulate = LLMToolEmulator(tools=tools, model=carrier)
    agent = build_agent(scripted(CALLS, "Done."),
                        middleware=[emulate])
    tracked = agent.invoke(ASK)["messages"][2].text
    refunds = shop.default().ledger(order_id="LL-10423")
    print(f"tools={tools}: {carrier.calls} emulated,",
          len(refunds), "refunds made")
    print("   track_shipment ->", tracked)
