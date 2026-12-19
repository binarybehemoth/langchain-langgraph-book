"""A second model picks the tools for each call (23.4.1)."""
import larch
from langchain.agents.middleware import LLMToolSelectorMiddleware
from larch import tokens
from larch.models import call, scripted
from larch.shop.tools import many

from ch21.support_agent import build_agent

larch.reset()
forty = many(40)                     # 12 shop tools, 28 others
selector = scripted({"tools": ["get_order", "track_shipment"]},
                    loop=True)
model = scripted(call("track_shipment", order_id="LL-12006"),
                 "It is late.")
agent = build_agent(model, tools=forty, middleware=[
    LLMToolSelectorMiddleware(model=selector, max_tools=2,
                              always_include=["create_ticket"])])
agent.invoke({"messages": [("user", "Where is LL-12006? "
                            "sofia.brandt@mailhaven.example")]})
print("model saw:", [t["function"]["name"]
                     for t in model.last_turn.tools])
print(f"model: {model.calls} calls, last "
      f"{model.last_turn.input_tokens:,} tokens; 40 schemas "
      f"{tokens.count_tools(forty):,}")
print(f"selector: {selector.calls} calls, last "
      f"{selector.last_turn.input_tokens:,} tokens, given",
      [m.type for m in selector.last_turn.messages])
