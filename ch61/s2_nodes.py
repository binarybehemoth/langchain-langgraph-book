"""The old and the new agent, node by node."""
import larch
from larch import shop
from larch.models import call, scripted
from ch61 import new_bot, old_bot

ASK = {"messages": [("user", "Where is my order LL-12006?")]}
for bot in (old_bot, new_bot):
    larch.reset()
    model = scripted(call("track_shipment", order_id="LL-12006"),
                     "It is late: no scan for 8 days.")
    helper = bot.agent(model, shop.open())
    nodes = list(helper.get_graph().nodes)[1:-1]
    steps = [next(iter(part["data"])) for part in
             helper.stream(ASK, stream_mode="updates", version="v2")]
    print(bot.__name__, "nodes:", *nodes, "| updates:", *steps)
