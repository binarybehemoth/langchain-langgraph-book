"""The agent loop by hand: call the model, run its tools."""
import larch
from langchain.messages import HumanMessage
from larch.models import get_model
from larch.shop.tools import SUPPORT_NAMES, make_tools
from larch.show import show

larch.reset()
tools = {t.name: t for t in make_tools(names=SUPPORT_NAMES)}
model = get_model().bind_tools(list(tools.values()))
messages = [HumanMessage("Where is my order LL-12006? "
                         "sofia.brandt@mailhaven.example")]

while True:
    reply = model.invoke(messages)      # 1. the model decides
    messages.append(reply)
    if not reply.tool_calls:            # 2. no tool call: done
        break
    for call in reply.tool_calls:       # 3. act and report back
        result = tools[call["name"]].invoke(call)
        messages.append(result)         # a ToolMessage

show(messages, tool_lines=1)
