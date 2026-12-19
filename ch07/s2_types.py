"""The four message classes, their extra fields and the short forms."""
from langchain.messages import (AIMessage, HumanMessage,
                                SystemMessage, ToolMessage)
from langchain_core.messages import convert_to_messages

result = {"order_id": "LL-12006", "status": "in_transit"}
convo = [
    SystemMessage("You are the shop assistant."),
    HumanMessage("Where is my order LL-12006?"),
    AIMessage("", tool_calls=[{"name": "track_shipment",
        "args": {"order_id": "LL-12006"}, "id": "c1"}]),
    ToolMessage(result, tool_call_id="c1"),     # a dict: a trap
]
for m in convo:
    print(f"{type(m).__name__:13} {m.type:6} id={m.id[:3]}...")
print("args:", convo[2].tool_calls[0]["args"])
tool = convo[3]
print("tool:", tool.tool_call_id, tool.status, tool.artifact)
print("content:", repr(tool.content))
print("equal:", HumanMessage("Hi") == HumanMessage("Hi"))

short = convert_to_messages([("system", "Be brief."),
    ("user", "Hi"), ("assistant", "Hello!"),
    ("developer", "No emoji."), "Thanks"])
print([type(m).__name__.removesuffix("Message") for m in short])
print(short[3].additional_kwargs, "| id:", short[0].id)
