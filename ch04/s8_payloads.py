"""One conversation as three providers' requests (not sent)."""
from langchain.messages import (AIMessage, HumanMessage,
                                SystemMessage, ToolMessage)
from langchain.tools import tool
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI


@tool
def track_shipment(order_id: str) -> dict:
    """Where the parcel of an order is now."""
    return {}


TOOLS = [track_shipment]
msgs = [SystemMessage("You are the shop assistant."),
        HumanMessage("Where is my order LL-12006?"),
        AIMessage("", tool_calls=[{"name": "track_shipment",
                  "id": "c1", "args": {"order_id": "LL-12006"}}]),
        ToolMessage('{"late": true}', tool_call_id="c1")]


def schema_key(d):                     # the key that holds a dict
    return next(k for k, v in d.items() if isinstance(v, dict))


def kind(x):
    return type(x).__name__


def aspects(o, a, g):
    """Read four things from each request body."""
    o_call = o["messages"][2]["tool_calls"][0]["function"]
    g_tool = g["config"].tools[0].function_declarations[0]
    g_call, g_result = g["contents"][1].parts[0], g["contents"][2]
    return [("", "openai", "anthropic", "gemini"),
            ("system", o["messages"][0]["role"] + " message",
             "system" * ("system" in a),
             "config" * bool(g["config"].system_instruction)),
            ("schema", schema_key(o["tools"][0]["function"]),
             schema_key(a["tools"][0]),
             schema_key(g_tool.model_dump())),
            ("args", kind(o_call["arguments"]),
             kind(a["messages"][1]["content"][0]["input"]),
             kind(g_call.function_call.args)),
            ("result", o["messages"][3]["role"] + " message",
             a["messages"][2]["content"][0]["type"],
             *g_result.parts[0].model_dump(exclude_none=True))]


KW = {"api_key": "placeholder"}              # built, never called
oa = ChatOpenAI(model="gpt-6-luna", use_responses_api=False, **KW)
an = ChatAnthropic(model="claude-opus-5-5", **KW)
ge = ChatGoogleGenerativeAI(model="gemini-4-hydrogen", **KW)
o = oa._get_request_payload(msgs, **oa.bind_tools(TOOLS).kwargs)
a = an._get_request_payload(msgs, **an.bind_tools(TOOLS).kwargs)
g = ge._prepare_request(msgs, **ge.bind_tools(TOOLS).kwargs)
for row in aspects(o, a, g):
    print(f"{row[0]:8}" + "".join(f"{c:19}" for c in row[1:]))
auto = ChatOpenAI(model="gpt-6-luna", **KW)  # left to choose
print("default with tools:", list(auto._get_request_payload(
    msgs, **auto.bind_tools(TOOLS).kwargs)))
