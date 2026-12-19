"""Where a key shows, and where it does not."""
import json

from langchain.tools import ToolRuntime, tool
from langchain_core.load import dumps
from langchain_openai import ChatOpenAI

model = ChatOpenAI(model="gpt-6-luna", api_key="made-up-0000",
                   base_url="http://127.0.0.1:9/v1")  # not called
print("repr :", repr(model.openai_api_key))
saved = json.loads(dumps(model))["kwargs"]
print("dumps:", saved["openai_api_key"])
print("value:", model.openai_api_key.get_secret_value())


@tool
def carrier_status(order_id: str, runtime: ToolRuntime) -> str:
    """Ask the carrier where a parcel is."""
    key = runtime.context["carrier_key"]    # never from the model
    return f"asked with a key of {len(key)} characters"


schema = carrier_status.tool_call_schema.model_json_schema()
print("model sees:", list(schema["properties"]))
