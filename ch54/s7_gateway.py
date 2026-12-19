"""Where would the requests go, with whose key? Sends nothing."""
import os
import re

KEYS = "" if os.environ.get("LARCH_MODEL") else \
    r"KEY|(?<!TIK)TOKEN|SECRET|PASSWORD|"
for name in list(os.environ):       # no key, no tracing variable
    if re.search(KEYS + r"^OTEL_|^LANGSMITH_|^LANGCHAIN_", name):
        del os.environ[name]
os.environ["LANGSMITH_ENDPOINT"] = "http://127.0.0.1:9"
os.environ["LANGCHAIN_ENDPOINT"] = "http://127.0.0.1:9"
os.environ["LANGSMITH_CONFIG_FILE"] = "no-login-profile.json"

from langchain_openai import ChatOpenAI

for name in ("OPENAI_API_BASE", "OPENAI_BASE_URL"):
    os.environ.pop(name, None)      # only this file's settings

WHOSE = {"made-up-provider-key": "the provider's key",
         "made-up-gateway-key": "the gateway's key",
         "made-up-code-key": "the provider's key, from the code"}
os.environ["OPENAI_API_KEY"] = "made-up-provider-key"
os.environ["LANGSMITH_GATEWAY_API_KEY"] = "made-up-gateway-key"


def where(label, **kwargs):
    model = ChatOpenAI(model="gpt-6-luna", **kwargs)  # no request
    key = WHOSE.get(model.openai_api_key.get_secret_value())
    print(f"{label:17}{model.openai_api_base}\n{'':17}{key}")


os.environ["LANGSMITH_GATEWAY"] = "true"
where("gateway on")
where("base_url in code", base_url="http://127.0.0.1:9/v1")
where("api_key in code", api_key="made-up-code-key")
