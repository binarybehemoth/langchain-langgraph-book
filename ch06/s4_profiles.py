"""Five profiles, and what each class does with temperature."""
import json

from langchain.chat_models import init_chat_model
from larch.show import table

KEYS = ("max_input_tokens", "max_output_tokens",
        "structured_output", "temperature")
rows = []
for spec in ("openai:gpt-6-luna", "openai:gpt-6.3-astra",
             "anthropic:claude-opus-5-5",
             "anthropic:claude-sonnet-5-5",
             "anthropic:claude-haiku-5-5"):
    model = init_chat_model(spec, api_key="sk-placeholder",
                            temperature=0.2)
    try:                                # private: only to look
        body = json.dumps(model._get_request_payload("Hi"))
        sent = "sent" if '"temperature"' in body else "dropped"
    except ValueError:
        sent = "refused"
    rows.append([spec.split(":")[1]]
                + [model.profile[k] for k in KEYS] + [sent])
table(rows, headers=["model", "input", "output", "struct", "temp",
                     "0.2"])
