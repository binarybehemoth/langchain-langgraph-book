"""Helper for Table 6.1 (not printed): the standard parameters on
two provider classes, read from the constructed objects."""
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI

STANDARD = ("temperature", "max_tokens", "timeout", "max_retries",
            "stop", "base_url", "api_key", "rate_limiter")


def field_for(cls, name):
    """The pydantic field that a standard name sets (name or alias)."""
    for field, info in cls.model_fields.items():
        if field == name or info.alias == name:
            return field
    return None


models = (ChatOpenAI(model="gpt-6-luna", api_key="sk-placeholder"),
          ChatAnthropic(model="claude-opus-5-5",
                        api_key="sk-placeholder"))
for name in STANDARD:
    cells = []
    for m in models:
        field = field_for(type(m), name)
        value = getattr(m, field) if field else "-"
        if name == "api_key":
            value = "SecretStr" if value else value
        cells.append(f"{field}={value!r}" if field != name
                     else repr(value))
    print(f"{name:13}" + " | ".join(cells))
