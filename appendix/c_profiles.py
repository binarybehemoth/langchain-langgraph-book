"""What the installed packages know about a model: no request."""
import os

from langchain.chat_models import init_chat_model

for provider in ("OPENAI", "ANTHROPIC", "GOOGLE"):
    name = provider + "_API_KEY"       # objects are made, no call
    os.environ.setdefault(name, "not-a-key")

IDS = ["openai:gpt-6.3-astra", "openai:gpt-6.2-sol",
       "openai:gpt-6.1-terra", "openai:gpt-6-luna",
       "anthropic:claude-fable-5-2", "anthropic:claude-opus-5-5",
       "anthropic:claude-sonnet-5-5",
       "anthropic:claude-haiku-5-5",
       "google_genai:gemini-4-carbon",
       "google_genai:gemini-4-neon",
       "google_genai:gemini-4-hydrogen",
       "google_genai:gemini-3.8-flash", "ollama:qwen3:4b"]

for name in IDS:
    short = name.split(":", 1)[1]
    p = init_chat_model(name).profile       # a dict, or None
    if not p:
        print(f"{short:18} no profile")
        continue
    print(f"{short:18}{p['max_input_tokens']:>10,}"
          f"{p['max_output_tokens']:>9,}"
          f"  tools={p['tool_calling']}"
          f" schema={p['structured_output']}")
