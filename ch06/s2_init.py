"""Four providers from four strings, and one string that fails."""
from langchain.chat_models import init_chat_model

for spec in ("openai:gpt-6-luna", "anthropic:claude-opus-5-5",
             "google_genai:gemini-4-hydrogen", "ollama:qwen3:4b",
             "qwen3:4b"):
    try:
        model = init_chat_model(spec, api_key="sk-placeholder")
        print(f"{spec:31}{type(model).__name__}")
    except ValueError as e:
        print(f"{spec:31}ValueError\n  {str(e).split('. ')[0]}")
