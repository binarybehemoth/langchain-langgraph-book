"""Which settings does this process see? Never print a key."""
import os

from dotenv import find_dotenv, load_dotenv

print(".env file found:", bool(find_dotenv()))
load_dotenv()          # adds its values; existing ones win
for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY",
             "GOOGLE_API_KEY", "LARCH_MODEL"):
    state = "set" if os.environ.get(name) else "not set"
    print(f"{name:18} {state}")
