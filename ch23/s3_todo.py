"""A to-do list in the state, and what it adds to every call."""
import larch
from langchain.agents.middleware import TodoListMiddleware
from larch import tokens
from larch.models import call, scripted

from ch21.support_agent import build_agent

PLAN = call("write_todos", todos=[
    {"content": "Look up LL-10877", "status": "in_progress"},
    {"content": "Open an approval ticket", "status": "pending"}])
ASK = {"messages": [("user", "Refund my tent, LL-10877.")]}

larch.reset()
todo = TodoListMiddleware()
model = scripted(PLAN, "I have a plan.")
out = build_agent(model, middleware=[todo]).invoke(ASK)
for item in out["todos"]:                   # a new state key
    print(f"{item['status']:12}{item['content']}")
extra = tokens.count_tools(todo.tools)
print("every call: prompt +", tokens.count(todo.system_prompt),
      f"tokens, tool schema + {extra:,}")
