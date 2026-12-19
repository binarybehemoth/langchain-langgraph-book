"""write_todos in a deep agent: the list after every step."""
from deepagents import create_deep_agent
from langchain.agents.middleware import TodoListMiddleware

import larch
from larch.models import call, scripted

def plan(marks):                         # x done, > doing, . next
    steps = ("Query the quarter's orders", "Delegate lookups",
             "Write /returns/report.md")
    status = {"x": "completed", ">": "in_progress",
              ".": "pending"}
    return call("write_todos", todos=[
        {"content": s, "status": status[k]}
        for s, k in zip(steps, marks)])

larch.reset()
model = scripted(plan(">.."), plan("x>."), plan("xx>"), "Done.")
agent = create_deep_agent(model,
                          middleware=[TodoListMiddleware()])
mark = {"completed": "x", "in_progress": ">", "pending": "."}
for part in agent.stream({"messages": [("user", "Report.")]},
                         stream_mode="updates", version="v2"):
    for node, update in part["data"].items():
        if update and "todos" in update:
            print(f"after call {model.calls}, {node}:",
                  *(mark[t["status"]] for t in update["todos"]))
print(f"{model.calls} calls; the last read "
      f"{model.last_turn.input_tokens:,} tokens")
