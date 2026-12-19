"""The keys of the agent's state, with one key of your own."""
from langchain.agents import AgentState

from ch21.support_agent import build_agent


class ShopState(AgentState):
    verified: bool                  # yours: set by your own code


agent = build_agent(state_schema=ShopState)
for key, channel in agent.channels.items():
    if not key.startswith(("__", "branch:")):  # internal ones
        print(f"{key:20} {type(channel).__name__}")
print("in: ", list(agent.get_input_jsonschema()["properties"]))
print("out:", list(agent.get_output_jsonschema()["properties"]))
