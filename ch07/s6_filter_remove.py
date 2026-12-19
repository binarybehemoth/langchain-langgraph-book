"""Filtering, merging and removing messages by id."""
from langchain.messages import AIMessage, HumanMessage, RemoveMessage
from langchain_core.messages import filter_messages, merge_message_runs
from langgraph.graph.message import REMOVE_ALL_MESSAGES, add_messages

from ch07.s6_history import ids, maya_history

history = maya_history()
no_tools = filter_messages(history, exclude_tool_calls=True)
print("no tool calls:", ids(no_tools))
pair = [HumanMessage("My stove arrived broken.", id="x1"),
        HumanMessage("It is order LL-10423.", id="x2")]
merged = merge_message_runs(pair)
print(len(merged), merged[0].id, repr(merged[0].content))

state = add_messages([], history[:5])            # s h1 a1 t1 f1
state = add_messages(state, [RemoveMessage(id="a1"),
                             RemoveMessage(id="t1")])
print("removed: ", ids(state))
fix = AIMessage("LL-10187 was delivered on January 15.", id="f1")
state = add_messages(state, [fix])            # same id: replaced
print("replaced:", ids(state), "|", state[-1].content)
state = add_messages(state, [RemoveMessage(REMOVE_ALL_MESSAGES),
                             HumanMessage("Hi again.", id="n1")])
print("cleared: ", ids(state))
