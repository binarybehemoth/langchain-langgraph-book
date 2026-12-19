from uuid import UUID

from langchain.messages import AIMessage, HumanMessage, RemoveMessage
from langgraph.graph.message import REMOVE_ALL_MESSAGES, add_messages

ask = ("user", "Where is LL-12006?")              # a tuple
reply = {"role": "assistant", "content": "It is late."}
chat = add_messages([], [ask, reply])
print([type(m).__name__ for m in chat], UUID(chat[0].id).version)

note = AIMessage("Card 4417 is on file.")          # built here
print("built with id:", note.id[:3] + "...")
masked = AIMessage("Card **** is on file.", id=note.id)
chat = add_messages(chat, [note])
chat = add_messages(chat, [masked])               # same id
print([m.content for m in chat])
print("again:", len(add_messages(chat, [masked])), "messages")

summary = HumanMessage("Summary: LL-12006 is late.")
wipe = RemoveMessage(id=REMOVE_ALL_MESSAGES)
print("wipe last: ", len(add_messages(chat, [summary, wipe])))
print("wipe first:", len(add_messages(chat, [wipe, summary])))
