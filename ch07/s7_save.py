"""Saving a conversation as JSON and loading it back."""
import json
import warnings

from langchain_core.load import dumpd, load
from langchain_core.messages import messages_from_dict, messages_to_dict

from ch07.s6_history import maya_history

history = maya_history()
text = json.dumps(messages_to_dict(history))     # into a database
back = messages_from_dict(json.loads(text))
print(len(text), "characters; equal:", back == history)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    load(dumpd(history))                          # no allow-list
print([w.category.__name__ for w in caught])
print(load(dumpd(history), allowed_objects="messages") == history)
