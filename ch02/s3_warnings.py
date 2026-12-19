"""Warnings from the installed stack, and one made an error."""
import warnings

from langchain.messages import AIMessage
from langchain_core._api import LangChainDeprecationWarning
from langchain_core.load import dumpd, load
from langgraph.prebuilt import create_react_agent
from larch.models import scripted

reply = AIMessage("Your parcel left Salt Lake City.")
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    create_react_agent(scripted("Hello."), [])   # deprecated
    load(dumpd(reply))                           # beta, and more
    reply.text()                                 # old method form
for w in caught:
    print(w.category.__name__, "<-", w.category.__base__.__name__)

warnings.simplefilter("error", LangChainDeprecationWarning)
try:
    reply.text()
except LangChainDeprecationWarning as error:
    print("raised:", type(error).__name__)
