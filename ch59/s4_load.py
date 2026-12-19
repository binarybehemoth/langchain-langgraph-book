"""Text that becomes objects: what loads() revives."""
import json
import os
import re
import warnings

from langchain_core.load import dumps, loads
from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate

warnings.simplefilter("ignore")      # loads() is beta: it warns


def attempt(label: str, text: str, **kw) -> None:
    try:
        got = loads(text, **kw)
        print(f"{label:15} {type(got).__name__}",
              repr(getattr(got, "content", got)))
    except ValueError as error:           # print the class only
        path = re.search(r"\((.*?)\) is not", str(error))[1]
        print(f"{label:15} refused:", path.split("'")[-2])


msg = dumps(HumanMessage("Where is LL-12006?", id="m1"))
attempt("message", msg, allowed_objects="messages")
chat = dumps(ChatPromptTemplate.from_messages([("human", "{q}")]))
attempt("prompt", chat, allowed_objects="messages")
attempt("prompt, listed", chat,
        allowed_objects=[ChatPromptTemplate])
shop = {"lc": 1, "type": "constructor", "id": ["larch", "Shop"]}
attempt("shop, all", json.dumps(shop), allowed_objects="all")

os.environ["SHOP_DEMO_SECRET"] = "invented-for-the-book"
secret = json.dumps({"lc": 1, "type": "secret",
                     "id": ["SHOP_DEMO_SECRET"]})
attempt("secret", secret, allowed_objects="messages")
attempt("secret, env on", secret, allowed_objects="messages",
        secrets_from_env=True)
del os.environ["SHOP_DEMO_SECRET"]
note = HumanMessage("Hi", id="m2", additional_kwargs={"note": {
    "lc": 1, "type": "secret", "id": ["SHOP_DEMO_SECRET"]}})
back = loads(dumps(note), allowed_objects="messages")
got = back.additional_kwargs["note"]
print(f"{'customer note':15} {type(got).__name__} {got['id']}")
