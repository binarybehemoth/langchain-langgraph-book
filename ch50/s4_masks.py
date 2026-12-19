"""What would leave the machine, and what the masks take out."""
import os
import re

# First lines of every file of this chapter: no trace and no key
# can leave this machine, whatever the shell holds (50.3.1).
for name in list(os.environ):
    if re.search(r"KEY|(?<!TIK)TOKEN|SECRET|PASSWORD|^OTEL_"
                 r"|^LANGSMITH_|^LANGCHAIN_", name):
        del os.environ[name]
os.environ["LANGSMITH_ENDPOINT"] = "http://127.0.0.1:9"
os.environ["LANGCHAIN_ENDPOINT"] = "http://127.0.0.1:9"
os.environ["LANGSMITH_CONFIG_FILE"] = "no-login-profile.json"
os.environ["LANGSMITH_DISABLE_RUN_COMPRESSION"] = "true"  # plain

from ch21.support_agent import build_agent
from ch50.listener import Listener, listen
from langchain.agents.middleware import PIIMiddleware
from langchain_core.tracers.langchain import LangChainTracer
from langsmith import Client, tracing_context
from langsmith.anonymizer import create_anonymizer
from larch.models import call, scripted

KEY = "lsv2_pt_made_up_for_this_book"   # made up: no account
MAIL = "sofia.brandt@mailhaven.example"
CARD = "4111 1111 1111 1111"
ASK = {"messages": [
    ("user", f"Where is LL-12006? {MAIL} I paid with {CARD}.")]}
RULES = create_anonymizer([
    {"pattern": r"[\w.+-]+@[\w.-]+", "replace": "<email>"},
    {"pattern": r"\b(?:\d[ -]?){13,16}\b", "replace": "<card>"}])

def sent(url, local=False, **masks):
    """Run the agent once; return what a service would get."""
    Listener.got.clear()
    client = Client(api_url=url, api_key=KEY, **masks)
    model = scripted(call("get_order", order_id="LL-12006"),
                     "Late.")
    agent = build_agent(model, middleware=[
        PIIMiddleware("credit_card", strategy="mask")])
    if local:                         # "local" tracing, no tracer
        with tracing_context(enabled="local", client=client):
            agent.invoke(ASK)
    else:
        tracer = LangChainTracer(client=client)
        agent.invoke(ASK, {"callbacks": [tracer]})
    client.flush()
    assert CARD not in str(model.last_turn.messages)  # was masked
    return b"".join(body for _, _, body in Listener.got).decode()


with listen(21500) as url:
    print(f"{'':26}  size  mail card name")
    for label, local, masks in (
            ("as it is", False, {}),
            ("hide_inputs", False, {"hide_inputs": True}),
            ("hide inputs and outputs", False,
             {"hide_inputs": True, "hide_outputs": True}),
            ("anonymizer: email, card", False,
             {"anonymizer": RULES}),
            ('enabled="local", no tracer', True, {})):
        text = sent(url, local, **masks)
        counts = [text.count(x) for x in (MAIL, CARD, "Brandt")]
        print(f"{label:26}{len(text) // 1000:3} kB",
              "".join(f"{n:5}" for n in counts))
