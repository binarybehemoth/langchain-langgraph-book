"""One model object; the model and temperature chosen per call."""
import larch
from langchain.chat_models import init_chat_model
from larch import wire

larch.reset()
ask = "Where is my order LL-12006?"
with wire.serve(port=21061) as srv:
    model = init_chat_model("openai:larch-sim-1", api_key="larch",
                            base_url=srv.base_url, timeout=30,
                            configurable_fields=("model",
                                                 "temperature"))
    model.invoke(ask)
    model.invoke(ask, config={"configurable": {
        "model": "openai:larch-sim-1-mini", "temperature": 0.0}})
for body in srv.requests:
    print(body["model"], body.get("temperature"))
