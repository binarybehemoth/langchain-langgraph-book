"""The client keeps the history and sends all of it every turn."""
import httpx

import larch
from larch import wire

larch.reset()
KEY = {"Authorization": "Bearer larch"}
system = {"role": "system", "content": "Be brief and polite."}
history = [system]
with wire.serve(port=21041) as srv:
    def chat(messages):
        body = {"model": "larch-sim-1", "messages": messages}
        url = srv.base_url + "/chat/completions"
        return httpx.post(url, json=body, headers=KEY).json()

    for text in ["Hi, my name is Sofia.",
                 "Where is my order LL-12006?",
                 "Which order did I ask about?"]:
        history.append({"role": "user", "content": text})
        data = chat(history)
        history.append(data["choices"][0]["message"])  # remember
        print(len(history) - 1, "messages sent,",
              data["usage"]["prompt_tokens"], "prompt tokens")
    alone = chat([system, history[-2]])  # the last question only
print("with history:", history[-1]["content"])
print("alone:", alone["choices"][0]["message"]["content"])
