"""Ask the service; print each event and when it was sent."""
import json
from textwrap import shorten

import httpx
import larch
from larch import clock
from larch.models import get_model
from larch.shop import gold

from ch55.serve import running
from ch62.docqa import serve

larch.reset()
serve.MODEL = get_model(seed=0)        # errs at documented rates
serve.NOW = clock.elapsed              # virtual seconds
q44 = gold.questions[43].question
with running(serve.app, 21620) as url, httpx.Client(
        base_url=url, timeout=30) as http:
    with http.stream("POST", "/ask", json={"text": q44}) as reply:
        print(reply.status_code, reply.headers["content-type"])
        for line in reply.iter_lines():
            if line.startswith("event:"):
                event = line.removeprefix("event: ")
            elif line.startswith("data:"):
                data = json.loads(line.removeprefix("data: "))
                text = data.get("stage") or (
                    f"{data['sources']} {data['answer']}")
                print(f"{data['after']:5.2f} s  {event:6}",
                      shorten(text, 44, placeholder=" ..."))
