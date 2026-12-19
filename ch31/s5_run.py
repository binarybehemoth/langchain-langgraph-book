"""Compiling and running: a name, batch and stream."""
from ch31.s1_first import builder

graph = builder.compile(name="tickets")
tickets = [{"text": "Refund please: the stove is broken."},
           {"text": "Do you ship to Canada?"}]
for out in graph.batch(tickets):                 # in parallel
    print(graph.name, "|", out["label"], "|", out["reply"])
for update in graph.stream(tickets[1]):          # one per step
    print(update)
