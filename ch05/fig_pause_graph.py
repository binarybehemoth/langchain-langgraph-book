"""The figure of 5.4.3: s4_pause.py's graph, drawn from it."""
import contextlib
import io

from larch import draw

with contextlib.redirect_stdout(io.StringIO()):  # hide its run
    from ch05.s4_pause import graph

print(draw.svg(graph, width=800, highlight=("approve",)))
