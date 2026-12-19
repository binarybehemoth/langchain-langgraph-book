"""SVG figures drawn from the objects the code builds.

    from larch import draw
    text = draw.svg(agent)                  # a compiled graph
    text = draw.sequence(result["messages"])
    text = draw.timeline(graph.get_state_history(config))
    text = draw.steps(graph.get_state_history(config))
    text = draw.lanes([("process", "refund"), ...], [...])
    draw.save(text, "build/fig.svg")

The output is a complete SVG document in the house style of the
book (black, grays, one accent, Arial, fonts of at least 0.026
times the width), the same text on every run.
"""

from larch.draw.canvas import save
from larch.draw.graphs import svg
from larch.draw.history import timeline
from larch.draw.messages import sequence
from larch.draw.runs import lanes, steps

__all__ = ["lanes", "save", "sequence", "steps", "svg",
           "timeline"]
