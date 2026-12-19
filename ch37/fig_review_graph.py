"""Figure of 37.6.3: the agent graph of 34.4 with review_node."""
from larch import draw
from larch.models import scripted

from ch34.agent_graph import build

graph = build(scripted("x"), review=("refund_order",))
print(draw.svg(graph, highlight=("review",)))
