"""Figure of 34.1: the graph that build() compiles."""
from larch import draw
from larch.models import scripted

from ch34.agent_graph import build

print(draw.svg(build(scripted("x"))))
