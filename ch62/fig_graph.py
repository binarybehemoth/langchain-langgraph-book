"""The figure of 62.1: the answering graph as compiled."""
from larch import draw

from ch62.docqa.graph import build

print(draw.svg(build()))
