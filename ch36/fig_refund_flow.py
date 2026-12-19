"""Figure in 36.3: the refund workflow as larch.draw renders it,
with the two nodes that have side effects highlighted."""
from larch import draw

from ch36.refund_flow import build

print(draw.svg(build(), highlight=("refund", "notify")))
