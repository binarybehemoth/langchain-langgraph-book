"""Figure: the refund desk of s4_mixed.py, from its graph."""
from larch import draw

from ch44.s4_mixed import build

if __name__ == "__main__":
    print(draw.svg(build(), highlight=("agent",)))
