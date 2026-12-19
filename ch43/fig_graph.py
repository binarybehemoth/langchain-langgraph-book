"""The figure of 43.4: the supervisor graph, drawn from the
compiled graph by larch.draw.svg; paste the output into an svg
fence."""
from larch import draw

from ch43.supervisor_graph import build

if __name__ == "__main__":
    print(draw.svg(build()))
