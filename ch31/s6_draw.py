"""Drawing a graph offline: its nodes and edges, ASCII, Mermaid."""
from ch31.s1_first import graph

drawing = graph.get_graph()            # a langchain_core Graph
print(list(drawing.nodes))
print(", ".join(f"{e.source}->{e.target}" for e in drawing.edges))
ascii_art = drawing.draw_ascii()       # needs grandalf
print(*ascii_art.splitlines(), sep="\n")   # os.linesep inside
mermaid = drawing.draw_mermaid()       # text, no network
print(mermaid.replace("\t", "  "))
