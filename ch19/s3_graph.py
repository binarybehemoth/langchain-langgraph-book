"""A knowledge graph of the handbook, built without a model."""
import re

import networkx as nx
from larch.shop import handbook

g = nx.DiGraph()
for d in handbook.load():
    g.add_node(d.id, title=d.title, status=d.metadata["status"])
for d in handbook.load():
    cited = set(re.findall(r"hb-\d{3}", d.text)) - {d.id}
    for ref in sorted(cited):
        g.add_edge(d.id, ref, relation="cites")
    if newer := d.metadata.get("superseded_by"):    # front matter
        g.add_edge(d.id, newer, relation="superseded_by")
print(g.number_of_nodes(), "documents,", g.number_of_edges(),
      "edges")
top = sorted(g.in_degree, key=lambda p: (-p[1], p[0]))[:3]
print("most cited:", ", ".join(f"{n} ({k})" for n, k in top))

if __name__ == "__main__":
    from ch15.index import handbook_store

    review = {n for n in g.predecessors("hb-001")
              if g.nodes[n]["status"] == "current"}
    newer = [n for n, e in g["hb-002"].items()
             if e["relation"] == "superseded_by"]
    print("review when hb-001 changes:", len(review), "documents")
    print("hb-002 was replaced by", newer)
    hits = handbook_store().similarity_search(
        "Which documents refer to the returns and exchanges "
        "policy?", k=18)
    found = {h.metadata["doc_id"] for h in hits}
    print(f"vector search, 18 chunks: {len(found)} documents, "
          f"{len(found & review)} of the {len(review)}")
