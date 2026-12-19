"""Semantic chunking by hand: cut where neighbors differ most."""
import re

import numpy as np
from larch.embed import LsaEmbeddings
from larch.shop import handbook

sents, starts = [], []          # body sentences, section starts
for line in re.split(r"(?<=[.!?])\s+|\n+",
                     handbook.get("hb-001").text):
    if line.startswith("#"):
        starts.append(len(sents))        # a heading: note where
    elif line.strip():
        sents.append(line.strip())
v = np.array(LsaEmbeddings.for_handbook().embed_documents(sents))
sims = (v[:-1] * v[1:]).sum(axis=1)  # unit vectors: the cosine
cuts = [i + 1 for i, s in enumerate(sims)
        if s < np.percentile(sims, 20)]
print(len(sents), "sentences; cuts:", cuts)
print("section starts:", starts[1:])
print("cuts at a section start:", len(set(cuts) & set(starts)))
print("sentences per chunk:", *np.diff([0, *cuts, len(sents)]))
