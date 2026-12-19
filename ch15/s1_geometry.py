import numpy as np
from larch.embed import HashEmbeddings, LsaEmbeddings

sentences = ["How long do I have to send something back?",
             "What is the return window for unused items?",
             "Which stove fuel works best in winter?"]
for emb in (LsaEmbeddings.for_handbook(), HashEmbeddings()):
    vectors = np.array(emb.embed_documents(sentences))
    cosine = vectors @ vectors.T          # dot = cosine
    print(emb, "norms:", np.linalg.norm(vectors, axis=1))
    for name, row in zip("ABC", cosine):
        print(" ", name, row.round(3))
