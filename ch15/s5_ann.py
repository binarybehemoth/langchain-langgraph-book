import time

import faiss
import numpy as np

rng = np.random.default_rng(0)
centers = rng.normal(size=(200, 128))    # 200 topics
x = centers[rng.integers(0, 200, 50_500)]
x += rng.normal(0, 0.6, x.shape)         # spread around them
x = (x / np.linalg.norm(x, axis=1, keepdims=True)).astype("f4")
data, queries = x[:50_000], x[50_000:]   # unit length
faiss.omp_set_num_threads(1)
exact = faiss.IndexFlatL2(128)           # compares with all
hnsw = faiss.IndexHNSWFlat(128, 8)       # 8 links per vector
ivf = faiss.IndexIVFFlat(faiss.IndexFlatL2(128), 128, 256)
ivf.train(data)                          # 256 clusters
for index in (exact, hnsw, ivf):
    index.add(data)
truth = exact.search(queries, 10)[1]
for index, knob in ((exact, ""), (hnsw, "efSearch=10"),
                    (hnsw, "efSearch=40"), (hnsw, "efSearch=160"),
                    (ivf, "nprobe=1"), (ivf, "nprobe=4")):
    if knob:
        faiss.ParameterSpace().set_index_parameters(index, knob)
    start = time.perf_counter()
    found = index.search(queries, 10)[1]
    ms = (time.perf_counter() - start) * 1000 / len(queries)
    recall = np.mean([len(set(f) & set(t)) / 10
                      for f, t in zip(found, truth)])
    print(f"{knob or 'exact':13}recall {recall:.3f}  {ms:.2f} ms")
