"""Figure 15.1: recall@10 against time per query, HNSW and IVF.

Same data and indexes as s5_ann.py, with more settings of each knob.
Times are wall-clock on one thread (best of three) and vary a little.
"""
import time

import faiss
import numpy as np
from larch import plots
from matplotlib.ticker import FuncFormatter

rng = np.random.default_rng(0)
centers = rng.normal(size=(200, 128))
x = centers[rng.integers(0, 200, 50_500)]
x += rng.normal(0, 0.6, x.shape)
x = (x / np.linalg.norm(x, axis=1, keepdims=True)).astype("f4")
data, queries = x[:50_000], x[50_000:]
faiss.omp_set_num_threads(1)
exact = faiss.IndexFlatL2(128)
hnsw = faiss.IndexHNSWFlat(128, 8)
ivf = faiss.IndexIVFFlat(faiss.IndexFlatL2(128), 128, 256)
ivf.train(data)
for index in (exact, hnsw, ivf):
    index.add(data)
truth = exact.search(queries, 10)[1]


def run(index, setting=""):
    if setting:
        faiss.ParameterSpace().set_index_parameters(index, setting)
    best = None
    for _ in range(3):
        start = time.perf_counter()
        found = index.search(queries, 10)[1]
        ms = (time.perf_counter() - start) * 1000 / len(queries)
        best = ms if best is None else min(best, ms)
    recall = np.mean([len(set(f) & set(t)) / 10
                      for f, t in zip(found, truth)])
    return best, float(recall)


t_exact, _ = run(exact)
curves = {
    "HNSW, M = 8 (efSearch)": [
        (v, *run(hnsw, f"efSearch={v}")) for v in (10, 20, 40, 80, 160, 320)],
    "IVF, 256 lists (nprobe)": [
        (v, *run(ivf, f"nprobe={v}")) for v in (1, 2, 4, 8, 16)],
}
for name, points in curves.items():
    print(name, [(v, round(ms, 3), round(r, 3)) for v, ms, r in points])
print("exact", round(t_exact, 3))

fig, ax = plots.fig(height=2.0)
for i, (name, points) in enumerate(curves.items()):
    ax.plot([p[1] for p in points], [p[2] for p in points],
            color=plots.INKS[i], linestyle=plots.STYLES[i],
            marker=plots.MARKERS[i], markersize=4,
            markerfacecolor="white" if i else plots.INKS[0],
            label=name, zorder=2)
    for v, ms, r in points:                 # HNSW below, IVF above
        ax.annotate(str(v), (ms, r), xytext=(-4, 5) if i else (4, -11),
                    textcoords="offset points", fontsize=plots.MIN_PT)
ax.plot([t_exact], [1.0], marker="s", color="black", linestyle="none",
        label="exact (flat)", zorder=3)
ax.set_xscale("log")
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
ax.set_xlabel("milliseconds per query (one thread, log scale)")
ax.set_ylabel("recall@10")
ax.set_ylim(0.55, 1.05)
ax.legend(loc="lower right")
print(plots.save(fig, "ch15-ann"))
