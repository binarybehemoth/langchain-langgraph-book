"""Tests of larch.embed: LsaEmbeddings and HashEmbeddings."""

from __future__ import annotations

import asyncio
import importlib
import importlib.util

import numpy as np
import pytest
from langchain_core.vectorstores import InMemoryVectorStore

from larch.embed import HashEmbeddings, LsaEmbeddings, features

CORPUS = [
    "Refunds: we pay your money back to the original card. A "
    "refund takes five business days.",
    "Our money back guarantee: if a stove fails, we refund "
    "you in full.",
    "Tent care: dry the tent before storage and clean the fly "
    "with fresh water.",
    "Store your tent dry and clean; never pack away a wet "
    "tent fly.",
    "Boot fitting: try boots with hiking socks and leave room "
    "for your toes.",
    "Boot sizes: measure your foot length; boots should fit "
    "snugly at the heel.",
]


def cosine(a: list[float], b: list[float]) -> float:
    return float(np.dot(a, b))


@pytest.fixture
def lsa(tmp_path, monkeypatch) -> LsaEmbeddings:
    monkeypatch.setenv("LARCH_CACHE_DIR", str(tmp_path))
    return LsaEmbeddings.fit(CORPUS, dims=4, seed=0)


def test_features_share_pieces_across_word_forms():
    a, b = features("refunded"), features("refund")
    assert "w:refund" in a and "w:refund" in b
    assert "c:#ref" in a
    assert features("boot fitting")["b:boot_fit"] == 1


@pytest.mark.parametrize("make", [
    lambda: HashEmbeddings(dims=64),
    lambda: LsaEmbeddings.fit(CORPUS, dims=4, cache=False),
])
def test_unit_vectors_fixed_size_and_deterministic(make):
    emb = make()
    docs = emb.embed_documents(CORPUS)
    assert len(docs) == len(CORPUS)
    for v in docs:
        assert len(v) == emb.dims
        assert np.linalg.norm(v) == pytest.approx(1.0)
    assert emb.embed_query("refund") == emb.embed_query("refund")
    assert make().embed_query("tent care") == \
        emb.embed_query("tent care")


def test_lsa_pads_to_dims_and_handles_unknown_words(lsa):
    wide = LsaEmbeddings.fit(CORPUS, dims=128, cache=False)
    assert len(wide.embed_query("refund")) == 128
    assert wide.embed_query("zzzz qqqq") == [0.0] * 128


def test_lsa_learns_words_from_shared_documents(lsa):
    # "guarantee" occurs only in CORPUS[1], next to "refund" and
    # "money back"; LSA places CORPUS[0], which never says
    # "guarantee", close to it as well.
    q = lsa.embed_query("guarantee")
    docs = lsa.embed_documents(CORPUS)
    sims = [cosine(q, d) for d in docs]
    assert sims[0] > max(sims[2:]) + 0.3
    h = HashEmbeddings()
    hq = h.embed_query("guarantee")
    hd = h.embed_documents(CORPUS)
    assert cosine(hq, hd[0]) < 0.2  # no shared features


def test_lsa_cache_on_disk(tmp_path, monkeypatch):
    monkeypatch.setenv("LARCH_CACHE_DIR", str(tmp_path))
    first = LsaEmbeddings.fit(CORPUS, dims=4)
    files = list(tmp_path.glob("lsa-*.npz"))
    assert len(files) == 1
    second = LsaEmbeddings.fit(CORPUS, dims=4)
    assert second.embed_query("tent") == first.embed_query("tent")
    assert second.vocab == first.vocab


def test_vector_store_search_and_async(lsa):
    for emb in (lsa, HashEmbeddings()):
        store = InMemoryVectorStore.from_texts(
            CORPUS, emb, metadatas=[{"i": i} for i in
                                    range(len(CORPUS))])
        hits = store.similarity_search("how to store a wet tent",
                                       k=2)
        assert {h.metadata["i"] for h in hits} <= {2, 3}

    async def main():
        a = await lsa.aembed_query("boots")
        b = await lsa.aembed_documents(["boots"])
        return a, b

    a, b = asyncio.run(main())
    assert a == lsa.embed_query("boots")
    assert b == [a]


# ---------------------------------------------------------------
# The handbook (needs builder B's larch.shop)
# ---------------------------------------------------------------


def _gold_questions():
    if importlib.util.find_spec("larch.shop") is None:
        return None
    try:
        gold = importlib.import_module("larch.shop.gold")
        importlib.import_module("larch.shop.handbook")
    except ImportError:
        return None
    return getattr(gold, "questions", None)


QUESTIONS = _gold_questions()


def _field(item, *names):
    for n in names:
        value = item.get(n) if isinstance(item, dict) else \
            getattr(item, n, None)
        if value:
            return value
    return None


@pytest.mark.skipif(QUESTIONS is None,
                    reason="larch.shop gold set not built yet")
def test_handbook_retrieval_top3_at_least_70_percent(capsys):
    from larch.embed import handbook_chunks

    emb = LsaEmbeddings.for_handbook()
    assert LsaEmbeddings.for_handbook() is emb  # memoized
    chunks = handbook_chunks()
    store = InMemoryVectorStore.from_texts(
        [t for _, t in chunks], emb,
        metadatas=[{"id": i} for i, _ in chunks])
    asked = hits = 0
    for q in QUESTIONS:
        kind = _field(q, "type", "kind") or ""
        ids = _field(q, "doc_ids", "supporting", "support_ids",
                     "sources", "ids") or []
        if kind == "unanswerable" or not ids:
            continue
        text = _field(q, "question", "text")
        found: list[str] = []
        for doc in store.similarity_search(text, k=12):
            if doc.metadata["id"] not in found:
                found.append(doc.metadata["id"])
        asked += 1
        hits += bool(set(found[:3]) & set(ids))
    rate = hits / asked
    with capsys.disabled():
        print(f"\nLSA top-3 retrieval: {hits}/{asked} "
              f"= {rate:.0%}")
    assert asked >= 50
    assert rate >= 0.70
