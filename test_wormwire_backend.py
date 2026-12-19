"""Conformance + contract tests for the WormDB domain backend (WormWire).

Three groups:

* the shared assertions from ``tests/_backend_conformance.py``, exactly as
  ``tests/test_backend_conformance.py`` runs them for the in-tree backends;
* the rest of the RFC 001 section 7.1 list, which has no shared suite yet;
* ``test_domain_*``: what the Zig domain does that the generic ``mem_*``
  procedures could not, each checked through the public backend surface.

Run (needs the server binary; skipped without it)::

    zig build -Doptimize=ReleaseFast
    pytest

Every test palace gets its own ``mempalace-wormdb`` server on a free loopback
port, started by the backend and stopped when the backend closes.
"""

import json
import os
import random
import socket
import subprocess
import sys
import threading
import time

import numpy as np
import pytest
from _backend_conformance import (
    assert_partition_isolation,
    assert_update_skips_missing_ids,
    assert_where_filters_conform,
    assert_write_batch_validated,
)

import mempalace_wormwire as mw
from mempalace.backends import PalaceRef
from mempalace.backends._filters import matches_where
from mempalace.backends.base import (
    BackendClosedError,
    CollectionNotInitializedError,
    DimensionMismatchError,
    EmbedderIdentity,
    PalaceNotFoundError,
    UnsupportedCapabilityError,
    UnsupportedFilterError,
)


def _has_server() -> bool:
    try:
        mw._server_binary()
    except Exception:  # noqa: BLE001
        return False
    return True


pytestmark = pytest.mark.skipif(
    not _has_server(), reason=f"mempalace-wormdb is not built ({mw.SERVER_ENV})"
)

DRAWERS = "mempalace_drawers"
V = [1.0, 0.0, 0.0, 0.0]


@pytest.fixture
def backend():
    instance = mw.WormWireBackend()
    yield instance
    instance.close()


def _col(backend, path, name=DRAWERS, create=True):
    ref = PalaceRef(id=str(path), local_path=str(path))
    return backend.get_collection(palace=ref, collection_name=name, create=create)


# ---------------------------------------------------------------------------
# Shared conformance assertions (tests/_backend_conformance.py)
# ---------------------------------------------------------------------------


def test_cross_palace_isolation(backend, tmp_path):
    cols = [_col(backend, tmp_path / label) for label in ("alpha", "beta")]
    assert_partition_isolation(backend, cols[0], cols[1])


def test_update_skips_missing_ids(backend, tmp_path):
    assert_update_skips_missing_ids(backend, _col(backend, tmp_path))


def test_where_filters_conform(backend, tmp_path):
    assert_where_filters_conform(backend, _col(backend, tmp_path))


def test_write_batch_validated(backend, tmp_path):
    assert_write_batch_validated(backend, _col(backend, tmp_path), add_refuses_duplicates=True)


def test_does_not_claim_namespace_isolation():
    assert "supports_namespace_isolation" not in mw.WormWireBackend.capabilities


def test_rejects_populated_namespace(backend, tmp_path):
    ref = PalaceRef(id=str(tmp_path), local_path=str(tmp_path), namespace="tenant-a")
    with pytest.raises(UnsupportedCapabilityError):
        backend.get_collection(palace=ref, collection_name=DRAWERS, create=True)


# ---------------------------------------------------------------------------
# RFC 001 section 7.1, the parts with no shared suite
# ---------------------------------------------------------------------------


def test_create_semantics(backend, tmp_path):
    with pytest.raises(PalaceNotFoundError):
        _col(backend, tmp_path / "nowhere", create=False)
    assert not (tmp_path / "nowhere").exists()

    palace = tmp_path / "palace"
    col = _col(backend, palace)
    col.add(ids=["a"], documents=["kept"], embeddings=[V])
    with pytest.raises(CollectionNotInitializedError):
        _col(backend, palace, name="mempalace_closets", create=False)
    assert _col(backend, palace).get(ids=["a"]).documents == ["kept"]  # create=True is idempotent
    assert mw.WormWireBackend.detect(str(palace))
    assert not mw.WormWireBackend.detect(str(tmp_path))


def test_round_trip_is_verbatim_for_unicode_text_and_ids(backend, tmp_path):
    col = _col(backend, tmp_path)
    ids = ["ação/日本語 🧠:1", "with space", "a.b", "drawer_w1_r2_abc-DEF"]
    docs = [
        'Ação — naïve "quoted" \\ back\\slash\n\ttabbed 日本語 🧠',
        "NUL \x00 and a lone surrogate \udc80 survive",
        "",
        "x" * 100_000,
    ]
    metas = [{"wing": "ação", "n": 1}, {"note": "has \x00 too"}, {}, {"flag": True, "ratio": 0.5}]
    vectors = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    col.add(ids=ids, documents=docs, metadatas=metas, embeddings=vectors)

    by_id = col.get(ids=ids, include=["documents", "metadatas", "embeddings"])
    assert by_id.ids == ids
    assert by_id.documents == docs
    assert by_id.metadatas == metas
    assert by_id.embeddings == [[float(x) for x in vector] for vector in vectors]

    scanned = col.get(include=["documents", "metadatas"])
    assert sorted(scanned.ids) == sorted(ids)
    assert dict(zip(scanned.ids, scanned.documents)) == dict(zip(ids, docs))

    hit = col.query(query_embeddings=[[0, 1, 0, 0]], n_results=1)
    assert hit.ids == [["with space"]]
    assert hit.documents == [[docs[1]]]
    assert hit.distances[0][0] == pytest.approx(0.0, abs=1e-6)


def test_empty_result_shapes(backend, tmp_path):
    col = _col(backend, tmp_path)
    empty = col.query(query_embeddings=[V, V], n_results=5)
    assert empty.ids == [[], []] and empty.documents == [[], []]
    assert empty.metadatas == [[], []] and empty.distances == [[], []]
    assert empty.embeddings is None
    assert col.get().ids == [] and col.count() == 0

    col.add(ids=["a"], documents=["one"], metadatas=[{"wing": "w"}], embeddings=[V])
    none = col.query(query_embeddings=[V], n_results=5, where={"wing": "other"})
    assert none.ids == [[]] and none.distances == [[]]
    only_ids = col.query(query_embeddings=[V], n_results=5, include=[])
    assert only_ids.ids == [["a"]] and only_ids.documents == [[]] and only_ids.distances == [[]]
    assert col.get(ids=["missing"]).ids == []


def test_unknown_operator_is_refused(backend, tmp_path):
    col = _col(backend, tmp_path)
    col.add(ids=["a"], documents=["one"], metadatas=[{"wing": "w"}], embeddings=[V])
    bad = {"wing": {"$regex": "w"}}
    with pytest.raises(UnsupportedFilterError):
        col.get(where=bad)
    with pytest.raises(UnsupportedFilterError):
        col.query(query_embeddings=[V], where=bad)
    with pytest.raises(UnsupportedFilterError):
        col.delete(where=bad)
    assert col.count() == 1


def test_dimension_mismatch_is_detected(backend, tmp_path):
    col = _col(backend, tmp_path)
    col.add(ids=["a"], documents=["one"], embeddings=[V])
    with pytest.raises(DimensionMismatchError):
        col.add(ids=["b"], documents=["two"], embeddings=[[1.0, 0.0]])
    with pytest.raises(DimensionMismatchError):
        col.upsert(ids=["a", "c"], documents=["x", "y"], embeddings=[V, [1.0, 0.0, 0.0]])
    with pytest.raises(DimensionMismatchError):
        col.query(query_embeddings=[[1.0, 0.0]])
    assert col.get().ids == ["a"]


def test_delete_then_query_is_consistent(backend, tmp_path):
    col = _col(backend, tmp_path)
    col.add(
        ids=["a", "b", "c", "d"],
        documents=["one", "two", "three", "four"],
        metadatas=[{"wing": "x"}, {"wing": "x"}, {"wing": "y"}, {"wing": "y"}],
        embeddings=[[1, 0, 0, 0], [0.9, 0.1, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]],
    )
    col.delete(ids=["a", "never-existed"])
    assert col.query(query_embeddings=[V], n_results=10).ids == [["b", "c", "d"]]
    col.delete(where={"wing": "y"})
    assert col.query(query_embeddings=[V], n_results=10).ids == [["b"]]
    assert col.count() == 1
    with pytest.raises(ValueError):
        col.delete()
    col.add(ids=["a"], documents=["one again"], embeddings=[V])  # a deleted id is free again
    assert col.query(query_embeddings=[V], n_results=1).documents == [["one again"]]


def test_upsert_replaces_the_record(backend, tmp_path):
    col = _col(backend, tmp_path)
    col.add(ids=["a"], documents=["first"], metadatas=[{"wing": "w", "room": "r"}], embeddings=[V])
    with pytest.raises(ValueError):
        col.add(ids=["a"], documents=["again"], embeddings=[V])
    col.upsert(
        ids=["a"], documents=["second"], metadatas=[{"wing": "z"}], embeddings=[[0, 1, 0, 0]]
    )
    got = col.get(ids=["a"], include=["documents", "metadatas", "embeddings"])
    assert got.documents == ["second"]
    assert got.metadatas == [{"wing": "z"}]  # replaced, not merged
    assert got.embeddings == [[0.0, 1.0, 0.0, 0.0]]
    assert col.count() == 1


def test_where_document_and_paging(backend, tmp_path):
    col = _col(backend, tmp_path)
    ids = [f"d{i:02d}" for i in range(12)]
    col.add(
        ids=ids,
        documents=[("alpha" if i % 2 else "beta") + f" note {i}" for i in range(12)],
        metadatas=[{"wing": "a" if i < 6 else "b"} for i in range(12)],
        embeddings=[[1, i / 100, 0, 0] for i in range(12)],
    )
    alpha = col.get(where_document={"$contains": "alpha"})
    assert alpha.ids == [i for n, i in enumerate(ids) if n % 2]
    both = col.query(
        query_embeddings=[V],
        n_results=10,
        where={"wing": "b"},
        where_document={"$contains": "alpha"},
    )
    assert both.ids == [["d07", "d09", "d11"]]

    pages = [col.get(limit=5, offset=offset).ids for offset in (0, 5, 10)]
    assert [len(page) for page in pages] == [5, 5, 2]
    assert sum(pages, []) == ids
    assert col.get(where={"wing": "b"}, limit=2, offset=1).ids == ["d07", "d08"]
    assert len(col.get_all_metadata({"wing": "a"})) == 6
    assert col.get_all_rows(include=["documents"]).ids == ids


def test_multiple_collections_in_one_palace(backend, tmp_path):
    drawers = _col(backend, tmp_path)
    closets = _col(backend, tmp_path, name="mempalace_closets")
    drawers.add(ids=["x"], documents=["drawer"], embeddings=[V])
    closets.add(ids=["x"], documents=["closet"], embeddings=[[1.0, 0.0]])  # its own dimension
    assert drawers.get(ids=["x"]).documents == ["drawer"]
    assert closets.get(ids=["x"]).documents == ["closet"]
    closets.delete(ids=["x"])
    assert drawers.count() == 1 and closets.count() == 0


def test_data_and_dimension_survive_reopen(tmp_path):
    first = mw.WormWireBackend()
    col = _col(first, tmp_path)
    col.add(
        ids=["a", "b"],
        documents=["one", "two"],
        metadatas=[{"wing": "w"}, {"wing": "v"}],
        embeddings=[[1, 0, 0, 0], [0, 1, 0, 0]],
    )
    col.delete(ids=["b"])
    first.close()

    second = mw.WormWireBackend()
    try:
        col = _col(second, tmp_path, create=False)
        assert col.get(include=["documents", "metadatas"]).documents == ["one"]
        assert col.query(query_embeddings=[V], n_results=5).ids == [["a"]]
        with pytest.raises(DimensionMismatchError):
            col.add(ids=["c"], documents=["three"], embeddings=[[1.0, 0.0]])
    finally:
        second.close()


@pytest.mark.parametrize("cls", [mw.WormWireBackend, mw.WormDBBackend])
def test_palace_reopens_under_the_name_it_was_created_with(cls, tmp_path, monkeypatch):
    """MemPalace's own mismatch guard has to let a palace back in, under either name."""
    from mempalace.backends import registry
    from mempalace.backends.base import BackendMismatchError
    from mempalace.palace import resolve_backend_name

    for each in (mw.WormWireBackend, mw.WormDBBackend):
        monkeypatch.setitem(registry._registry, each.name, each)
    other = mw.WormDBBackend if cls is mw.WormWireBackend else mw.WormWireBackend
    path = str(tmp_path)

    assert resolve_backend_name(path, explicit=cls.name) == cls.name
    first = cls()
    try:
        col = _col(first, tmp_path)
        col.add(ids=["a"], documents=["one"], embeddings=[V])
        assert col.maintenance_state()["backend"] == cls.name
    finally:
        first.close()

    assert registry.detect_backends_for_path(path) == [cls.name]
    assert resolve_backend_name(path, explicit=cls.name) == cls.name
    assert resolve_backend_name(path) == cls.name
    with pytest.raises(BackendMismatchError):
        resolve_backend_name(path, explicit=other.name)

    second = cls()
    try:
        col = _col(second, tmp_path, create=False)
        assert col.get(include=["documents"]).documents == ["one"]
    finally:
        second.close()


def test_marker_without_a_name_belongs_to_wormwire(tmp_path):
    """Palaces from before the alias, and a marker that cannot be read."""
    marker = tmp_path / mw.MARKER_FILENAME
    assert not mw.WormWireBackend.detect(str(tmp_path))
    assert not mw.WormDBBackend.detect(str(tmp_path))
    for text in ('{"schema_version": 1}', '{"backend": "wormwire"}', "not json", "[]"):
        marker.write_text(text, encoding="utf-8")
        assert mw.WormWireBackend.detect(str(tmp_path)), text
        assert not mw.WormDBBackend.detect(str(tmp_path)), text
    marker.write_text('{"backend": "wormdb"}', encoding="utf-8")
    assert mw.WormDBBackend.detect(str(tmp_path))
    assert not mw.WormWireBackend.detect(str(tmp_path))


def test_close_releases_and_further_calls_raise(tmp_path):
    backend = mw.WormWireBackend()
    col = _col(backend, tmp_path)
    col.add(ids=["a"], documents=["one"], embeddings=[V])
    backend.close()
    with pytest.raises(BackendClosedError):
        col.count()
    with pytest.raises(BackendClosedError):
        _col(backend, tmp_path)
    backend.close()  # idempotent


def test_concurrent_get_collection_across_palaces(backend, tmp_path):
    errors = []

    def work(n):
        try:
            col = _col(backend, tmp_path / f"p{n}")
            col.add(ids=[f"id{n}"], documents=[f"doc {n}"], embeddings=[V])
            assert col.get().ids == [f"id{n}"]
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(n,)) for n in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []


def _opened(monkeypatch) -> list:
    """Every connection the client opens from here on."""
    opened: list = []

    class Counted(mw._Wire):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            opened.append(self)

    monkeypatch.setattr(mw, "_Wire", Counted)
    return opened


def test_threads_that_come_and_go_share_connections(backend, tmp_path, monkeypatch):
    # MemPalace's hub answers every request on a thread of its own. A
    # connection per thread stayed open after its thread ended and held one of
    # the server's 48 workers, so the 49th request waited half a minute for
    # the server to drop one as idle.
    col = _col(backend, tmp_path)
    col.add(ids=["a"], documents=["one"], embeddings=[V])
    opened = _opened(monkeypatch)
    started = time.monotonic()
    seen: list = []
    for _ in range(60):
        thread = threading.Thread(target=lambda: seen.append(col.count()))
        thread.start()
        thread.join()
    assert seen == [1] * 60
    assert time.monotonic() - started < 10
    assert opened == []  # the connection the add left behind served them all


def test_threads_at_once_get_a_connection_each_and_few_are_kept(backend, tmp_path, monkeypatch):
    col = _col(backend, tmp_path)
    ids = [f"d{n:03d}" for n in range(64)]
    col.add(ids=ids, documents=[f"doc {i}" for i in ids], embeddings=[V] * len(ids))
    opened = _opened(monkeypatch)
    together = threading.Barrier(16)
    errors: list = []

    def work(n):
        try:
            together.wait(timeout=30)
            for i in ids[n::16] * 5:
                assert col.get(ids=[i], include=["documents"]).documents == [f"doc {i}"]
                assert col.count() == len(ids)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(n,)) for n in range(16)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    link = col._link
    assert len(opened) <= 16
    assert 1 <= len(link._idle) <= link.MAX_IDLE
    still_open = [wire for wire in opened if wire.sock.fileno() != -1]
    assert len(still_open) <= link.MAX_IDLE  # the rest were closed, not left behind


def test_connection_the_server_dropped_is_replaced(backend, tmp_path, monkeypatch):
    col = _col(backend, tmp_path)
    col.add(ids=["a"], documents=["one"], embeddings=[V])
    link = col._link
    for _ in range(3):  # three idle connections, as after a burst
        link._idle.append(mw._Wire(link.host, link.port))
    for wire in link._idle:  # what the server's idle limit does to them
        wire.sock.shutdown(socket.SHUT_RDWR)
    opened = _opened(monkeypatch)
    assert col.count() == 1
    assert col.get(ids=["a"], include=["documents"]).documents == ["one"]
    # One retry on a new connection, and the stale ones are not tried in turn.
    assert len([wire for wire in opened if wire.sock.fileno() != -1]) == 1
    assert len(link._idle) == 1


def test_close_closes_the_connections_it_holds(tmp_path):
    backend = mw.WormWireBackend()
    col = _col(backend, tmp_path)
    col.add(ids=["a"], documents=["one"], embeddings=[V])
    link = col._link
    held = list(link._idle)
    assert held
    backend.close()
    assert all(wire.sock.fileno() == -1 for wire in held)
    assert len(link._idle) == 0
    late = mw._Wire.__new__(mw._Wire)  # a request that was under way comes back
    late.sock = socket.socket()
    link._give(late)
    assert late.sock.fileno() == -1 and len(link._idle) == 0


def test_embedder_identity_round_trip(backend, tmp_path):
    col = _col(backend, tmp_path)
    assert col.get_stored_embedder_identity() is None
    col.set_embedder_identity(EmbedderIdentity(model_name="all-MiniLM-L6-v2", dimension=384))
    assert col.get_stored_embedder_identity() == EmbedderIdentity("all-MiniLM-L6-v2", 384)
    col.set_embedder_identity(EmbedderIdentity(model_name="embeddinggemma2", dimension=768))
    assert col.get_stored_embedder_identity().model_name == "embeddinggemma2"  # a forced swap
    assert _col(backend, tmp_path, name="mempalace_closets").get_stored_embedder_identity() is None


def test_large_batch(backend, tmp_path):
    col = _col(backend, tmp_path)
    n, dim = 10_000, 8
    vectors = np.random.default_rng(1).standard_normal((n, dim)).astype("float32")
    col.add(
        ids=[f"row{i}" for i in range(n)],
        documents=[f"document number {i}" for i in range(n)],
        metadatas=[{"wing": f"w{i % 5}"} for i in range(n)],
        embeddings=vectors.tolist(),
    )
    assert col.count() == n
    hit = col.query(query_embeddings=[vectors[4321].tolist()], n_results=1, where={"wing": "w1"})
    assert hit.ids == [["row4321"]] and hit.documents == [["document number 4321"]]
    assert col.maintenance_state()["row_count"] == n


# ---------------------------------------------------------------------------
# What the domain does inside WormDB
# ---------------------------------------------------------------------------


def _random_metadata(rng: random.Random) -> dict:
    meta = {}
    if rng.random() < 0.9:
        meta["wing"] = rng.choice(["code", "notes", "ação", "5", ""])
    if rng.random() < 0.8:
        meta["n"] = rng.choice([0, 1, 5, 5.0, 7.5, -3, True, False])
    if rng.random() < 0.5:
        meta["room"] = rng.choice(["auth", "db", "ui"])
    if rng.random() < 0.3:
        meta["score"] = rng.random()
    if rng.random() < 0.2:
        meta["flag"] = rng.random() < 0.5
    return meta


_FILTERS = [
    {"wing": "code"},
    {"wing": "5"},
    {"wing": 5},
    {"wing": ""},
    {"n": 5},
    {"n": 5.0},
    {"n": "5"},
    {"n": True},
    {"n": 1},
    {"n": 0},
    {"flag": True},
    {"flag": 1},
    {"flag": {"$ne": True}},
    {"missing": {"$ne": "x"}},
    {"room": {"$ne": "auth"}},
    {"room": {"$nin": ["auth", "db"]}},
    {"room": {"$in": ["auth", "nope"]}},
    {"wing": {"$in": ["code", 5, "ação"]}},
    {"n": {"$gt": 1}},
    {"n": {"$gte": 5, "$lt": 7.5}},
    {"n": {"$lte": 0}},
    {"wing": {"$gt": "c"}},
    {"wing": {"$lt": 3}},
    {"score": {"$gt": 0.5}},
    {"wing": {"$contains": "o"}},
    {"n": {"$contains": 5}},
    {"wing": "code", "room": "auth"},
    {"$and": [{"wing": "code"}, {"n": {"$gte": 1}}]},
    {"$or": [{"wing": "notes"}, {"room": "db"}, {"n": -3}]},
    {"$and": [{"$or": [{"wing": "code"}, {"wing": "notes"}]}, {"room": {"$ne": "ui"}}]},
    {"$or": []},
    {"$and": []},
]


def test_domain_filters_agree_with_the_mempalace_spec(backend, tmp_path):
    """Every filter is answered inside WormDB; MemPalace's own evaluator is the oracle."""
    rng = random.Random(7)
    col = _col(backend, tmp_path)
    n = 400
    ids = [f"r{i:03d}" for i in range(n)]
    metas = [_random_metadata(rng) for _ in range(n)]
    vectors = np.random.default_rng(3).standard_normal((n, 6)).astype("float32")
    col.add(ids=ids, documents=[f"doc {i}" for i in range(n)], metadatas=metas, embeddings=vectors)

    probe = vectors[17].tolist()
    for where in _FILTERS:
        expected = [i for i, meta in zip(ids, metas) if matches_where(meta, where)]
        assert col.get(where=where, include=[]).ids == expected, where
        assert len(col.get_all_metadata(where)) == len(expected), where
        hits = col.query(query_embeddings=[probe], n_results=n, where=where, include=[]).ids[0]
        assert sorted(hits) == expected, where


def test_domain_query_is_exact_and_k_is_not_capped(backend, tmp_path):
    col = _col(backend, tmp_path)
    n, dim = 600, 16
    vectors = np.random.default_rng(5).standard_normal((n, dim))
    ids = [f"v{i:03d}" for i in range(n)]
    col.add(
        ids=ids,
        documents=["d"] * n,
        metadatas=[{"half": i % 2} for i in range(n)],
        embeddings=vectors.tolist(),
    )
    queries = np.random.default_rng(6).standard_normal((3, dim))
    stored = vectors.astype("float32").astype("float64")
    got = col.query(query_embeddings=queries.tolist(), n_results=250, include=["distances"])
    for query, hit_ids, distances in zip(queries.astype("float32"), got.ids, got.distances):
        sims = stored @ query / (np.linalg.norm(stored, axis=1) * np.linalg.norm(query))
        order = np.argsort(-sims, kind="stable")[:250]
        assert hit_ids == [ids[i] for i in order]
        assert distances == pytest.approx((1.0 - sims[order]).tolist(), abs=2e-6)
        assert distances == sorted(distances)

    odd = col.query(query_embeddings=[queries[0].tolist()], n_results=n, where={"half": 1})
    assert len(odd.ids[0]) == n // 2 and all(int(i[1:]) % 2 for i in odd.ids[0])


def test_domain_large_scan_is_narrowed_down_without_changing_the_answer(backend, tmp_path):
    """Above a few thousand rows a query reads one-byte copies of the rows first and
    scores in full only the rows that can be in the answer. What comes back is the
    exact ranking all the same: clusters, exact duplicates, deleted rows, a filter."""
    col = _col(backend, tmp_path)
    n, dim, k = 9000, 48, 25
    rng = np.random.default_rng(17)
    centres = rng.standard_normal((20, dim))
    vectors = centres[rng.integers(0, 20, n)] + 0.25 * rng.standard_normal((n, dim))
    vectors[::97] = centres[3]  # exact duplicates: ties, broken by insertion order
    ids = [f"v{i:04d}" for i in range(n)]
    for lo in range(0, n, 1000):
        col.add(
            ids=ids[lo : lo + 1000],
            documents=["d"] * 1000,
            metadatas=[{"third": i % 3} for i in range(lo, lo + 1000)],
            embeddings=vectors[lo : lo + 1000].tolist(),
        )
    col.delete(ids=ids[5::40])
    alive = np.ones(n, dtype=bool)
    alive[5::40] = False
    near = centres[:4] + 0.2 * rng.standard_normal((4, dim))
    queries = np.vstack([centres[3], near, rng.standard_normal((2, dim))])
    stored = vectors.astype("float32").astype("float64")
    norms = np.linalg.norm(stored, axis=1)

    before = col.maintenance_state()["index"]
    for where, allowed in ((None, alive), ({"third": 1}, alive & (np.arange(n) % 3 == 1))):
        got = col.query(
            query_embeddings=queries.tolist(), n_results=k, where=where, include=["distances"]
        )
        probes = queries.astype("float32").astype("float64")
        for query, hit_ids, distances in zip(probes, got.ids, got.distances):
            sims = stored @ query / (norms * np.linalg.norm(query))
            sims[~allowed] = -np.inf
            best = np.sort(sims)[::-1][:k]
            rows = [int(i[1:]) for i in hit_ids]
            assert len(set(rows)) == k and all(allowed[row] for row in rows)
            assert distances == pytest.approx((1.0 - best).tolist(), abs=2e-6)
            # Two rows may swap only where their scores differ by float rounding.
            assert sims[rows] == pytest.approx(best.tolist(), abs=2e-6)
        # The first query is a stored vector: its copies come first, oldest first.
        copies = [ids[i] for i in range(0, n, 97) if allowed[i]][:k]
        assert got.ids[0][: len(copies)] == copies

    after = col.maintenance_state()["index"]
    narrowed = after["coarse_queries"] - before["coarse_queries"]
    assert narrowed == 2 * len(queries)
    assert after["coarse_rows"] - before["coarse_rows"] < narrowed * n // 20
    assert after["coarse_bytes"] >= n * dim


def test_domain_order_is_insertion_order_and_survives_restart(tmp_path):
    first = mw.WormWireBackend()
    col = _col(first, tmp_path)
    ids = [f"k{i}" for i in (9, 2, 7, 1, 8, 3)]
    for doc_id in ids:  # one write each: WormDB hashes them to different shards
        col.add(ids=[doc_id], documents=[doc_id], metadatas=[{"x": 1}], embeddings=[V])
    col.upsert(ids=["k7"], documents=["changed"], metadatas=[{"x": 2}], embeddings=[V])
    col.delete(ids=["k1"])
    expected = [i for i in ids if i != "k1"]
    assert col.get(include=[]).ids == expected
    token = col.maintenance_state()["consistency_token"]
    first.close()

    second = mw.WormWireBackend()
    try:
        col = _col(second, tmp_path, create=False)
        assert col.get(include=[]).ids == expected
        assert col.get(ids=["k7"]).documents == ["changed"]
        col.add(ids=["k0"], documents=["new"], embeddings=[V])
        assert col.get(include=[]).ids == expected + ["k0"]
        assert col.maintenance_state()["consistency_token"] != token
    finally:
        second.close()


def test_domain_pages_large_results_across_frames(backend, tmp_path):
    """30 x 400 KB of documents cannot fit one 16 MiB WormWire frame."""
    col = _col(backend, tmp_path)
    n = 30
    ids = [f"big{i:02d}" for i in range(n)]
    docs = [chr(ord("a") + i % 26) * 400_000 + f" #{i}" for i in range(n)]
    col.add(
        ids=ids,
        documents=docs,
        metadatas=[{"part": i % 3} for i in range(n)],
        embeddings=[[1.0, float(i), 0.0, 0.0] for i in range(n)],
    )
    got = col.get(include=["documents"])
    assert got.ids == ids and got.documents == docs
    window = col.get(where={"part": {"$ne": 0}}, offset=3, limit=14, include=["documents"])
    wanted = [i for i in range(n) if i % 3][3:17]
    assert window.ids == [ids[i] for i in wanted]
    assert window.documents == [docs[i] for i in wanted]
    by_id = col.get(ids=list(reversed(ids)), include=["documents"])
    assert by_id.ids == list(reversed(ids)) and by_id.documents == list(reversed(docs))


def test_domain_where_document_is_exact_for_escaped_text(backend, tmp_path):
    """A NUL or a lone surrogate is stored escaped; the substring match must not notice."""
    col = _col(backend, tmp_path)
    docs = [
        "plain text with a 0 in it",
        "nul \x00 here",  # stored as ...\0... : must not match "0"
        "back\\slash and nul \x00",
        "surrogate \udc80 tail",
        "nothing special",
    ]
    ids = [f"e{i}" for i in range(len(docs))]
    col.add(ids=ids, documents=docs, embeddings=[[1.0, i / 10, 0.0, 0.0] for i in range(len(docs))])

    def want(needle):
        return [i for i, doc in zip(ids, docs) if needle in doc]

    for needle in ["0", "nul", "\x00", "back\\slash", "\\", "mpesc", "tail", "special", "u"]:
        where_document = {"$contains": needle}
        assert col.get(where_document=where_document).ids == want(needle), needle
        hits = col.query(query_embeddings=[V], n_results=10, where_document=where_document)
        assert hits.ids == [want(needle)], needle
        assert hits.documents == [[docs[ids.index(i)] for i in want(needle)]], needle
    assert col.get(where_document={"$contains": "nul"}, limit=1, offset=1).ids == ["e2"]
    either = {"$or": [{"$contains": "special"}, {"$contains": "\x00 here"}]}
    assert col.get(where_document=either).ids == ["e1", "e4"]


def test_domain_facet_counts(backend, tmp_path):
    col = _col(backend, tmp_path)
    wings = ["code"] * 5 + ["notes"] * 3 + ["nul\x00wing"] * 2 + [None]
    col.add(
        ids=[f"f{i}" for i in range(len(wings))],
        documents=["d"] * len(wings),
        metadatas=[
            {"wing": w, "room": "r" + str(i % 2)} if w else {"room": "r0"}
            for i, w in enumerate(wings)
        ],
        embeddings=[V] * len(wings),
    )
    assert "supports_metadata_facets" in backend.capabilities
    assert col.facet_counts("wing") == {"code": 5, "notes": 3, "nul\x00wing": 2}
    assert list(col.facet_counts("wing")) == ["code", "notes", "nul\x00wing"]
    assert col.facet_counts("wing", limit=1) == {"code": 5}
    assert col.facet_counts("wing", where={"room": "r1"}) == {
        "code": 2,
        "notes": 2,
        "nul\x00wing": 1,
    }
    assert col.facet_counts("absent") == {}


def test_domain_refused_batch_changes_nothing(backend, tmp_path):
    col = _col(backend, tmp_path)
    col.add(ids=["a"], documents=["one"], metadatas=[{"wing": "w"}], embeddings=[V])
    with pytest.raises(ValueError):  # "a" exists: the two new rows before it must not land
        col.add(ids=["x", "y", "a"], documents=["1", "2", "3"], embeddings=[V, V, V])
    with pytest.raises(DimensionMismatchError):
        col.upsert(ids=["x", "y"], documents=["1", "2"], embeddings=[[1.0, 2.0], [3.0, 4.0]])
    assert col.get(include=["documents"]).documents == ["one"] and col.count() == 1


_OTHER_PROCESS = """
import sys
sys.path.insert(0, sys.argv[1])
import mempalace_wormwire as mw
from mempalace.backends import PalaceRef
backend = mw.WormWireBackend()
col = backend.get_collection(
    palace=PalaceRef(id=sys.argv[2], local_path=sys.argv[2]),
    collection_name="mempalace_drawers",
)
assert col.get(ids=["mine"]).documents == ["from the first process"]
col.add(ids=["theirs"], documents=["from the second process"], embeddings=[[0.0, 1.0, 0.0, 0.0]])
print(col.count(), backend._links[sys.argv[2]].proc is None)
backend.close()
"""


def test_domain_processes_share_one_palace(backend, tmp_path):
    """One server owns the data dir; a second process finds it instead of opening the files."""
    palace = str(tmp_path / "palace")
    col = _col(backend, palace)
    col.add(ids=["mine"], documents=["from the first process"], embeddings=[V])

    done = subprocess.run(
        [sys.executable, "-c", _OTHER_PROCESS, os.path.dirname(mw.__file__), palace],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == ["2", "True"]  # it attached; it did not start a server
    assert col.get(ids=["theirs"]).documents == ["from the second process"]  # still served

    # A second server on the same directory is refused by the data-dir lock.
    rival = subprocess.run(
        [mw._server_binary(), "--port", "0", "--data", col._link.data_dir],
        capture_output=True,
        timeout=60,
    )
    assert rival.returncode == 3
    assert rival.stdout == b""  # it never listened, so it announced nothing
    assert col.count() == 2


def test_connect_needs_no_lookup_for_a_numeric_address(monkeypatch):
    def lookup(*args, **kwargs):
        raise AssertionError("a numeric address was looked up")

    monkeypatch.setattr(mw.socket, "getaddrinfo", lookup)
    assert mw._addresses("127.0.0.1", 9) == [(socket.AF_INET, ("127.0.0.1", 9))]
    assert mw._addresses("::1", 9) == [(socket.AF_INET6, ("::1", 9))]
    with pytest.raises(AssertionError):
        mw._addresses("localhost", 9)

    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    try:
        sock = mw._connect("127.0.0.1", listener.getsockname()[1], 5.0)
        assert sock.getpeername() == listener.getsockname()
        sock.close()
    finally:
        listener.close()


def test_connect_gives_up_on_a_dead_port_in_the_time_it_was_given():
    dead = socket.socket()
    dead.bind(("127.0.0.1", 0))
    port = dead.getsockname()[1]
    dead.close()
    started = time.monotonic()
    with pytest.raises(OSError):
        mw._connect("127.0.0.1", port, 0.25)
    # Windows keeps retrying a refused loopback connect for about two seconds.
    assert time.monotonic() - started < 1.5
    assert mw._ping("127.0.0.1", port) is None


def test_domain_server_announces_its_own_port(backend, tmp_path):
    """The server publishes its endpoint itself, so one whose starter is gone
    (it crashed, or never was a MemPalace process) can still be found."""
    palace = tmp_path / "palace"
    data_dir = palace / mw.DATA_DIRNAME
    data_dir.mkdir(parents=True)
    server = subprocess.Popen(
        [mw._server_binary(), "--port", "0", "--data", str(data_dir)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    try:
        word, port = server.stdout.readline().split()
        assert word == b"ready" and int(port) > 0
        endpoint = data_dir / mw.ENDPOINT_FILENAME
        deadline = time.monotonic() + 10
        while not endpoint.exists() and time.monotonic() < deadline:
            time.sleep(0.005)  # its starter is told first, the file follows
        said = json.loads(endpoint.read_text(encoding="utf-8"))
        assert said == {"port": int(port), "pid": server.pid}

        col = _col(backend, palace)
        col.add(ids=["a"], documents=["found it"], embeddings=[V])
        link = backend._links[str(palace)]
        assert link.port == int(port) and link.proc is None  # attached, not started
        assert col.get(ids=["a"]).documents == ["found it"]
    finally:
        server.kill()
        server.wait()
        server.stdout.close()


def test_alive_is_only_false_for_a_process_that_is_gone():
    assert mw._alive(os.getpid())
    assert mw._alive(None)  # an address that names no process says nothing either way
    done = subprocess.Popen([sys.executable, "-c", "pass"])
    done.wait()
    assert not mw._alive(done.pid)  # ended, with this process still holding its handle


def _pings(monkeypatch) -> list:
    """Record the port of every ping from now on."""
    asked: list = []
    real = mw._ping

    def spy(host, port, *args, **kwargs):
        asked.append(port)
        return real(host, port, *args, **kwargs)

    monkeypatch.setattr(mw, "_ping", spy)
    return asked


def test_domain_address_left_by_a_killed_server_is_not_asked(tmp_path, monkeypatch):
    """A killed server leaves ``endpoint.json`` behind. The port in it is dead, and a
    connect to a dead loopback port is what Windows takes its time over, so the next
    client goes by the process the file names: gone, so it starts a server at once."""
    first = mw.WormWireBackend()
    col = _col(first, tmp_path)
    col.add(ids=["a"], documents=["kept"], embeddings=[V])
    link = col._link
    endpoint = os.path.join(link.data_dir, mw.ENDPOINT_FILENAME)
    link.proc.kill()
    link.proc.wait()
    first.close()  # finds nothing left to tell to stop
    with open(endpoint, encoding="utf-8") as fh:
        left = json.load(fh)
    assert left == {"port": link.port, "pid": link.proc.pid}

    asked = _pings(monkeypatch)
    second = mw.WormWireBackend()
    try:
        col = _col(second, tmp_path, create=False)
        assert asked == []
        assert col.get(ids=["a"]).documents == ["kept"]
        assert col._link.proc is not None and col._link.proc.pid != link.proc.pid
        with open(endpoint, encoding="utf-8") as fh:
            assert json.load(fh)["pid"] == col._link.proc.pid  # the new server's own
    finally:
        second.close()


def test_domain_address_with_a_wrong_process_still_leads_to_the_server(backend, tmp_path):
    """The process id is a shortcut, not the truth: where it is wrong about a server
    that is running, the server started in its place finds the directory locked, and
    the client asks the address after all."""
    col = _col(backend, tmp_path)
    col.add(ids=["a"], documents=["kept"], embeddings=[V])
    link = col._link
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()
    endpoint = os.path.join(link.data_dir, mw.ENDPOINT_FILENAME)
    with open(endpoint, "w", encoding="utf-8") as fh:
        json.dump({"port": link.port, "pid": gone.pid}, fh)

    other = mw.WormWireBackend()
    try:
        theirs = _col(other, tmp_path, create=False)
        assert theirs._link.proc is None and theirs._link.port == link.port  # attached
        assert theirs.get(ids=["a"]).documents == ["kept"]
    finally:
        other.close()
    assert col.count() == 1  # the server is still the first backend's


def test_domain_stats_describe_the_index(backend, tmp_path):
    col = _col(backend, tmp_path)
    col.add(
        ids=["a", "b"], documents=["one", "two"], metadatas=[{"w": 1}, {"w": 2}], embeddings=[V, V]
    )
    col.delete(ids=["a"])
    stats = col.maintenance_state()["index"]
    assert stats["count"] == 1 and stats["dim"] == 4 and stats["rows"] == 2 and stats["dead"] == 1
    assert json.dumps(stats)  # plain JSON


def test_domain_acknowledged_writes_survive_a_hard_kill(tmp_path):
    """Needs the engine's durability barrier (igorls/wormdb#104): upstream replies
    before its WAL writer has run, so there the tail of the last batch is gone
    after a kill."""
    import kill_check

    probe = mw.WormWireBackend()
    try:
        durable = _col(probe, tmp_path / "probe").maintenance_state()["durable_ack"]
    finally:
        probe.close()
    if not durable:
        pytest.skip("this server was built against WormDB without the durability barrier")

    result = kill_check.run(str(tmp_path / "palace"), n=2500, dim=64)
    assert result["after_restart"] == result["acknowledged"] == 2500
    assert result["last_drawer_present"]


def test_domain_close_leaves_the_folding_to_the_server(tmp_path):
    """``close`` tells the server to stop and does not wait: the server folds a long
    WAL into the snapshot on its own time and exits. Opening the palace again at once
    is safe: the new server waits for the old one to let go of the data directory."""
    first = mw.WormWireBackend()
    col = _col(first, tmp_path)
    if not col.maintenance_state()["index"].get("wal_checkpoint"):
        first.close()
        pytest.skip("this server was built against WormDB without WAL checkpoints")
    big = "x" * 4096
    ids = [f"d{i}" for i in range(3000)]  # about 12 MiB of log and no snapshot yet: long
    for lo in range(0, len(ids), 500):
        chunk = ids[lo : lo + 500]
        col.add(ids=chunk, documents=[big] * 500, embeddings=[V] * 500)
    data_dir, server = col._link.data_dir, col._link.proc
    state = col.maintenance_state()
    assert state["wal_bytes"] > state["index"]["fold_leaving_bytes"]
    first.close()
    # It stopped announcing itself before it answered: nobody new is sent to it.
    assert not os.path.exists(os.path.join(data_dir, mw.ENDPOINT_FILENAME))

    second = mw.WormWireBackend()
    try:
        col = _col(second, tmp_path, create=False)
        assert server.wait(timeout=30) == 0  # gone by itself, before the new one came up
        assert col._link.proc is not None and col._link.proc.pid != server.pid
        assert col.count() == 3000
        assert col.get(ids=["d2999"]).documents == [big]
        assert os.path.getsize(os.path.join(data_dir, "wormdb.wal")) == 0
        assert os.path.getsize(os.path.join(data_dir, "wormdb.snapshot")) > 8 << 20
        # Both servers had the log open at once, and neither wrote over the other.
        with open(os.path.join(data_dir, "server.log"), encoding="utf-8") as fh:
            log = fh.read()
        assert log.count("folded into the snapshot") == 1
        assert log.count("WormDB listening") == 2
    finally:
        second.close()


def test_domain_restart_keeps_no_second_copy_of_the_vectors(tmp_path):
    """A server that wrote its rows holds a copy of every vector. The one that starts
    from the snapshot holds none: it reads the store's own bytes, copies only what is
    written after that, and answers exactly as the first one did."""
    first = mw.WormWireBackend()
    col = _col(first, tmp_path)
    index = col.maintenance_state()["index"]
    if not index.get("wal_checkpoint") or "own_vectors" not in index:
        first.close()
        pytest.skip("this server was built against WormDB without the snapshot changes")
    stable = bool(index.get("stable_writes"))
    rng = random.Random(5)
    big = "x" * 4096
    ids = [f"d{i}" for i in range(3000)]  # about 12 MiB of log: long enough to be folded
    vectors = [[rng.randint(-8, 8) + 0.5 for _ in range(4)] for _ in ids]
    for lo in range(0, len(ids), 500):
        col.add(ids=ids[lo : lo + 500], documents=[big] * 500, embeddings=vectors[lo : lo + 500])
    assert col.maintenance_state()["index"]["own_vectors"] == (0 if stable else 3000)
    asked = [vectors[7], vectors[1500], [0.25, -3.0, 1.5, 2.0]]
    include = ["distances", "embeddings"]
    before = col.query(query_embeddings=asked, n_results=25, include=include)
    server = col._link.proc
    first.close()
    assert server.wait(timeout=30) == 0  # folded its log into the snapshot and left

    second = mw.WormWireBackend()
    try:
        col = _col(second, tmp_path, create=False)
        assert col.maintenance_state()["index"]["own_vectors"] == 0
        after = col.query(query_embeddings=asked, n_results=25, include=include)
        assert after.ids == before.ids
        assert after.distances == before.distances
        assert after.embeddings == before.embeddings
        assert col.get(ids=["d2999"], include=["embeddings"]).embeddings == [vectors[2999]]

        # New metadata leaves a vector where it is; a new vector borrows the
        # store's immutable live slab when `stable_writes` is enabled, or copies.
        col.update(ids=["d9"], metadatas=[{"wing": "w"}])
        assert col.maintenance_state()["index"]["own_vectors"] == 0
        col.upsert(ids=["d7"], documents=["again"], embeddings=[[100.5, 0.5, 0.5, 0.5]])
        col.update(ids=["d8"], embeddings=[[0.5, 100.5, 0.5, 0.5]])
        assert col.maintenance_state()["index"]["own_vectors"] == (0 if stable else 2)
        got = col.get(ids=["d7", "d8", "d9"], include=["embeddings", "metadatas"])
        assert got.embeddings == [[100.5, 0.5, 0.5, 0.5], [0.5, 100.5, 0.5, 0.5], vectors[9]]
        assert got.metadatas[2] == {"wing": "w"}
        near = col.query(query_embeddings=[[100.5, 0.5, 0.5, 0.5], vectors[9]], n_results=1)
        assert near.ids == [["d7"], ["d9"]]
        assert near.distances[0][0] == pytest.approx(0.0, abs=1e-6)
    finally:
        second.close()


def test_domain_server_killed_while_it_leaves_loses_nothing(tmp_path):
    """The checkpoint a leaving server writes only spares the next start a replay.
    Wherever a kill lands in it, the palace is whole: every answered write is in the
    log, the snapshot is replaced by a rename, and the log is cut after that."""
    backend = mw.WormWireBackend()
    col = _col(backend, tmp_path)
    if not col.maintenance_state()["index"].get("wal_checkpoint"):
        backend.close()
        pytest.skip("this server was built against WormDB without WAL checkpoints")
    ids = [f"d{i}" for i in range(3000)]
    for turn, delay in enumerate((0.0, 0.003, 0.01, 0.03)):
        text = f"{turn}:" + "x" * 4096
        for lo in range(0, len(ids), 500):
            col.upsert(ids=ids[lo : lo + 500], documents=[text] * 500, embeddings=[V] * 500)
        state = col.maintenance_state()
        assert state["wal_bytes"] > state["index"]["fold_leaving_bytes"]
        server = col._link.proc
        backend.close()
        time.sleep(delay)
        server.kill()
        server.wait(timeout=10)

        backend = mw.WormWireBackend()
        col = _col(backend, tmp_path, create=False)
        assert col.count() == 3000
        assert col.get(ids=["d0", "d1499", "d2999"]).documents == [text] * 3
    backend.close()


def test_domain_close_with_a_short_wal_stops_the_server_at_once(tmp_path):
    backend = mw.WormWireBackend()
    col = _col(backend, tmp_path)
    col.add(ids=["a"], documents=["kept"], embeddings=[V])
    data_dir, server = col._link.data_dir, col._link.proc
    started = time.perf_counter()
    backend.close()
    took = time.perf_counter() - started
    assert server.wait(timeout=10) == 0
    assert not os.path.exists(os.path.join(data_dir, mw.ENDPOINT_FILENAME))
    # Nothing was folded: the record is in the log, and the next start replays it.
    assert os.path.getsize(os.path.join(data_dir, "wormdb.wal")) > 0
    assert took < 1.0  # a round trip, not a snapshot and a wait for the process

    again = mw.WormWireBackend()
    try:
        assert _col(again, tmp_path, create=False).get(ids=["a"]).documents == ["kept"]
    finally:
        again.close()


def _fill(col, first, count, size=4096):
    """``count`` rows from ``first`` on, about ``size`` bytes of log each."""
    for lo in range(first, first + count, 500):
        ids = [f"d{i}" for i in range(lo, min(lo + 500, first + count))]
        col.add(ids=ids, documents=["x" * size] * len(ids), embeddings=[V] * len(ids))


def _log(data_dir):
    with open(os.path.join(data_dir, "server.log"), encoding="utf-8") as fh:
        return fh.read()


def _until(what, seconds=20.0):
    """Wait for ``what()`` to hold; what it last returned."""
    deadline = time.monotonic() + seconds
    while True:
        found = what()
        if found or time.monotonic() > deadline:
            return found
        time.sleep(0.02)


def test_domain_close_folds_a_log_that_is_long_against_the_snapshot(tmp_path, monkeypatch):
    """What a megabyte of log costs the next start is the same at any size, and a
    fold rewrites the whole snapshot. So a server that is told to stop folds when
    the log has grown to a thirty-second of the snapshot, and leaves less than
    that for the next start to replay."""
    # Only the fold on the way out is looked at here: none while the server runs.
    monkeypatch.setenv(mw.WAL_MAX_ENV, "4096")
    backend = mw.WormWireBackend()
    col = _col(backend, tmp_path)
    index = col.maintenance_state()["index"]
    if not index.get("wal_checkpoint") or "fold_leaving_bytes" not in index:
        backend.close()
        pytest.skip("this server does not decide by itself when to fold its log")
    assert index["fold_leaving_bytes"] == 1 << 20  # nothing to measure against yet
    _fill(col, 0, 13000)  # about 52 MiB
    data_dir, server = col._link.data_dir, col._link.proc
    snapshot, wal = (os.path.join(data_dir, name) for name in ("wormdb.snapshot", "wormdb.wal"))
    backend.close()
    assert server.wait(timeout=30) == 0
    assert os.path.getsize(wal) == 0
    size = os.path.getsize(snapshot)

    # A megabyte and a bit: more than the least a fold is taken for, less than
    # a thirty-second of this snapshot. It stays in the log.
    backend = mw.WormWireBackend()
    col = _col(backend, tmp_path, create=False)
    floor = col.maintenance_state()["index"]["fold_leaving_bytes"]
    assert floor == size // 32 > 1 << 20
    _fill(col, 13000, 300)
    left = col.maintenance_state()["wal_bytes"]
    assert 1 << 20 < left < floor
    server = col._link.proc
    backend.close()
    assert server.wait(timeout=30) == 0
    assert os.path.getsize(wal) == left
    assert os.path.getsize(snapshot) == size

    # The next session reads those rows back out of the log, adds to it, and
    # takes it past the mark: folded.
    backend = mw.WormWireBackend()
    col = _col(backend, tmp_path, create=False)
    assert col.count() == 13300
    st = col.maintenance_state()["index"]
    assert st["own_vectors"] == (0 if st.get("stable_writes") else 300)
    _fill(col, 13300, 200)
    assert col.maintenance_state()["wal_bytes"] > floor
    server = col._link.proc
    backend.close()
    assert server.wait(timeout=30) == 0
    assert os.path.getsize(wal) == 0
    assert os.path.getsize(snapshot) > size

    backend = mw.WormWireBackend()
    try:
        col = _col(backend, tmp_path, create=False)
        assert col.count() == 13500
        assert col.maintenance_state()["index"]["own_vectors"] == 0
        assert col.get(ids=["d0", "d13299", "d13499"]).documents == ["x" * 4096] * 3
    finally:
        backend.close()


def test_domain_running_server_folds_at_sixteen_megabytes_left_to_itself(tmp_path):
    """Nobody has to set anything: a server that runs on folds once its log holds
    16 MiB and a quarter of the snapshot, which is the most a server that is
    killed leaves the next start to replay."""
    backend = mw.WormWireBackend()
    try:
        col = _col(backend, tmp_path)
        index = col.maintenance_state()["index"]
        if not index.get("fold_running_bytes"):
            pytest.skip("this server does not fold its log while it runs")
        assert index["fold_running_bytes"] == 16 << 20
        data_dir = col._link.data_dir
        _fill(col, 0, 3500)  # about 14 MiB
        assert col.maintenance_state()["wal_bytes"] > 12 << 20
        assert "while serving" not in _log(data_dir)
        _fill(col, 3500, 1000)  # past the mark
        assert _until(lambda: "while serving" in _log(data_dir))
        assert col.maintenance_state()["wal_bytes"] < 8 << 20
        assert col.count() == 4500
    finally:
        backend.close()


def test_domain_running_server_folds_its_log_by_itself(tmp_path, monkeypatch):
    """A server that is never told to stop does not let its log grow without end:
    it folds it while it goes on answering, and a server that is killed after that
    starts again from a short log."""
    monkeypatch.setenv(mw.WAL_MAX_ENV, "1")  # at 1 MiB, whatever the snapshot's size
    backend = mw.WormWireBackend()
    col = _col(backend, tmp_path)
    index = col.maintenance_state()["index"]
    if not index.get("fold_running_bytes"):
        backend.close()
        pytest.skip("this server does not fold its log while it runs")
    assert index["fold_running_bytes"] == 1 << 20
    data_dir, server = col._link.data_dir, col._link.proc
    _fill(col, 0, 3000)  # about 12 MiB, in batches of 2 MiB
    rows = 3000

    def short():
        # A write that returned while a fold was being written started none:
        # the next one does, if the log is long again.
        nonlocal rows
        col.add(ids=[f"d{rows}"], documents=["small"], embeddings=[V])
        rows += 1
        return col.maintenance_state()["wal_bytes"] < 1 << 20

    assert _until(short)
    assert _log(data_dir).count("while serving") >= 2
    assert os.path.getsize(os.path.join(data_dir, "wormdb.snapshot")) > 8 << 20
    assert col.count() == rows
    last = f"d{rows - 1}"

    # Killed, not closed: nothing is folded on the way out.
    server.kill()
    server.wait(timeout=10)
    backend.close()
    monkeypatch.delenv(mw.WAL_MAX_ENV)
    backend = mw.WormWireBackend()
    try:
        col = _col(backend, tmp_path, create=False)
        assert col.count() == rows
        assert col.get(ids=["d0", "d2999", last]).documents == ["x" * 4096] * 2 + ["small"]
        # Only what the short log held was replayed.
        assert col.maintenance_state()["index"]["own_vectors"] < 300
    finally:
        backend.close()


def test_domain_fold_that_cannot_be_written_costs_nothing_but_the_fold(tmp_path, monkeypatch):
    """A fold only spares later starts a replay. When the snapshot cannot be written
    the log stays whole, writes are answered as before, and the server does not try
    again on every write; once the way is clear it folds."""
    monkeypatch.setenv(mw.WAL_MAX_ENV, "2")
    backend = mw.WormWireBackend()
    col = _col(backend, tmp_path)
    if not col.maintenance_state()["index"].get("fold_running_bytes"):
        backend.close()
        pytest.skip("this server does not fold its log while it runs")
    data_dir, server = col._link.data_dir, col._link.proc
    in_the_way = os.path.join(data_dir, "wormdb.snapshot.tmp")
    os.mkdir(in_the_way)  # where the engine writes a snapshot before it puts it in place

    def failed():
        return _log(data_dir).count("could not fold")

    _fill(col, 0, 600)  # 2.4 MiB: long
    assert _until(failed) == 1
    # It tries again when the log has grown by an eighth of the mark, 256 KiB:
    # not for these.
    for i in range(600, 620):
        col.add(ids=[f"d{i}"], documents=["x" * 4096], embeddings=[V])
    time.sleep(0.2)
    assert failed() == 1
    _fill(col, 620, 100)
    assert _until(lambda: failed() == 2)
    assert col.count() == 720
    assert not os.path.exists(os.path.join(data_dir, "wormdb.snapshot"))

    os.rmdir(in_the_way)
    _fill(col, 720, 100)
    assert _until(lambda: "while serving" in _log(data_dir))
    assert _until(lambda: col.maintenance_state()["wal_bytes"] < 2 << 20)
    assert failed() == 2
    backend.close()
    assert server.wait(timeout=30) == 0

    monkeypatch.delenv(mw.WAL_MAX_ENV)
    backend = mw.WormWireBackend()
    try:
        col = _col(backend, tmp_path, create=False)
        assert col.count() == 820
        assert col.get(ids=["d0", "d619", "d819"]).documents == ["x" * 4096] * 3
    finally:
        backend.close()


# ---------------------------------------------------------------------------
# update / get_recent / lexical_search, each done inside the engine
# ---------------------------------------------------------------------------


def _calls(col, monkeypatch) -> list:
    """Record ``(procedure, reply)`` for every round trip ``col`` makes from now on."""
    seen: list = []
    real = col._exec

    def spy(procedure, *args):
        reply = real(procedure, *args)
        seen.append((procedure, reply))
        return reply

    monkeypatch.setattr(col, "_exec", spy)
    return seen


def test_domain_advertises_what_it_pushes_into_the_engine():
    assert {
        "supports_update",
        "supports_recency_order",
        "supports_lexical_search",
    } <= mw.WormWireBackend.capabilities


def test_domain_update_is_one_round_trip_that_merges_in_the_engine(backend, tmp_path, monkeypatch):
    col = _col(backend, tmp_path)
    col.add(
        ids=["a", "b", "c"],
        documents=["alpha doc", "beta doc", "gamma doc"],
        metadatas=[
            {"wing": "w", "room": "r1", "n": 1, "ratio": 1.50, "note": "café 日本"},
            {"wing": "w", "room": "r2"},
            {"wing": "v"},
        ],
        embeddings=[[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]],
    )
    seen = _calls(col, monkeypatch)

    # Metadata only: merged key by key, document and embedding left alone.
    col.update(ids=["ghost", "a"], metadatas=[{"room": "x"}, {"room": "moved", "flag": True}])
    assert [name for name, _ in seen] == ["mp_update"]
    got = col.get(ids=["a"], include=["documents", "metadatas", "embeddings"])
    assert got.metadatas == [
        {"wing": "w", "room": "moved", "n": 1, "ratio": 1.5, "note": "café 日本", "flag": True}
    ]
    assert got.documents == ["alpha doc"]
    assert got.embeddings == [[1.0, 0.0, 0.0, 0.0]]

    # Document and embedding: the metadata stays as it was.
    col.update(ids=["b"], documents=["beta rewritten"], embeddings=[[0, 0, 0, 1]])
    got = col.get(ids=["b"], include=["documents", "metadatas", "embeddings"])
    assert (got.documents, got.metadatas) == (["beta rewritten"], [{"wing": "w", "room": "r2"}])
    assert got.embeddings == [[0.0, 0.0, 0.0, 1.0]]
    nearest = col.query(query_embeddings=[[0, 0, 0, 1]], n_results=1)
    assert nearest.ids == [["b"]] and nearest.distances[0][0] == pytest.approx(0.0, abs=1e-6)

    # A value set to None is stored as null; a document that needs escaping
    # brings its flag with it and still reads back verbatim.
    col.update(ids=["c"], documents=["nul \x00 inside"], metadatas=[{"wing": None}])
    got = col.get(ids=["c"])
    assert (got.documents, got.metadatas) == (["nul \x00 inside"], [{"wing": None}])
    col.update(ids=["c"], documents=["plain again"])
    assert col.get(ids=["c"]).documents == ["plain again"]

    # Rows keep their place, filters see the new values, nothing was created.
    assert col.get().ids == ["a", "b", "c"]
    assert col.get(where={"room": "moved"}).ids == ["a"]
    assert col.count() == 3
    with pytest.raises(DimensionMismatchError):
        col.update(ids=["a"], embeddings=[[1.0, 2.0]])
    with pytest.raises(ValueError):
        col.update(ids=["a"])
    with pytest.raises(ValueError):
        col.update(ids=["a", "b"], documents=["only one"])


def _reference_recent(col, limit, where, order_field="filed_at"):
    """What every backend must return: storage order, sorted by the shared key."""
    from mempalace.backends.base import recency_sort_key

    everything = col.get(where=where, include=["metadatas"])
    order = sorted(
        range(len(everything.ids)),
        key=lambda i: recency_sort_key(everything.metadatas[i], order_field),
        reverse=True,
    )
    return [everything.ids[i] for i in order[:limit]]


def _random_stamp(rng: random.Random):
    """A ``filed_at`` in one of the shapes a palace accumulates over the years."""
    from datetime import datetime, timedelta, timezone

    # Clustered within a few days, so zones and offsets really do reorder them.
    moment = datetime(2026, 3, 10, tzinfo=timezone.utc) + timedelta(
        seconds=rng.randrange(0, 4 * 86400), microseconds=rng.choice([0, 0, 250000, 123456])
    )
    shape = rng.randrange(12)
    if shape < 4:
        return moment.isoformat()  # what MemPalace writes today
    if shape == 4:
        return moment.replace(tzinfo=None).isoformat() + "Z"
    if shape == 5:
        zone = timezone(timedelta(minutes=rng.choice([-720, -330, 60, 345, 840])))
        return moment.astimezone(zone).isoformat()
    if shape in (6, 7):
        return moment.replace(tzinfo=None).isoformat()  # older writers: local, no offset
    if shape == 8:
        return moment.date().isoformat()
    if shape == 9:
        return rng.choice(
            [
                "yesterday",
                " " + moment.isoformat(),
                moment.strftime("%Y%m%dT%H%M%S"),
                "2026-03-11T07",
                "zzz \x00 odd",
                " ",
            ]
        )
    if shape == 10:
        return rng.choice(["", 7, None, True, 1.5])
    return _MISSING


_MISSING = object()


@pytest.mark.parametrize("zone_minutes", [None, 0, 13 * 60, -11 * 60, 330])
def test_domain_get_recent_is_the_reference_ordering(backend, tmp_path, monkeypatch, zone_minutes):
    from datetime import timedelta, timezone

    from mempalace import timeutil

    if zone_minutes is not None:
        # A timestamp without an offset is local time in the reader's zone.
        monkeypatch.setattr(timeutil, "_LOCAL_TZ", timezone(timedelta(minutes=zone_minutes)))
    rng = random.Random(zone_minutes or 7)
    col = _col(backend, tmp_path)
    n = 400
    metas = []
    for i in range(n):
        meta = {"wing": rng.choice(["a", "b", "c"]), "i": i}
        stamp = _random_stamp(rng)
        if stamp is not _MISSING:
            meta["filed_at"] = stamp
        metas.append(meta)
    col.add(
        ids=[f"d{i:03d}" for i in range(n)],
        documents=[f"doc {i}" for i in range(n)],
        metadatas=metas,
        embeddings=[V] * n,
    )

    seen = _calls(col, monkeypatch)
    for where in (None, {"wing": "a"}, {"$and": [{"wing": {"$ne": "a"}}, {"i": {"$gte": 200}}]}):
        for limit in (1, 3, 25, 150, n, n + 50):
            got = col.get_recent(limit=limit, where=where, include=["metadatas"])
            assert got.ids == _reference_recent(col, limit, where), (where, limit)
            assert [meta["i"] for meta in got.metadatas] == [int(doc_id[1:]) for doc_id in got.ids]
    # This palace cannot be ranked by the server alone, and it said so. What it
    # handed over for the small limits was a fraction of the collection.
    replies = [reply for name, reply in seen if name == "mp_recent"]
    assert all(mw._RECENT_HEAD.unpack_from(reply, 0)[1] == 0 for reply in replies)
    assert mw._RECENT_HEAD.unpack_from(replies[0], 0)[0] < n
    assert col.get_recent(limit=0).ids == []
    assert col.get_recent(limit=5, order_field="nobody_has_this").ids == col.get(limit=5).ids


def test_domain_get_recent_is_ranked_in_the_engine_for_utc_stamps(backend, tmp_path, monkeypatch):
    from datetime import datetime, timedelta, timezone

    rng = random.Random(3)
    col = _col(backend, tmp_path)
    n = 3000
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    stamps = [(base + timedelta(seconds=rng.randrange(0, 10**7))).isoformat() for _ in range(n)]
    col.add(
        ids=[f"d{i:04d}" for i in range(n)],
        documents=[f"doc {i} \x00" if i % 500 == 0 else f"doc {i}" for i in range(n)],
        metadatas=[{"filed_at": stamp, "wing": "ab"[i % 2]} for i, stamp in enumerate(stamps)],
        embeddings=[V] * n,
    )
    seen = _calls(col, monkeypatch)

    got = col.get_recent(limit=10)
    # One round trip, answered in order by the server: nothing left to sort or fetch.
    assert [name for name, _ in seen] == ["mp_recent"]
    assert mw._RECENT_HEAD.unpack_from(seen[0][1], 0)[1] == 1
    assert got.ids == _reference_recent(col, 10, None)
    assert [meta["filed_at"] for meta in got.metadatas] == sorted(stamps, reverse=True)[:10]
    assert got.documents == [f"doc {int(doc_id[1:])}" for doc_id in got.ids]

    # Ids only, the wide window a caller ranks before reading a page of it.
    del seen[:]
    ids_only = col.get_recent(limit=n, where={"wing": "a"}, include=[])
    assert [name for name, _ in seen] == ["mp_recent"]
    assert ids_only.ids == _reference_recent(col, n, {"wing": "a"})
    assert (ids_only.documents, ids_only.metadatas) == ([], [])
    # Escaped records come back decoded like any other read.
    everything = col.get_recent(limit=n)
    assert everything.documents[everything.ids.index("d0500")] == "doc 500 \x00"
    assert "_mempalace_escaped" not in everything.metadatas[everything.ids.index("d0500")]


def test_domain_tokenizer_splits_where_python_does(backend, tmp_path):
    """Every assigned code point, in a context that shows how it tokenizes."""
    import unicodedata

    from mempalace.lexical import tokenize

    col = _col(backend, tmp_path)

    def engine_tokens(text: str) -> list:
        reply = col._link.exec("mp_tokens", text)
        return reply.decode("utf-8").split("\n")[:-1] if reply else []

    def python_tokens(text: str) -> list:
        # The engine folds a final sigma into the ordinary one (lexicon.zig).
        return [token.replace("ς", "σ") for token in tokenize(text)]

    samples = [
        "The Quick_Brown fox, a 42 x1!",
        "Héllo WÖRLD—Straße “Ñandú”",
        "İstanbul xİy ΟΔΟΣ σοφός",
        "日本語のテキストabc東京 x日y 日",
        "Привет, МИР! ١٢٣ ＡＢＣ éa",
        "snake_case __init__ a_b a-b a.b 3.14 1e10 it's",
        "\U0001f600 emoji \U00010400\U00010401 deseret \U0001d7ce\U0001d7cf",
    ]
    for text in samples:
        assert engine_tokens(text) == python_tokens(text), text

    # The tables are generated from one Unicode version; a character this
    # Python does not know yet cannot be compared.
    block = []
    for cp in range(0x80, 0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        char = chr(cp)
        if unicodedata.category(char) in ("Cn", "Co"):
            continue
        block.append(f"a{char}b {char}{char}")
        if len(block) == 4000:
            text = " | ".join(block)
            assert engine_tokens(text) == python_tokens(text), f"near U+{cp:04X}"
            block = []
    text = " | ".join(block)
    assert engine_tokens(text) == python_tokens(text)


def _reference_lexical(col, query, n_results, where=None):
    """BM25 with the collection's statistics, then the filter, then the cut."""
    from mempalace.lexical import bm25_scores

    everything = col.get(include=["documents", "metadatas"])
    scores = bm25_scores(query, everything.documents)
    ranked = [
        (score, doc_id)
        for score, doc_id, meta in zip(scores, everything.ids, everything.metadatas)
        if score > 0 and (where is None or matches_where(meta, where))
    ]
    ranked.sort(key=lambda pair: pair[0], reverse=True)
    return ranked[:n_results]


def _assert_lexical_matches(col, query, n_results=10, where=None):
    hits = col.lexical_search(query=query, n_results=n_results, where=where).hits
    expected = _reference_lexical(col, query, n_results, where)
    assert len(hits) == len(expected), query
    assert [hit.score for hit in hits] == pytest.approx([score for score, _ in expected], rel=1e-5)
    # Equal scores may come back in either order; everything else must agree.
    reference = dict(
        (doc_id, score) for score, doc_id in _reference_lexical(col, query, 10**9, where)
    )
    for hit in hits:
        assert hit.score == pytest.approx(reference[hit.id], rel=1e-5), (query, hit.id)
    return hits


def test_domain_lexical_search_is_bm25_inside_the_engine(tmp_path):
    rng = random.Random(21)
    vocabulary = [f"word{i}" for i in range(60)] + [
        "Auth",
        "migration",
        "日本語",
        "東京",
        "café",
        "naïve",
        "snake_case",
        "x1",
    ]
    n = 500
    documents = [
        " ".join(rng.choice(vocabulary) for _ in range(rng.randrange(0, 40))) for _ in range(n)
    ]
    documents[7] = "escaped \x00 auth migration notes"
    documents[8] = ""
    ids = [f"d{i:03d}" for i in range(n)]
    metadatas = [{"wing": rng.choice(["a", "b"]), "i": i} for i in range(n)]
    queries = [
        "auth migration",
        "WORD3 word17 word17 missing",
        "日本",
        "東京 café",
        "snake_case x1",
        "escaped notes",
    ]

    backend = mw.WormWireBackend()
    try:
        col = _col(backend, tmp_path)
        col.add(ids=ids, documents=documents, metadatas=metadatas, embeddings=[V] * n)
        for query in queries:
            _assert_lexical_matches(col, query)
            _assert_lexical_matches(col, query, n_results=3, where={"wing": "a"})
            _assert_lexical_matches(col, query, n_results=n)
        assert col.lexical_search(query="nothing-like-this zzzz").hits == []
        assert col.lexical_search(query="", n_results=5).hits == []
        assert col.lexical_search(query="auth", n_results=0).hits == []
        hit = col.lexical_search(query="escaped", n_results=1).hits[0]
        assert (hit.id, hit.document) == ("d007", documents[7])
        assert hit.metadata == metadatas[7]
        assert col.maintenance_state()["index"]["lexical_ready"] is True

        # Every kind of write moves the index with it.
        col.upsert(
            ids=["d000"], documents=["zebra crossing"], metadatas=[{"wing": "a"}], embeddings=[V]
        )
        col.update(ids=["d001"], documents=["zebra again, zebra"])
        col.update(ids=["d002"], metadatas=[{"wing": "z"}])
        col.delete(ids=["d003", "d007"])
        col.delete(where={"i": {"$gte": 100, "$lt": 450}})  # enough to renumber the rows
        assert [hit.id for hit in col.lexical_search(query="zebra").hits] == ["d001", "d000"]
        assert col.lexical_search(query="escaped").hits == []
        for query in queries:
            _assert_lexical_matches(col, query, n_results=50)
            _assert_lexical_matches(col, query, n_results=50, where={"wing": "z"})
        before = [
            (hit.id, hit.score) for hit in col.lexical_search(query="word3 auth", n_results=40).hits
        ]
    finally:
        backend.close()

    # A restarted server rebuilds the index from the stored documents, in the
    # background, without waiting for anyone to search.
    backend = mw.WormWireBackend()
    try:
        col = _col(backend, tmp_path, create=False)
        deadline = time.monotonic() + 30
        while not col.maintenance_state()["index"]["lexical_ready"]:
            assert time.monotonic() < deadline, "the lexical index was never built"
            time.sleep(0.01)
        after = [
            (hit.id, hit.score) for hit in col.lexical_search(query="word3 auth", n_results=40).hits
        ]
        assert after == before
    finally:
        backend.close()
