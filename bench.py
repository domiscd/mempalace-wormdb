"""One workload, every backend: timings on this machine.

    python bench.py <backend> [N] [--json FILE] [--native DIR]

    wormwire          the WormDB domain over WormWire (this repository); replies after fsync
    wormwire_nosync   the same, server started with --no-sync: replies do not wait for fsync
    chroma            MemPalace's default backend (ChromaDB; approximate HNSW search)
    rust_exact        sqlite_exact with the native scan (pass --native DIR unless installed)
    sqlite_exact      MemPalace's in-tree exact backend

N drawers (default 20000) of 384-d unit vectors with the neighbourhood structure of
real embeddings, ~500-byte documents, four metadata fields; every backend gets the same data, calls and batch sizes.
HOME is redirected first, so no real palace is touched.

Everything named ``reopen_*`` runs in a second process, so no backend answers
from what the first one left loaded. The operating system's file cache is warm
there all the same: these are restart numbers, not first-boot numbers.
"""

import argparse
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timedelta, timezone

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("kind", nargs="?", default="wormwire")
parser.add_argument("n", nargs="?", type=int, default=20_000)
parser.add_argument("--json", help="also write the result to this file")
parser.add_argument("--native", help="directory holding mempalace_core_rs, for rust_exact")
parser.add_argument("--reopen", help=argparse.SUPPRESS)  # second process: the palace to open
parser.add_argument("--queries", help=argparse.SUPPRESS)  # second process: saved query vectors
args = parser.parse_args()
KIND, N = args.kind, args.n

home = os.environ.get("WORMBENCH_HOME") or tempfile.mkdtemp(prefix="wormbench_home_")
os.environ["WORMBENCH_HOME"] = home
for key in ("HOME", "USERPROFILE"):
    os.environ[key] = home
for key in [k for k in os.environ if k.startswith(("MEMPALACE_", "MEMPAL_")) and "WORMDB" not in k]:
    os.environ.pop(key)
os.environ.pop("MEMPALACE_WORMDB_SYNC", None)
if KIND == "wormwire_nosync":
    os.environ["MEMPALACE_WORMDB_SYNC"] = "0"
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
if args.native:
    # Not PYTHONPATH: importing mempalace drops whatever PYTHONPATH put on sys.path.
    sys.path.insert(0, os.path.abspath(args.native))

started = time.perf_counter()
import numpy as np  # noqa: E402

from mempalace.backends.base import PalaceRef  # noqa: E402

DIM = 384
NAME = "mempalace_drawers"
QUERIES = 100


def make_backend():
    if KIND in ("wormwire", "wormwire_nosync"):
        import mempalace_wormwire

        return mempalace_wormwire.WormWireBackend()
    if KIND == "sqlite_exact":
        from mempalace.backends.sqlite_exact import SQLiteExactBackend

        return SQLiteExactBackend()
    if KIND == "rust_exact":
        from mempalace.backends import rust_exact

        if rust_exact._NativeVectorIndex is None:
            # Without the extension the adapter quietly runs sqlite_exact's Python scan.
            raise SystemExit(
                "rust_exact: mempalace_core_rs is not importable, so this would time the "
                "Python fallback. Build crates/mempalace-py and pass its directory as --native."
            )
        return rust_exact.RustExactBackend()
    if KIND == "chroma":
        from mempalace.backends.chroma import ChromaBackend

        return ChromaBackend()
    raise SystemExit(f"unknown backend {KIND!r}")


out = {"backend": KIND, "n": N, "dim": DIM}
errors = {}


def problem(exc):
    """What went wrong, without this machine's paths in it."""
    text = f"{type(exc).__name__}: {exc}"
    for path in filter(None, (args.reopen, globals().get("work"), here, home)):
        text = text.replace(path, "...")
    return text[:200]


def timed(fn):
    start = time.perf_counter()
    result = fn()
    return (time.perf_counter() - start) * 1000, result


def record(name, fn, digits=2):
    """One timing in milliseconds; a backend that cannot do it is noted, not fatal."""
    try:
        out[name] = round(timed(fn)[0], digits)
    except Exception as exc:  # noqa: BLE001 - the point is to finish the other rows
        errors[name] = problem(exc)


def lat(name, fn, items):
    """Median and 95th percentile over ``items``, as <name>_ms and <name>_p95_ms."""
    try:
        times = sorted(timed(lambda item=item: fn(item))[0] for item in items)
    except Exception as exc:  # noqa: BLE001
        errors[name] = problem(exc)
        return
    out[f"{name}_ms"] = round(statistics.median(times), 3)
    out[f"{name}_p95_ms"] = round(times[min(len(times) - 1, int(len(times) * 0.95))], 3)


def in_threads(count, work):
    """Run ``work(worker)`` on ``count`` threads; seconds taken and what went wrong."""
    failed = []

    def run(worker):
        try:
            work(worker)
        except Exception as exc:  # noqa: BLE001
            failed.append(problem(exc))

    threads = [threading.Thread(target=run, args=(worker,)) for worker in range(count)]
    start = time.perf_counter()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return time.perf_counter() - start, failed


def peak_rss_mb(handle=None, field="peak_working_set"):
    """Peak resident memory of this process, or of the process behind a Windows handle.

    ``field="private"`` gives what the process has committed instead: memory it was
    promised, touched or not. Windows only; resident memory does not show it."""
    if os.name != "nt":
        if handle is not None or field != "peak_working_set":
            return None
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(peak / (1e6 if sys.platform == "darwin" else 1e3), 1)
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (name, ctypes.c_size_t)
            for name in ("peak_working_set", "working_set", "a", "b", "c", "d", "e", "f", "private")
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.K32GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(Counters),
        wintypes.DWORD,
    ]
    counters = Counters()
    counters.cb = ctypes.sizeof(Counters)
    target = wintypes.HANDLE(int(handle)) if handle is not None else kernel32.GetCurrentProcess()
    if not kernel32.K32GetProcessMemoryInfo(target, ctypes.byref(counters), counters.cb):
        return None
    return round(getattr(counters, field) / 1e6, 1)


def server_rss_mb(backend, field="peak_working_set"):
    """Peak resident memory of the server this backend started, when it has one."""
    for link in getattr(backend, "_links", {}).values():
        proc = getattr(link, "proc", None)
        if proc is not None and proc.poll() is None:
            return peak_rss_mb(getattr(proc, "_handle", None), field)
    return None


def server_memory(prefix=""):
    """The server's peak resident memory and what it has committed, where they can be read."""
    for name, field in (("rss", "peak_working_set"), ("private", "private")):
        served = server_rss_mb(backend, field)
        if served is not None:
            out[f"{prefix}server_{name}_mb"] = served


def finish():
    if errors:
        out["errors"] = errors
    text = json.dumps(out, indent=1)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            handle.write(text)
    print(text)


if args.reopen:
    # The second process: a restart, as the next session sees it.
    queries = np.load(args.queries)
    ref = PalaceRef(id=args.reopen, local_path=args.reopen)
    backend = make_backend()
    out = {"reopen_import_ms": round((time.perf_counter() - started) * 1000, 1)}
    opened = time.perf_counter()
    ms, col = timed(lambda: backend.get_collection(palace=ref, collection_name=NAME, create=False))
    out["reopen_ms"] = round(ms, 1)
    ms, rows = timed(col.count)
    out["reopen_first_count_ms"] = round(ms, 1)
    record(
        "reopen_first_query_ms",
        lambda: col.query(query_embeddings=[queries[0].tolist()], n_results=10),
        1,
    )
    out["reopen_to_first_query_ms"] = round((time.perf_counter() - opened) * 1000, 1)
    out["rows_after_reopen"] = rows
    if "supports_lexical_search" in backend.capabilities:
        record(
            "reopen_first_lexical_search_ms",
            lambda: col.lexical_search(query="document number 1234", n_results=10),
            1,
        )
    record("reopen_get_recent_15_ms", lambda: col.get_recent(limit=15))
    record(
        "reopen_second_query_ms",
        lambda: col.query(query_embeddings=[queries[1].tolist()], n_results=10),
    )
    out["reopen_client_rss_mb"] = peak_rss_mb()
    server_memory("reopen_")
    backend.close()
    finish()
    sys.exit(0)


rng = np.random.default_rng(7)
RANK = 32
BASIS = rng.standard_normal((RANK, DIM)).astype("float32")


def embed(count):
    """Unit vectors shaped like real embeddings: most of the variance lies in a few dozen
    directions, so a point's nearest neighbours are clearly nearer than the rest. Plain
    Gaussian vectors in 384 dimensions are all about equally far apart, which no
    approximate index can be judged on."""
    points = rng.standard_normal((count, RANK)).astype("float32") @ BASIS
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    points += 0.15 * rng.standard_normal((count, DIM)).astype("float32") / np.sqrt(DIM)
    return points / np.linalg.norm(points, axis=1, keepdims=True)


vecs = embed(N)
queries = embed(QUERIES)
# Cosine and inner product rank alike here: the stored vectors are unit length.
truth = np.argsort(-(queries @ vecs.T), axis=1)[:, :10]
work = tempfile.mkdtemp(prefix="wormbench_")
ref = PalaceRef(id=work, local_path=work)
out["machine"] = f"{platform.system()} {platform.release()}, {os.cpu_count()} logical CPUs"
out["python"] = platform.python_version()


def query(k, where=None, include=None):
    def run(vector):
        return col.query(
            query_embeddings=[vector.tolist()], n_results=k, where=where, include=include
        )

    return run


backend = make_backend()
out["import_ms"] = round((time.perf_counter() - started) * 1000, 1)
ms, col = timed(lambda: backend.get_collection(palace=ref, collection_name=NAME, create=True))
out["open_new_ms"] = round(ms, 1)
# Filed a few seconds apart over the past months, out of order, as mining does.
filed_base = datetime(2026, 1, 1, tzinfo=timezone.utc)
filed = [
    (filed_base + timedelta(seconds=int(offset))).isoformat()
    for offset in rng.integers(0, 20_000_000, N)
]

start = time.perf_counter()
for lo in range(0, N, 1000):
    span = range(lo, min(lo + 1000, N))
    col.upsert(
        ids=[f"drawer_{i:06d}" for i in span],
        documents=[f"document number {i} " + "lorem ipsum " * 40 for i in span],
        metadatas=[
            {"wing": f"w{i % 10}", "room": f"r{i % 5}", "chunk_index": i, "filed_at": filed[i]}
            for i in span
        ],
        embeddings=vecs[lo : lo + len(span)].tolist(),
    )
out["ingest_docs_per_s"] = round(N / (time.perf_counter() - start))
record("first_count_ms", col.count)
record("first_query_ms", lambda: query(10)(queries[0]))

# Search. Recall is against the exact top ten, so approximate indexes show what they trade.
found = [col.query(query_embeddings=[q.tolist()], n_results=10, include=[]).ids[0] for q in queries]
out["recall_at_10"] = round(
    sum(len({f"drawer_{i:06d}" for i in want} & set(got)) for want, got in zip(truth, found))
    / (10 * QUERIES),
    4,
)
both = {"$and": [{"wing": "w3"}, {"room": "r3"}]}
lat("query_k10", query(10), queries)
lat("query_k75", query(75), queries)
lat("query_k500", query(500), queries[:30])
lat("query_k10_ids_only", query(10, include=[]), queries)
lat("query_k10_wing", query(10, {"wing": "w3"}), queries)
lat("query_k10_wing_room", query(10, both), queries)
lat("query_k10_range", query(10, {"chunk_index": {"$lt": N // 20}}), queries)
batch = [vector.tolist() for vector in queries[:30]]
record("query_30_in_one_call_ms", lambda: col.query(query_embeddings=batch, n_results=10))


def query_burst(worker):
    for vector in queries[worker::4]:
        col.query(query_embeddings=[vector.tolist()], n_results=10)


seconds, failed = in_threads(4, query_burst)
if failed:
    errors["query_k10_qps_4_threads"] = failed[0]
else:
    out["query_k10_qps_4_threads"] = round(QUERIES / seconds)

# Reads.
lat("get_where_limit50", lambda _: col.get(where={"wing": "w3"}, limit=50), range(20))
ids50 = [f"drawer_{i:06d}" for i in range(0, 5000, 100)]
lat("get_ids50", lambda _: col.get(ids=ids50), range(20))
lat("get_one_id", lambda i: col.get(ids=[f"drawer_{i:06d}"]), range(200))
lat("count", lambda _: col.count(), range(200))
lat("get_all_metadata", lambda _: col.get_all_metadata(), range(5))
lat("get_all_metadata_wing", lambda _: col.get_all_metadata({"wing": "w3"}), range(5))
if "supports_metadata_facets" in backend.capabilities:
    lat("facet_counts_wing", lambda _: col.facet_counts("wing"), range(20))
lat(
    "contains_doc_limit10",
    lambda _: col.get(where_document={"$contains": "number 1234 "}, limit=10),
    range(5),
)

# Newest first: the wake-up window, a filtered one, and a wide id-only window.
lat("get_recent_15", lambda _: col.get_recent(limit=15), range(20))
lat("get_recent_15_wing", lambda _: col.get_recent(limit=15, where={"wing": "w3"}), range(20))
lat("get_recent_1000_ids_only", lambda _: col.get_recent(limit=1000, include=[]), range(10))
out["recency_capability"] = "supports_recency_order" in backend.capabilities

if "supports_lexical_search" in backend.capabilities:
    # "number" is in every document, the figure in one: a rare term over a full posting list.
    lexical = [f"document number {int(i)}" for i in rng.integers(0, N, 20)]
    record("lexical_first_search_ms", lambda: col.lexical_search(query=lexical[0], n_results=10), 1)
    lat("lexical_search_k10", lambda text: col.lexical_search(query=text, n_results=10), lexical)
    lat(
        "lexical_search_k10_wing",
        lambda text: col.lexical_search(query=text, n_results=10, where={"wing": "w3"}),
        lexical,
    )


# Writes.
def write_then_count():
    col.upsert(
        ids=["one_more"],
        documents=["x"],
        metadatas=[{"wing": "w0"}],
        embeddings=[vecs[0].tolist()],
    )
    return col.count()


def upsert_one(name, i):
    col.upsert(
        ids=[name],
        documents=[f"single drawer {i} " + "lorem ipsum " * 40],
        metadatas=[{"wing": "w0", "room": "r0", "chunk_index": i}],
        embeddings=[vecs[i].tolist()],
    )


def upsert_burst(worker):
    for i in range(100):
        upsert_one(f"burst_{worker}_{i:03d}", i)


record("one_write_then_count_ms", write_then_count)
lat("single_upsert", lambda i: upsert_one(f"single_{i:04d}", i), range(100))
# Four clients filing one drawer at a time: do their commits get shared?
seconds, failed = in_threads(4, upsert_burst)
if failed:
    errors["single_upserts_per_s_4_threads"] = failed[0]
else:
    out["single_upserts_per_s_4_threads"] = round(400 / seconds)
if KIND.startswith("wormwire"):
    out["durable_ack"] = col.maintenance_state()["durable_ack"]
# A search right behind a write: drawers are filed all day while someone asks. A backend
# that reloads its vectors when the data changes pays for that here and nowhere above.
try:
    behind = []
    for i in range(10):
        upsert_one(f"fresh_{i:03d}", i)
        behind.append(timed(lambda i=i: query(10)(queries[i]))[0])
    out["query_after_one_write_ms"] = round(statistics.median(behind), 3)
except Exception as exc:  # noqa: BLE001
    errors["query_after_one_write_ms"] = problem(exc)
lat(
    "update_metadata",
    lambda i: col.update(ids=[f"drawer_{i:06d}"], metadatas=[{"touched": i}]),
    range(50),
)
moved = [f"drawer_{i:06d}" for i in range(1000, 2000)]
record(
    "update_metadata_1000_in_one_call_ms",
    lambda: col.update(ids=moved, metadatas=[{"wing": "moved"}] * len(moved)),
    1,
)
lat("delete_one", lambda i: col.delete(ids=[f"drawer_{i:06d}"]), range(100, 150))

server_memory()
servers = [
    link.proc for link in getattr(backend, "_links", {}).values() if getattr(link, "proc", None)
]
closing = time.perf_counter()
record("close_ms", backend.close, 1)
if servers:
    # A server that is told to stop finishes on its own time. Until it is gone
    # the palace is not free for the next server, and its files still change.
    for proc in servers:
        proc.wait(timeout=300)
    out["close_until_server_gone_ms"] = round((time.perf_counter() - closing) * 1000, 1)
sizes = {
    name: os.path.getsize(os.path.join(root, name))
    for root, _, names in os.walk(work)
    for name in names
}
out["disk_mb"] = round(sum(sizes.values()) / 1e6, 1)
out["disk_files_mb"] = {
    name: round(size / 1e6, 1) for name, size in sorted(sizes.items()) if size >= 100_000
}

saved = os.path.join(home, "queries.npy")
np.save(saved, queries[:2])
again = subprocess.run(
    [sys.executable, os.path.abspath(__file__), KIND, str(N), "--reopen", work]
    + ["--queries", saved]
    + (["--native", args.native] if args.native else []),
    capture_output=True,
    text=True,
)
try:
    reopened = json.loads(again.stdout)
    errors.update(reopened.pop("errors", {}))
    out.update(reopened)
except ValueError:
    errors["reopen"] = (again.stderr or again.stdout)[-300:]
shutil.rmtree(work, ignore_errors=True)
shutil.rmtree(home, ignore_errors=True)
finish()
