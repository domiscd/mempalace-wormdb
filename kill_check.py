"""Does an acknowledged write survive a hard kill of the server?

    python kill_check.py [N]

Files N drawers, then kills the mempalace-wormdb process the moment the last
reply arrives: no close, no checkpoint. A fresh server on the same directory
must hold every one of them.

Point MEMPALACE_WORMDB_SERVER at a build made against a WormDB without the
durability barrier (the first commit of igorls/wormdb#104; the listener hook
and thread_start are the parts the server cannot be built without) to see
what the barrier changes: upstream answers a write once its record is queued
for the WAL writer thread, so the tail of the last batch is lost.
"""

import json
import os
import shutil
import sys
import tempfile


def run(palace_dir: str, n: int = 3000, dim: int = 384) -> dict:
    import numpy as np

    import mempalace_wormwire as mw
    from mempalace.backends.base import PalaceRef

    ref = PalaceRef(id=palace_dir, local_path=palace_dir)
    vectors = np.random.default_rng(3).standard_normal((n, dim)).astype("float32")

    first = mw.WormWireBackend()
    col = first.get_collection(palace=ref, collection_name="mempalace_drawers", create=True)
    durable_ack = col.maintenance_state()["durable_ack"]
    for lo in range(0, n, 1000):
        span = range(lo, min(lo + 1000, n))
        col.upsert(
            ids=[f"d{i:05d}" for i in span],
            documents=[f"drawer {i} " + "verbatim text " * 30 for i in span],
            metadatas=[{"wing": f"w{i % 7}", "n": i} for i in span],
            embeddings=vectors[lo : lo + len(span)].tolist(),
        )
    server = col._link.proc
    server.kill()  # TerminateProcess / SIGKILL: nothing in the server gets to run
    server.wait(timeout=10)
    first.close()

    second = mw.WormWireBackend()
    try:
        col = second.get_collection(palace=ref, collection_name="mempalace_drawers", create=False)
        present = col.count()
        last = col.get(ids=[f"d{n - 1:05d}"]).ids
    finally:
        second.close()
    return {
        "durable_ack": durable_ack,
        "acknowledged": n,
        "after_restart": present,
        "last_drawer_present": bool(last),
    }


if __name__ == "__main__":
    home = tempfile.mkdtemp(prefix="wormkill_home_")
    for key in ("HOME", "USERPROFILE"):
        os.environ[key] = home
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    work = tempfile.mkdtemp(prefix="wormkill_")
    try:
        print(json.dumps(run(work, int(sys.argv[1]) if len(sys.argv) > 1 else 3000)))
    finally:
        shutil.rmtree(work, ignore_errors=True)
        shutil.rmtree(home, ignore_errors=True)
