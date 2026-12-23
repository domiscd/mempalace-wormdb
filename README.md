# mempalace-wormdb

A storage backend for [MemPalace](https://github.com/MemPalace/mempalace) built as a
[WormDB](https://github.com/igorls/wormdb) *domain*: MemPalace's storage operations
written in Zig as procedures compiled into a WormDB server binary, and a thin Python
client that speaks WormWire to it.

Experimental. It passes MemPalace's shared backend assertions and its own tests, but
it is not wired into MemPalace, has been built and measured on Windows only, and
builds against a fork branch of the engine: the changes of
[igorls/wormdb#104](https://github.com/igorls/wormdb/pull/104) are upstream, the port
to a Zig 0.18 development build and the performance work on top of them are not.

## How it fits together

- `src/` is the domain. `domain.zig` holds the `mp_*` procedures (upsert, update,
  delete, get, query, lexical search, newest-first reads, facets, stats and
  checkpoint); `index.zig`, `coarse.zig` and `kernel.zig` are the exact vector scan
  and `pool.zig` the helper threads it fans out to; `lexicon.zig` is the word index,
  tokenizing as `mempalace.lexical` does; `filter.zig` evaluates `where` and
  `where_document` filters in the server. `main.zig` composes the engine and the
  domain into the `mempalace-wormdb` server.
- `mempalace_wormwire.py` is the backend MemPalace sees. Every backend call is one
  `EXEC mp_*` round trip over TCP. By default it runs one server per palace, data in
  `<palace>/wormdb-domain/`, bound to 127.0.0.1 on a port the system picks; the first
  process that needs the server starts it and any number of processes share it. Its
  module docstring describes the topology, when the log is folded into the snapshot,
  and what the client still does itself.
- Drawers are stored verbatim. A write is on disk (fsynced) before it is answered.
- Vector search is exact cosine top-k, computed in the server.

## Build

Needs git and Zig `0.18.0-dev.1452+1261d08ff`, a development build
(`https://ziglang.org/builds/zig-<arch>-<os>-0.18.0-dev.1452+1261d08ff.<zip|tar.xz>`).
That is the build the engine was ported to and everything here was last built and
tested with. Zig 0.17 does not compile the engine at this pin, and other 0.18
development builds have not been tried.

```
git clone https://github.com/domiscd/mempalace-wormdb
cd mempalace-wormdb
git submodule update --init deps/wormdb
git -C deps/wormdb submodule update --init --depth 1 deps/meshguard
zig build -Doptimize=ReleaseFast
```

The server is `zig-out/bin/mempalace-wormdb` (`.exe` on Windows). Do not clone with
`--recurse-submodules`: WormDB's QUIC submodules are large and not needed here.

## Test

```
zig build test --summary all
zig fmt --check src build.zig
```

55 tests; `-Doptimize=ReleaseFast` and `-Dengine-kernel=true` are the other two
variants worth running.

The Python tests need an interpreter that has `mempalace`, `numpy` and `pytest`, and
the server built as above:

```
python -m pytest -q
ruff check . && ruff format --check .
python kill_check.py
```

62 tests. Every test palace gets its own server, and `conftest.py` redirects HOME so
no real palace is touched. The tests run MemPalace's shared backend assertions, which
live in MemPalace's source tree (`tests/_backend_conformance.py`), not in its wheel:
they are found beside an editable or source install of `mempalace`, in a `mempalace`
checkout next to this one, or where `MEMPALACE_WORMDB_CONFORMANCE` points.

`kill_check.py` files 3,000 drawers, kills the server the moment the last reply
arrives, and counts what a fresh server finds.

## Using it with MemPalace

The package declares two `mempalace.backends` entry points, `wormdb` and `wormwire`.
They are two names for one backend and one on-disk format. A palace keeps the name it
was created under: opened under the other name, MemPalace refuses it as a mismatch.

The package is not on PyPI. Build the server as above, pack a wheel that carries it,
and install that wheel into the environment that runs MemPalace:

```
python tools/build_wheel.py
pip install dist/mempalace_wormdb-0.2.0-py3-none-win_amd64.whl
```

Then `MEMPALACE_BACKEND=wormdb`, or `"backend": "wormdb"` in
`~/.mempalace/config.json`, selects it for a new palace path. A path that
already holds another backend's files is refused by the same mismatch guard.

The server in a wheel is built for the CPU of the machine that built it unless
`zig build` is given a target (`-Dcpu=x86_64_v3` is what the release workflow uses).

Without installing, with this directory on `sys.path`:

```python
import mempalace_wormwire

mempalace_wormwire.register()  # then MEMPALACE_BACKEND=wormdb selects it
```

| Variable | Meaning |
|---|---|
| `MEMPALACE_WORMDB_SERVER` | Path to the server binary. Default: the one an installed wheel carries, else `zig-out/bin` beside the module. |
| `MEMPALACE_WORMDB_URL` | `host:port` of one shared server for every palace, instead of one server per palace. |
| `MEMPALACE_WORMDB_SYNC` | `0` starts managed servers with `--no-sync`: replies do not wait for fsync. |
| `MEMPALACE_WORMDB_SCAN_THREADS` | Threads one large scan may use (1 = serial). |
| `MEMPALACE_WORMDB_WAL_MAX_MB` | A fixed log size at which a running server folds its log into the snapshot, in place of its own rule. |

## Benchmarks

`bench.py <backend> [N]` runs one workload against one backend; `bench_all.py`
repeats it for several backends and sizes and reports medians;
`tools/compare_servers.py` alternates server builds in one sitting, which is the only
way a small difference between two builds can be believed on this machine.

`results/` keeps the summaries, oldest to newest: `bench_baseline.json`, then
`bench_after_restart`, `_scan`, `_close`, `_snapshot`, `_memory`, `_folding`. Each
carries notes on what changed and how to read the figures.

From `results/bench_after_folding.json`: 100,000 drawers, 384 dimensions, medians of
5 runs, Windows, 24 logical CPUs. `rust_exact` is MemPalace's `sqlite_exact` backend
with its native scan; its column was measured in an earlier sitting on the same
machine.

| | WormDB domain | rust_exact |
|---|---|---|
| Ingest | 30,513 drawers/s | 8,230 drawers/s |
| Query, k=10 | 0.71 ms | 3.85 ms |
| Query, k=10, one wing | 0.27 ms | 0.82 ms |
| Lexical search, k=10 | 0.81 ms | 158 ms |
| One upsert, durable | 1.10 ms | 3.28 ms |
| Read one drawer by id | 0.056 ms | 0.017 ms |
| Restart, open to first query answered | 99 ms | 352 ms |
| On disk | 223 MB | 506 MB |
| Memory after restart | 373 MB server + 47 MB client | 714 MB |
| Recall at 10 | 1.0 | 1.0 |

Reading one drawer by id is the one figure here where the in-process backend wins: the
domain pays a TCP round trip.

## The engine

`deps/wormdb` is a git submodule pinned to the WormDB commit this domain is built and
tested against, on the branch `mempalace-zig18-perf` of
[domiscd/wormdb](https://github.com/domiscd/wormdb). That branch is WormDB `main` at
`5e250f2` plus:

- the fourteen commits of [igorls/wormdb#104](https://github.com/igorls/wormdb/pull/104),
  review fixes included. They are upstream since 7 December 2026.
- a port of the engine to the Zig 0.18 development build named under "Build".
- performance work in the server, the storage layer and the vector code.

The port and the performance work are not upstream, so the submodule cannot point at
`igorls/wormdb` yet.

The server does not build without two of the #104 changes (`ServerConfig.on_listening`,
which is how it announces its port, and `compat.thread_start`). The others are detected at
compile time and the server works without them, with less: no durability barrier
means a reply only says "queued" (`maintenance_state()["durable_ack"]` tells which
server is running), no `Store.checkpoint` means the log cannot be shortened while the
server runs, and no `Store.inSnapshot` means the index copies every vector.

## Known limits

- Windows is the platform this is built and measured on. On Linux the tests pass
  (Ubuntu under WSL), but only with the engine's libsodium link turned off, for which
  `build.zig` has no option yet, and a Debug build for a CPU with AVX-VNNI fails in
  Zig's own backend. macOS has not been tried.
- Vector search is an exact scan. There is no approximate index.
- Not on PyPI, and MemPalace has no `wormdb` extra: the wheel is built and installed
  by hand. Not part of MemPalace's own test runs.
- On Windows about one fold in 150 that replaces a snapshot written a second earlier
  waits two to three seconds in the rename. Reads and writes carry on; a server told
  to stop in that time waits.

## License

MIT, see [LICENSE](LICENSE). MemPalace and WormDB are MIT too; the engine in
`deps/wormdb` keeps its own license and third-party notices.

`src/unicode_tables.zig` is generated from the Unicode Character Database
(Unicode 16.0.0, through Python's `unicodedata`), which Unicode, Inc. publishes
under the [Unicode License v3](https://www.unicode.org/license.txt).
