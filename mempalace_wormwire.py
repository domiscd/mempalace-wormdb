"""MemPalace storage backend over the MemPalace WormDB domain (WormWire). Experimental.

The work lives in WormDB. ``src/domain.zig`` is a WormDB *domain*: custom
procedures compiled into the engine binary (``mempalace-wormdb``). This module
is the thin client: every backend call is one ``EXEC mp_*`` round trip over
WormWire (TCP), with ids, metadata, verbatim documents and raw f32 vectors
packed into a single binary argument.

Topology
    managed (default)
        One ``mempalace-wormdb`` server per palace, data in
        ``<palace>/wormdb-domain/``, bound to 127.0.0.1 on a free port. The
        first process to need it starts it; the server holds an exclusive lock
        on the data dir and publishes its port and process id in
        ``endpoint.json`` as soon as it listens, so any number of MemPalace
        processes share one palace through it. A server that was killed leaves
        that file behind; a client that finds the process gone starts a new
        server without asking the dead port. The process that started it tells it to stop on ``close``
        and does not wait: the server finishes on its own time (``mp_retire``).
        While it does, it takes ``endpoint.json`` down and refuses pings, so
        nobody attaches to it, and a server started for the same palace waits
        for it to let go of the lock. Killed in that time, it loses nothing:
        the next start replays the WAL it did not get to fold.
    shared (``MEMPALACE_WORMDB_URL=host:port``)
        Every palace goes to one already-running server; a palace is a
        namespace prefix derived from its path.

Log and snapshot
    A write is appended to the server's log (WAL) and is on disk before it is
    answered. When the log is folded into the snapshot is the server's
    decision; the client never asks. A megabyte of log costs the same at any
    palace size: every later start replays it (about 0.9 ms) and that server
    holds its rows apart from the snapshot (about 2 MB). A fold rewrites the
    whole snapshot, about half a millisecond a megabyte. So the server folds
    when the log is long against the snapshot: told to stop, at a
    thirty-second of it (1 MiB at least), which keeps the next start within a
    few percent of a clean one; and by itself while it runs, at a quarter of
    it (16 MiB at least), written behind the writes without holding them up,
    which bounds the log and the start of a server that was killed. Loading
    100,000 drawers into a new palace takes nine such folds and is about 2%
    slower for them; a query that arrives while one is written (0.17 s at
    that size) takes a fifth to two fifths longer. Killed at the end of that
    load, the server answers again after 151 ms instead of 251.
    ``maintenance_state()["index"]`` gives both sizes (``fold_leaving_bytes``,
    ``fold_running_bytes``); ``MEMPALACE_WORMDB_WAL_MAX_MB`` puts a fixed size
    in place of the second.

    A fold ends with the new snapshot renamed over the old one. On Windows
    that rename was now and then refused for two to three seconds (about one
    fold in 150 that replaced a snapshot written a second earlier; by whom
    was not established). Nothing waits for it but a server that is told to
    stop in that time, and whoever starts the next one right away.

What the client still does itself
    * stored-text escaping (``mempalace.stored_text``), which is MemPalace's
      own reversible policy and happens before any backend sees the text;
    * a ``where_document`` re-check in Python for the rare record that is
      stored escaped (the server matches stored bytes);
    * the last step of a newest-first read when a timestamp has no UTC offset
      or is in a form only Python's parser can judge: the server then sends
      the few rows that could still be among the newest, and the ordering is
      finished here with ``timeutil.recency_key`` (see ``get_recent``).

Vector search
    Exact cosine top-k, computed in the server. Above a few thousand rows a
    query first reads a copy of every row at one byte per dimension, which
    comes with a proven bound on the exact score, and scores in full only the
    rows that could still be in the answer (``src/coarse.zig``). The result is
    the full scan's, bit for bit. ``maintenance_state()["index"]`` says how
    many queries went that way (``coarse_queries``), how many rows they scored
    in full (``coarse_rows``) and what the copies cost (``coarse_bytes``).

    The full vectors are read where the store keeps them, inside the snapshot
    it was opened from; the index holds a copy only of a vector written since
    the server started (``own_vectors`` counts them), until the next restart.

Engine
    The server is built against the WormDB commit that ``deps/wormdb`` is
    pinned to (Zig 0.17): WormDB main at 5e250f2 plus the seven commits
    proposed upstream in igorls/wormdb#104. They are:

    * a hook the listener calls once it is bound (``ServerConfig.on_listening``),
      which is how the server announces its port; the server does not build
      without it;
    * threads whose stacks grow as they are used (``core.compat.thread_start``).
      On Windows the stack size a thread is started with is committed up
      front, and the default of 16 MiB cost a server with 48 workers about
      1 GB of committed memory that nothing touched. The server's own threads
      start the same way, so it does not build without this either;
    * a snapshot that is read in one piece, by several threads when it is
      large, with entries pointing into it;
    * a snapshot that is written from the rows where they are: taking one
      lists the rows under the store's locks (about 1 ms at 100,000 rows)
      instead of copying them there (about 40 ms, and a second copy of the
      data in memory), so queries and reads go on while it is written;
    * a durability barrier: the server answers a write only after its WAL
      records are fsynced;
    * a checkpoint that works while the WAL writer runs, so a server that is
      told to stop can fold a long WAL into the snapshot before it exits;
    * ``Store.inSnapshot``, which says whether bytes lie in the snapshot the
      store was opened from. Those bytes stay where they are until the store
      is closed, which is what lets the index read a vector there.

    The last three are optional. Built without the first two of them the
    server still works, but a reply only means "queued":
    ``maintenance_state()["durable_ack"]`` says which one is running, and
    ``kill_check.py`` shows the difference. Built without the third the index
    copies every vector, 1,536 bytes a row at 384 dimensions.

Run
    zig build -Doptimize=ReleaseFast
    python -m pytest -q

    The server is looked for in ``zig-out/bin`` beside this file;
    ``MEMPALACE_WORMDB_SERVER`` names another build.
"""

from __future__ import annotations

import atexit
import codecs
import collections
import hashlib
import json
import logging
import os
import re
import selectors
import socket
import struct
import subprocess
import sys
import threading
import time
from typing import Optional

import numpy as np

from mempalace.backends._filters import matches_where_document, validate_where
from mempalace.backends._remote_common import jsonable_metadata
from mempalace.backends.base import (
    BackendClosedError,
    BackendError,
    BaseBackend,
    BaseCollection,
    CollectionNotInitializedError,
    DimensionMismatchError,
    EmbedderIdentity,
    GetResult,
    LexicalHit,
    LexicalResult,
    PalaceNotFoundError,
    PalaceRef,
    QueryResult,
    UnsupportedFilterError,
    _IncludeSpec,
    validate_write_batch,
)
from mempalace.fsio import atomic_write_json
from mempalace.stored_text import (
    FLAG,
    decode_record,
    decode_value,
    document_filter_candidate,
    encode_where,
    prepare_stored_write,
)
from mempalace.timeutil import recency_key, utc_now_iso

logger = logging.getLogger(__name__)

SERVER_ENV = "MEMPALACE_WORMDB_SERVER"  # path to the mempalace-wormdb binary
URL_ENV = "MEMPALACE_WORMDB_URL"  # host:port of a shared server
SYNC_ENV = "MEMPALACE_WORMDB_SYNC"  # "0": start managed servers with --no-sync
THREADS_ENV = "MEMPALACE_WORMDB_SCAN_THREADS"  # threads one large scan may use (1 = serial)
# A log size in MiB at which a running server folds its log, in place of its own rule.
WAL_MAX_ENV = "MEMPALACE_WORMDB_WAL_MAX_MB"

MARKER_FILENAME = "wormdb_domain.json"
DATA_DIRNAME = "wormdb-domain"
ENDPOINT_FILENAME = "endpoint.json"
MAX_ID_BYTES = 1024
BATCH_BYTES = 4 << 20  # WormWire frames are capped at 16 MiB
START_TIMEOUT = 60.0

_SAFE_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")
_U32 = struct.Struct("<I")
_U32BE = struct.Struct(">I")
_F32 = struct.Struct("<f")
_FRAME = struct.Struct(">BI")
_GET_HEAD = struct.Struct("<IBQI")
_RECENT_HEAD = struct.Struct("<IBBQII")
_QUERY_HEAD = struct.Struct("<II")
_OPEN_REPLY = struct.Struct("<IQ")
_U64 = struct.Struct("<Q")
_F32_LE = np.dtype("<f4")
_FLAG_BYTES = FLAG.encode("utf-8")
_COMPACT_JSON_ENCODE = json.JSONEncoder(
    ensure_ascii=False, allow_nan=False, separators=(",", ":")
).encode
_JSON_DECODE = json.JSONDecoder().decode
_UTF8_DECODE = codecs.utf_8_decode
_EXEC_PREFIX_CACHE: dict[tuple[str, int], bytes] = {}
_FLOAT_PACKERS: dict[int, object] = {}

CMD_EXEC = 0x09
RES_OK, RES_VALUE, RES_NULL, RES_ERR = 0x00, 0x01, 0x02, 0x03

INC_DOCS, INC_META, INC_EMB = 1, 2, 4
RECENT_FETCH_IDS = 2000  # ids per follow-up read when a newest-first reply only names its rows

_UNINDEXABLE = re.compile(r"[\x00\ud800-\udfff]")  # what stored_text.index_text blanks


class WormDBProcedureError(BackendError):
    """A procedure answered with an error the client has no typed error for."""


# ---------------------------------------------------------------------------
# WormWire
# ---------------------------------------------------------------------------


def _exec_prefix(name: str, argc: int) -> bytes:
    key = (name, argc)
    cached = _EXEC_PREFIX_CACHE.get(key)
    if cached is None:
        raw_name = name.encode()
        cached = _U32BE.pack(len(raw_name)) + raw_name + _U32BE.pack(argc)
        _EXEC_PREFIX_CACHE[key] = cached
    return cached


def _exec_frame(name: str, args) -> bytes:
    """Encode a complete WormWire CMD_EXEC frame in one pass (1 copy)."""
    prefix = _exec_prefix(name, len(args))
    parts = [b"", prefix]
    payload_len = len(prefix)
    pack = _U32BE.pack
    for arg in args:
        if isinstance(arg, str):
            arg = arg.encode()
        n = len(arg)
        parts.append(pack(n))
        parts.append(arg)
        payload_len += 4 + n
    parts[0] = _FRAME.pack(CMD_EXEC, payload_len)
    return b"".join(parts)


def _exec_payload(name: str, args) -> bytes:
    prefix = _exec_prefix(name, len(args))
    parts = [prefix]
    pack = _U32BE.pack
    for arg in args:
        if isinstance(arg, str):
            arg = arg.encode()
        parts.append(pack(len(arg)))
        parts.append(arg)
    return b"".join(parts)


def _addresses(host: str, port: int) -> list:
    """Where ``host:port`` is, as (family, address) pairs.

    An address written as numbers is not looked up: the first lookup a process
    makes costs several milliseconds on Windows, and the managed server is
    always at 127.0.0.1.
    """
    for family in (socket.AF_INET, socket.AF_INET6):
        try:
            socket.inet_pton(family, host)
        except (OSError, ValueError):
            continue
        return [(family, (host, port))]
    found = socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM)
    return [(family, address) for family, _, _, _, address in found]


def _connect(host: str, port: int, within: float) -> socket.socket:
    """A TCP connection to ``host:port``, or OSError if none is made in time.

    Not ``socket.create_connection(..., timeout=...)``: on Windows a connect
    on a socket that already has a timeout takes a timer tick, about 15 ms,
    one time in three, where a connect to this machine takes a quarter of a
    millisecond. So the connect is started without waiting and a selector
    waits for it. That also bounds a connect to a port nobody listens on,
    which Windows retries for about two seconds before refusing it.
    """
    failure: Optional[OSError] = None
    for family, address in _addresses(host, port):
        sock = socket.socket(family, socket.SOCK_STREAM)
        try:
            sock.setblocking(False)
            sock.connect_ex(address)
            with selectors.DefaultSelector() as waiter:
                waiter.register(sock, selectors.EVENT_WRITE)
                answered = waiter.select(within)
            code = sock.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR)
            if code:
                raise OSError(code, os.strerror(code))
            if not answered:
                raise TimeoutError(f"{host}:{port} did not answer within {within} s")
            return sock
        except OSError as exc:
            sock.close()
            failure = exc
    raise failure or OSError(f"no address for {host}:{port}")


class _Wire:
    """One WormWire connection with a persistent read buffer (1 recv per small reply)."""

    _RBUF_SIZE = 65536

    def __init__(
        self, host: str, port: int, timeout: float = 120.0, connect_within: Optional[float] = None
    ):
        self.sock = _connect(host, port, timeout if connect_within is None else connect_within)
        self.sock.settimeout(timeout)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock.sendall(b"WW")
        self._rbuf = bytearray(self._RBUF_SIZE)
        self._rview = memoryview(self._rbuf)
        self._rpos = 0
        self._rend = 0

    def request_raw(self, frame: bytes):
        self.sock.sendall(frame)
        return self._read_reply()

    def request(self, command: int, payload: bytes):
        self.sock.sendall(_FRAME.pack(command, len(payload)) + payload)
        return self._read_reply()

    def _read_reply(self):
        # Pull the 5-byte header + reply body together into the 64 KiB read buffer
        # so small replies complete in a single recv_into syscall.
        sock = self.sock
        rview = self._rview
        rpos = self._rpos
        rend = self._rend
        if rend - rpos < 5:
            if rpos > 0:
                rem = rend - rpos
                if rem > 0:
                    self._rbuf[:rem] = self._rbuf[rpos:rend]
                rpos = 0
                rend = rem
            while rend < 5:
                n = sock.recv_into(rview[rend:], self._RBUF_SIZE - rend)
                if n == 0:
                    raise ConnectionError("WormDB closed the connection")
                rend += n
        code, size = _FRAME.unpack_from(self._rbuf, rpos)
        rpos += 5
        if size == 0:
            if rpos == rend:
                rpos = rend = 0
            self._rpos, self._rend = rpos, rend
            return code, b""

        avail = rend - rpos
        if avail >= size:
            out = bytes(rview[rpos : rpos + size])
            rpos += size
            if rpos == rend:
                rpos = rend = 0
            self._rpos, self._rend = rpos, rend
            return code, out

        if size <= self._RBUF_SIZE:
            if rpos > 0:
                if avail > 0:
                    self._rbuf[:avail] = self._rbuf[rpos:rend]
                rpos = 0
                rend = avail
            while rend < size:
                n = sock.recv_into(rview[rend:], self._RBUF_SIZE - rend)
                if n == 0:
                    raise ConnectionError("WormDB closed the connection")
                rend += n
            out = bytes(rview[:size])
            rpos = size
            if rpos == rend:
                rpos = rend = 0
            self._rpos, self._rend = rpos, rend
            return code, out

        buf = bytearray(size)
        view = memoryview(buf)
        got = avail
        if got > 0:
            view[:got] = rview[rpos:rend]
        self._rpos = 0
        self._rend = 0
        while got < size:
            n = sock.recv_into(view[got:], size - got)
            if n == 0:
                raise ConnectionError("WormDB closed the connection")
            got += n
        return code, bytes(buf)

    def _read(self, size: int) -> bytes:
        if size == 0:
            return b""
        buf = bytearray(size)
        view = memoryview(buf)
        got = 0
        while got < size:
            n = self.sock.recv_into(view[got:], size - got)
            if n == 0:
                raise ConnectionError("WormDB closed the connection")
            got += n
        return bytes(buf)

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass


def _ping(host: str, port: int, connect_within: float = 0.25) -> Optional[str]:
    """The data directory the server at ``host:port`` reports, or None.

    The connect is given little time on purpose: on Windows a connect to a
    loopback port nobody listens on is retried for about two seconds before
    it is refused, and a port left in ``endpoint.json`` by a server that was
    killed is exactly that.
    """
    try:
        wire = _Wire(host, port, timeout=5.0, connect_within=connect_within)
    except OSError:
        return None
    try:
        code, payload = wire.request(CMD_EXEC, _exec_payload("mp_ping", ()))
    except (OSError, struct.error):
        return None
    finally:
        wire.close()
    if code != RES_VALUE or not payload.startswith(b"mempalace-domain "):
        return None
    return payload.decode("utf-8", "replace").partition("\n")[2]


def _alive(pid: Optional[int]) -> bool:
    """False only when it is certain that no process with this id is running."""
    if pid is None:
        return True
    if os.name == "nt":
        try:
            import _winapi

            handle = _winapi.OpenProcess(_winapi.SYNCHRONIZE, False, pid)
        except OSError as exc:
            return exc.winerror != 87  # no such process; any other refusal means it exists
        except (ImportError, AttributeError):
            return True
        try:
            # A process that has ended stays around for as long as anyone holds
            # a handle to it, and its handle is signalled.
            return _winapi.WaitForSingleObject(handle, 0) != _winapi.WAIT_OBJECT_0
        finally:
            _winapi.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True
    return True


def _same_dir(a: str, b: str) -> bool:
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def _append_only(path: str) -> int:
    """A descriptor for ``path`` whose every write lands at the end of the file.

    Two servers write to one log for a moment: the one that is leaving and the
    one started after it. On POSIX ``O_APPEND`` makes that safe. On Windows the
    C runtime's append mode only moves this process's own writes to the end; a
    child that inherits the handle writes where the handle stood when it was
    passed on, over whatever the other server has added since. A handle that is
    allowed to append and nothing else has no position to be stale.
    """
    if os.name == "nt":
        try:
            # Both are loaded already: subprocess is built on them.
            import _winapi
            import msvcrt

            file_append_data, share_all, open_always, attribute_normal = 0x0004, 0x0007, 4, 0x0080
            handle = _winapi.CreateFile(
                path, file_append_data, share_all, 0, open_always, attribute_normal, 0
            )
            return msvcrt.open_osfhandle(handle, os.O_APPEND)
        except (ImportError, AttributeError, OSError):
            pass  # an interpreter without them: the log may lose a line, nothing else
    return os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)


def _server_binary() -> str:
    path = os.environ.get(SERVER_ENV)
    if path:
        if not os.path.isfile(path):
            raise BackendError(f"mempalace-wormdb server binary not found at {path} ({SERVER_ENV})")
        return path
    exe = "mempalace-wormdb.exe" if os.name == "nt" else "mempalace-wormdb"
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = (
        os.path.join(here, "mempalace_wormdb_bin", exe),
        os.path.join(here, "zig-out", "bin", exe),
    )
    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate
    raise BackendError(
        f"mempalace-wormdb server binary not found (checked {', '.join(candidates)}); "
        f"install a platform wheel of mempalace-wormdb, build it with "
        f"`zig build -Doptimize=ReleaseFast`, or set {SERVER_ENV}"
    )


class _Link:
    """Everything this process knows about one server: where it is, the child
    process if this process started it, and the connections to it.

    A request takes a connection nobody is using, or opens one, and puts it
    back when the reply is read, so threads share connections instead of
    owning one each. That matters to a server that gives every request a
    thread of its own, as MemPalace's hub does: a connection per thread would
    stay open after its thread ended, and each open connection holds one of
    the server's workers until the server drops it as idle.
    """

    # Connections kept open between requests. More threads than this can talk
    # to the server at once: the connections beyond it are closed when their
    # request is done.
    MAX_IDLE = 8

    def __init__(self, data_dir: Optional[str], host: str = "127.0.0.1", port: int = 0):
        self.data_dir = data_dir
        self.host = host
        self.port = port
        self.proc: Optional[subprocess.Popen] = None
        self.closed = False
        # Idle connections, most recently used last. A deque's append and pop
        # are atomic, so taking and giving back need no lock.
        self._idle: collections.deque = collections.deque()
        if data_dir is not None:
            self._attach()

    # -- managed server ----------------------------------------------------

    def _attach(self) -> None:
        """Find the server that owns ``data_dir``, starting it if there is none.

        A server announces itself: it prints ``ready <port>`` to the process
        that started it and writes ``endpoint.json`` for everyone else, both
        the moment it is listening. Nothing here polls a port.
        """
        os.makedirs(self.data_dir, exist_ok=True)
        endpoint = os.path.join(self.data_dir, ENDPOINT_FILENAME)
        deadline = time.monotonic() + START_TIMEOUT
        child, spawned_at = None, 0.0
        while True:
            published, owner = self._published(endpoint)
            # A server that was killed leaves its address behind. Asking a port
            # nobody listens on takes a quarter of a second on Windows; seeing
            # that the process is gone takes nothing, and the server started
            # below removes the file. Should that server find the directory
            # taken after all, the address is asked like any other.
            worth_asking = child is not None or _alive(owner)
            if published and worth_asking:
                if _same_dir(_ping(self.host, published) or "", self.data_dir):
                    self.port = published
                    return
            if child is None or time.monotonic() - spawned_at > 0.2:
                # Nobody serves this directory, as far as endpoint.json says.
                spawned_at = time.monotonic()
                child = self._spawn()
                port = self._announced_port(child, deadline)
                if port:
                    self.port, self.proc = port, child
                    return
                # It exited: another process's server holds the directory's
                # lock (exit status 3) and publishes its port as it comes up.
            if time.monotonic() > deadline:
                raise BackendError(f"mempalace-wormdb did not come up for {self.data_dir}")
            time.sleep(0.002)

    @staticmethod
    def _announced_port(child: subprocess.Popen, deadline: float) -> Optional[int]:
        """The port ``child`` says it listens on, or None if it exited instead."""
        said: list = []

        def listen() -> None:
            try:
                said.append(child.stdout.readline())
            except (OSError, ValueError):
                said.append(b"")

        # A pipe cannot be read with a timeout on Windows, so a thread reads it.
        reader = threading.Thread(target=listen, daemon=True)
        reader.start()
        reader.join(max(0.0, deadline - time.monotonic()))
        words = (said[0] if said else b"").split()
        if len(words) == 2 and words[0] == b"ready" and words[1].isdigit():
            child.stdout.close()  # the server writes nothing else there
            return int(words[1])
        if not said:
            child.kill()  # still loading at the deadline
        child.wait()
        child.stdout.close()
        return None

    @staticmethod
    def _published(endpoint: str) -> tuple:
        """``(port, pid)`` from ``endpoint.json``; either is None when it is not there."""
        try:
            with open(endpoint, encoding="utf-8") as fh:
                said = json.load(fh)
            port = int(said["port"])
        except (OSError, ValueError, KeyError, TypeError):
            return None, None
        pid = said.get("pid")
        return port, pid if isinstance(pid, int) and pid > 0 else None

    def _spawn(self) -> subprocess.Popen:
        # Port 0: the system picks one that is free, and the server announces it.
        args = [_server_binary(), "--port", "0", "--data", self.data_dir]
        if os.environ.get(SYNC_ENV) == "0":
            args.append("--no-sync")
        if os.environ.get(THREADS_ENV, "").isdigit():
            args += ["--scan-threads", os.environ[THREADS_ENV]]
        if os.environ.get(WAL_MAX_ENV, "").isdigit():
            args += ["--wal-max-mb", os.environ[WAL_MAX_ENV]]
        log = _append_only(os.path.join(self.data_dir, "server.log"))
        try:
            return subprocess.Popen(
                args,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=log,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        finally:
            os.close(log)

    # -- requests ----------------------------------------------------------

    def _take(self) -> _Wire:
        try:
            return self._idle.pop()
        except IndexError:
            return _Wire(self.host, self.port)

    def _give(self, wire: _Wire) -> None:
        if self.closed or len(self._idle) >= self.MAX_IDLE:
            wire.close()
            return
        self._idle.append(wire)
        if self.closed:  # closed since the check: nobody will take it
            self._drop_idle()

    def _drop_idle(self) -> None:
        while True:
            try:
                self._idle.pop().close()
            except IndexError:
                return

    def request_raw(self, frame: bytes):
        if self.closed:
            raise BackendClosedError("WormWireBackend has been closed")
        wire = None
        try:
            wire = self._take()
            reply = wire.request_raw(frame)
        except (OSError, struct.error):
            # The server went away (its owner closed it, or it was restarted),
            # or it dropped this connection for sitting idle. The other idle
            # connections are no younger, so they go too. Find the server or
            # start it again and retry once on a new connection; every
            # procedure but an `add` that already landed is safe to repeat.
            if wire is not None:
                wire.close()
            self._drop_idle()
            if self.data_dir is not None:
                self._attach()
            wire = _Wire(self.host, self.port)
            try:
                reply = wire.request_raw(frame)
            except BaseException:
                wire.close()
                raise
        except BaseException:
            # Stopped part-way through a reply: the connection cannot be used again.
            if wire is not None:
                wire.close()
            raise
        self._give(wire)
        return reply

    def request(self, command: int, payload: bytes):
        return self.request_raw(_FRAME.pack(command, len(payload)) + payload)

    def exec(self, name: str, *args) -> Optional[bytes]:
        code, payload = self.request_raw(_exec_frame(name, args))
        if code == RES_VALUE:
            return payload
        if code in (RES_OK, RES_NULL):
            return None
        raise _typed_error(name, payload.decode("utf-8", "replace"))

    def exec_frame(self, name: str, frame: bytes) -> Optional[bytes]:
        code, payload = self.request_raw(frame)
        if code == RES_VALUE:
            return payload
        if code in (RES_OK, RES_NULL):
            return None
        raise _typed_error(name, payload.decode("utf-8", "replace"))

    def close(self) -> None:
        """Let go of the server; if this process started it, tell it to stop.

        Stopping is the server's own work (``mp_retire``): it stops announcing
        itself, folds a long WAL into the snapshot so the next start has
        nothing to replay, and exits. None of that is waited for here. With
        the patched engine every reply to a write came after its fsync, so
        nothing depends on it, and a server started meanwhile waits for the
        old one to let go of the data directory.

        An engine without the durability barrier answers that it is not
        leaving by itself: it has taken its snapshot before answering, which
        is the one barrier that engine has, and is stopped from here.
        """
        if self.closed:
            return
        proc = self.proc
        leaving = False
        if proc is not None and proc.poll() is None:
            try:
                leaving = self.exec("mp_retire") == b"\x01"
            except (OSError, BackendError, struct.error) as exc:
                logger.warning("wormdb server did not take the request to stop: %s", exc)
        self.closed = True
        # A request another thread is in the middle of finishes, and its
        # connection is closed when it comes back.
        self._drop_idle()
        if proc is None or proc.poll() is not None:
            return
        if leaving:
            # It exits when it is done. Collect its exit status when it does,
            # so no finished process is left waiting for this one to ask.
            threading.Thread(target=proc.wait, daemon=True).start()
            return
        try:
            os.remove(os.path.join(self.data_dir, ENDPOINT_FILENAME))
        except OSError:
            pass
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def _typed_error(procedure: str, message: str) -> Exception:
    code = message.partition(":")[0].strip()
    if code == "not_found":
        return CollectionNotInitializedError("collection does not exist in WormDB")
    if code == "dimension_mismatch":
        return DimensionMismatchError(f"wormdb: {message}")
    if code == "unsupported_filter":
        return UnsupportedFilterError(f"wormdb: {message}")
    if code in ("duplicate_id", "invalid_id", "bad_metadata", "bad_request"):
        return ValueError(f"wormdb {procedure}: {message}")
    return WormDBProcedureError(f"wormdb {procedure}: {message}")


# ---------------------------------------------------------------------------
# Packing
# ---------------------------------------------------------------------------


def _blob_list(items) -> bytes:
    parts = [_U32.pack(len(items))]
    for item in items:
        parts.append(_U32.pack(len(item)))
        parts.append(item)
    return b"".join(parts)


def _id_bytes(doc_id: str) -> bytes:
    raw = doc_id.encode("utf-8")
    if not 0 < len(raw) <= MAX_ID_BYTES:
        raise ValueError(f"wormdb ids must be 1-{MAX_ID_BYTES} bytes of UTF-8")
    return raw


def _known_ids(ids) -> list:
    """Ids as bytes for a lookup; one that cannot be stored cannot be found."""
    out = []
    for doc_id in ids:
        raw = doc_id.encode("utf-8") if isinstance(doc_id, str) else b""
        if 0 < len(raw) <= MAX_ID_BYTES:
            out.append(raw)
    return out


def _filter_json(where) -> str:
    if not where:
        return ""
    return json.dumps(encode_where(where), ensure_ascii=False, separators=(",", ":"))


def _metadata_json(meta) -> bytes:
    """Metadata as compact JSON. Plain metadata (string keys, JSON values) is
    serialized in one pass; anything else takes the shared per-key coercion."""
    if not meta:
        return b"{}"
    if all(type(key) is str for key in meta):
        try:
            return _COMPACT_JSON_ENCODE(meta).encode("utf-8")
        except (TypeError, ValueError):
            pass
    return _COMPACT_JSON_ENCODE(jsonable_metadata(meta)).encode("utf-8")


def _pack_vectors(embeddings, what: str):
    """Return ``(nrows, dim, raw_f32_le_bytes_or_mv)`` for a 2-D embedding matrix.

    Fast-paths Python ``list[list[float]]`` via a cached ``struct.Struct('<{dim}f')``
    packer (~3x faster than ``np.asarray`` on nested lists), falling back cleanly
    to ``_matrix`` for NumPy arrays, non-list sequences, or validation errors.
    """
    if isinstance(embeddings, list) and embeddings and type(embeddings[0]) is list:
        dim = len(embeddings[0])
        if dim > 0:
            packer = _FLOAT_PACKERS.get(dim)
            if packer is None:
                packer = struct.Struct(f"<{dim}f").pack
                _FLOAT_PACKERS[dim] = packer
            try:
                if len(embeddings) == 1:
                    return 1, dim, packer(*embeddings[0])
                return len(embeddings), dim, b"".join(packer(*row) for row in embeddings)
            except (struct.error, TypeError):
                pass
    matrix = np.ascontiguousarray(_matrix(embeddings, what), dtype=_F32_LE)
    return matrix.shape[0], matrix.shape[1], memoryview(matrix).cast("B")


def _matrix(embeddings, what: str) -> np.ndarray:
    if isinstance(embeddings, np.ndarray) and embeddings.dtype == _F32_LE:
        matrix = embeddings
    else:
        try:
            matrix = np.asarray(embeddings, dtype=_F32_LE)
        except (ValueError, TypeError) as exc:
            raise DimensionMismatchError(f"wormdb {what} mixes embedding dimensions") from exc
    if matrix.ndim != 2 or matrix.shape[1] == 0:
        raise DimensionMismatchError(f"wormdb {what} must be non-empty vectors of one dimension")
    return matrix


class _Rows:
    """Columns parsed out of an ``mp_get`` / ``mp_query`` reply."""

    __slots__ = ("ids", "raw_metas", "docs", "embeddings", "distances", "may_have_escaped")

    def __init__(self):
        self.ids: list = []
        self.raw_metas: list = []
        self.docs: list = []
        self.embeddings: list = []
        self.distances: list = []
        self.may_have_escaped: bool = False

    def parse(
        self,
        buf: bytes,
        pos: int,
        count: int,
        flags: int,
        dim: int,
        scored: bool,
        *,
        need_ids: bool = True,
        check_escaped: bool = True,
    ) -> int:
        unpack = _U32.unpack_from
        want_meta, want_docs, want_emb = flags & INC_META, flags & INC_DOCS, flags & INC_EMB
        if want_meta and check_escaped and not self.may_have_escaped:
            if _FLAG_BYTES in buf or b"\\u" in buf:
                self.may_have_escaped = True
        if want_meta and not want_docs and not want_emb and not scored and not need_ids:
            # Fast path for get_all_metadata: skip ID decoding and use zero-copy slices.
            view = memoryview(buf)
            append_meta = self.raw_metas.append
            empty_obj = b"{}"
            for _ in range(count):
                (id_size,) = unpack(buf, pos)
                pos += 4 + id_size
                (size,) = unpack(buf, pos)
                pos += 4
                if size:
                    append_meta(view[pos : pos + size])
                    pos += size
                else:
                    append_meta(empty_obj)
            return pos
        view = memoryview(buf) if want_meta else None
        unpack_f32 = _F32.unpack_from
        empty_obj = b"{}"
        ids_append = self.ids.append
        meta_append = self.raw_metas.append
        docs_append = self.docs.append
        emb_append = self.embeddings.append
        dist_append = self.distances.append
        emb_stride = 4 * dim
        for _ in range(count):
            (size,) = unpack(buf, pos)
            pos += 4
            if need_ids:
                ids_append(buf[pos : pos + size].decode("utf-8"))
            pos += size
            if scored:
                dist_append(unpack_f32(buf, pos)[0])
                pos += 4
            if want_meta:
                (size,) = unpack(buf, pos)
                pos += 4
                if size:
                    meta_append(view[pos : pos + size])
                    pos += size
                else:
                    meta_append(empty_obj)
            if want_docs:
                (size,) = unpack(buf, pos)
                pos += 4
                docs_append(buf[pos : pos + size].decode("utf-8"))
                pos += size
            if want_emb:
                emb_append(np.frombuffer(buf, dtype=_F32_LE, count=dim, offset=pos))
                pos += emb_stride
        return pos

    def metadatas(self) -> list:
        """Stored metadata, parsed in one pass."""
        if not self.raw_metas:
            return []
        return json.loads(b"[" + b",".join(self.raw_metas) + b"]")


def _decode(docs: list, metas: list) -> bool:
    """Undo stored-text escaping in place. True if any record was escaped."""
    escaped = False
    for i, meta in enumerate(metas):
        if FLAG in meta:
            escaped = escaped or bool(meta[FLAG])
            document, metas[i] = decode_record(docs[i] if docs else None, meta)
            if docs:
                docs[i] = document
    return escaped


# ---------------------------------------------------------------------------
# Collection
# ---------------------------------------------------------------------------


class WormWireCollection(BaseCollection):
    def __init__(self, backend, link: _Link, palace_path: str, collection_name: str, ns: str):
        self._backend = backend
        self._link = link
        self._palace_path = palace_path
        self._name = collection_name
        self._ns = ns
        ns_bytes = ns.encode("utf-8")
        self._ns_arg = _U32BE.pack(len(ns_bytes)) + ns_bytes
        self._count_frame = _exec_frame("mp_count", (ns_bytes,))

    def _exec(self, procedure: str, *args) -> Optional[bytes]:
        if self._backend._closed or self._link.closed:
            raise BackendClosedError("WormWireBackend has been closed")
        return self._link.exec(procedure, self._ns, *args)

    # -- writes ------------------------------------------------------------

    def _write(self, documents, ids, metadatas, embeddings, *, mode: str) -> None:
        validate_write_batch(
            ids,
            unique_ids=mode == "add",
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings,
        )
        if embeddings is None:
            raise ValueError("wormdb requires explicit embeddings")
        documents, ids, metadatas = prepare_stored_write(
            documents, ids, metadatas or [{} for _ in ids]
        )
        if not ids:
            self._exec("mp_count")  # still report a closed backend / missing collection
            return
        _, dim, vec_raw = _pack_vectors(embeddings, "batch")
        vec_stride = dim * 4
        vec_mv = memoryview(vec_raw)
        pack = _U32.pack
        mode_bytes = mode.encode("ascii")
        mode_arg = _U32BE.pack(len(mode_bytes)) + mode_bytes
        exec_head = _exec_prefix("mp_upsert", 3) + self._ns_arg + mode_arg
        # Reserve 3 leading slots: [wire_hdr, exec_head, batch_len_hdr, count_dim_hdr, ...]
        chunks: list = [b"", exec_head, b"", b""]
        nrows, size = 0, 0
        for i, doc_id in enumerate(ids):
            raw_id = _id_bytes(doc_id)
            meta = _metadata_json(metadatas[i])
            document = (documents[i] or "").encode("utf-8")
            row_len = 12 + len(raw_id) + len(meta) + len(document) + vec_stride
            if nrows and size + row_len > BATCH_BYTES:
                self._send_upsert_chunks(chunks, nrows, dim, size, len(exec_head))
                chunks = [b"", exec_head, b"", b""]
                nrows, size = 0, 0
            v_off = i * vec_stride
            chunks.extend(
                (
                    pack(len(raw_id)),
                    raw_id,
                    pack(len(meta)),
                    meta,
                    pack(len(document)),
                    document,
                    vec_mv[v_off : v_off + vec_stride],
                )
            )
            nrows += 1
            size += row_len
        self._send_upsert_chunks(chunks, nrows, dim, size, len(exec_head))

    def _send_upsert_chunks(
        self, chunks: list, nrows: int, dim: int, rows_bytes: int, head_len: int
    ) -> None:
        if self._backend._closed or self._link.closed:
            raise BackendClosedError("WormWireBackend has been closed")
        batch_len = 8 + rows_bytes
        chunks[0] = _FRAME.pack(CMD_EXEC, head_len + 4 + batch_len)
        chunks[2] = _U32BE.pack(batch_len)
        chunks[3] = _QUERY_HEAD.pack(nrows, dim)
        self._link.exec_frame("mp_upsert", b"".join(chunks))

    def add(self, *, documents, ids, metadatas=None, embeddings=None) -> None:
        self._write(documents, ids, metadatas, embeddings, mode="add")

    def upsert(self, *, documents, ids, metadatas=None, embeddings=None) -> None:
        self._write(documents, ids, metadatas, embeddings, mode="upsert")

    def update(self, *, ids, documents=None, metadatas=None, embeddings=None) -> None:
        """Merge metadata and replace documents / embeddings of existing ids.

        One ``mp_update`` round trip: the server reads each stored record,
        merges the metadata key by key, and writes the result under the
        collection's write lock, so no other writer can slip in between the
        read and the write. Ids that do not exist are skipped. A batch larger
        than ``BATCH_BYTES`` is sent in several calls, each applied whole.
        """
        if documents is None and metadatas is None and embeddings is None:
            raise ValueError("update requires at least one of documents, metadatas, embeddings")
        validate_write_batch(ids, documents=documents, metadatas=metadatas, embeddings=embeddings)
        # Escaping a document flags its record, so this can add metadata to a
        # batch that carried none.
        documents, ids, metadatas = prepare_stored_write(documents, ids, metadatas)
        matrix = _matrix(embeddings, "batch") if embeddings is not None and len(ids) else None
        parts = (
            (INC_META if metadatas is not None else 0)
            | (INC_DOCS if documents is not None else 0)
            | (INC_EMB if matrix is not None else 0)
        )
        dim = matrix.shape[1] if matrix is not None else 0
        pack = _U32.pack
        rows, size = [], 0
        for i, doc_id in enumerate(ids):
            raw_id = doc_id.encode("utf-8")
            if len(raw_id) > MAX_ID_BYTES:
                continue  # cannot have been stored, so there is nothing to update
            chunks = [pack(len(raw_id)), raw_id]
            if metadatas is not None:
                meta = _metadata_json(metadatas[i] or {})
                chunks += (pack(len(meta)), meta)
            if documents is not None:
                document = (documents[i] or "").encode("utf-8")
                chunks += (pack(len(document)), document)
            if matrix is not None:
                chunks.append(matrix[i].tobytes())
            row = b"".join(chunks)
            if rows and size + len(row) > BATCH_BYTES:
                self._send_update(parts, dim, rows)
                rows, size = [], 0
            rows.append(row)
            size += len(row)
        if rows:
            self._send_update(parts, dim, rows)
        else:
            self._exec("mp_count")  # still report a closed backend / missing collection

    def _send_update(self, parts: int, dim: int, rows: list) -> None:
        self._exec("mp_update", str(parts), b"".join([_U32.pack(len(rows)), _U32.pack(dim), *rows]))

    def delete(self, *, ids=None, where=None) -> None:
        validate_where(where)
        if ids is None and not where:
            raise ValueError("delete requires ids or where")
        if ids is not None:
            known = _known_ids(ids)
            if not known:
                self._exec("mp_count")
                return
            self._exec("mp_delete", _filter_json(where), _blob_list(known))
        else:
            self._exec("mp_delete", _filter_json(where))

    # -- reads -------------------------------------------------------------

    def count(self) -> int:
        if self._backend._closed or self._link.closed:
            raise BackendClosedError("WormWireBackend has been closed")
        return _U64.unpack(self._link.exec_frame("mp_count", self._count_frame))[0]

    def _fetch(
        self,
        flags: int,
        *,
        ids=None,
        where=None,
        pushed_doc=None,
        limit=None,
        offset=0,
        need_ids: bool = True,
    ):
        """Run ``mp_get``, following pages. Returns ``(_Rows, dim)``."""
        rows = _Rows()
        ids_blob = _blob_list(_known_ids(ids)) if ids is not None else b""
        if ids is not None and len(ids_blob) == 4:
            return rows, 0
        where_json = _filter_json(where)
        doc_json = json.dumps(pushed_doc, ensure_ascii=False) if pushed_doc else ""
        remaining = -1 if limit is None else max(0, int(limit))
        cursor, skip, dim = 0, max(0, int(offset or 0)), 0
        while True:
            reply = self._exec(
                "mp_get",
                str(flags),
                str(remaining),
                str(skip),
                str(cursor),
                where_json,
                doc_json,
                ids_blob,
            )
            count, more, cursor, dim = _GET_HEAD.unpack_from(reply, 0)
            rows.parse(reply, _GET_HEAD.size, count, flags, dim, scored=False, need_ids=need_ids)
            if not more:
                return rows, dim
            skip = 0
            if remaining >= 0:
                remaining -= count

    def get(
        self, *, ids=None, where=None, where_document=None, limit=None, offset=None, include=None
    ) -> GetResult:
        validate_where(where)
        validate_where(where_document)
        spec = _IncludeSpec.resolve(include, default_distances=False)
        flags = INC_EMB if spec.embeddings else 0
        if spec.metadatas or spec.documents or where_document:
            flags |= INC_META  # a document is decoded by its record's flag
        if spec.documents:
            flags |= INC_DOCS

        if not where_document:
            rows, _ = self._fetch(flags, ids=ids, where=where, limit=limit, offset=offset)
            return self._get_result(rows, spec)

        pushed = document_filter_candidate(where_document)
        if pushed == where_document and not offset:
            rows, _ = self._fetch(flags, ids=ids, where=where, pushed_doc=pushed, limit=limit)
            docs, metas = rows.docs, rows.metadatas()
            if not _decode(docs, metas):
                return self._get_result(rows, spec, metas)
        # An escaped record is stored in a different shape than it reads, so
        # the server's substring match is only a pre-filter for it: check the
        # decoded text here, then page.
        rows, _ = self._fetch(flags | INC_DOCS, ids=ids, where=where, pushed_doc=pushed)
        docs, metas = rows.docs, rows.metadatas()
        _decode(docs, metas)
        keep = [i for i, doc in enumerate(docs) if matches_where_document(doc, where_document)]
        keep = keep[offset or 0 :]
        if limit is not None:
            keep = keep[: max(0, int(limit))]
        return GetResult(
            ids=[rows.ids[i] for i in keep],
            documents=[docs[i] for i in keep] if spec.documents else [],
            metadatas=[metas[i] for i in keep] if spec.metadatas else [],
            embeddings=[rows.embeddings[i].astype(float).tolist() for i in keep]
            if spec.embeddings
            else None,
        )

    @staticmethod
    def _get_result(rows: _Rows, spec: _IncludeSpec, metas: Optional[list] = None) -> GetResult:
        if metas is None:
            metas = rows.metadatas()
            if rows.may_have_escaped:
                _decode(rows.docs, metas)
        return GetResult(
            ids=rows.ids,
            documents=rows.docs if spec.documents else [],
            metadatas=metas if spec.metadatas else [],
            embeddings=[vector.astype(float).tolist() for vector in rows.embeddings]
            if spec.embeddings
            else None,
        )

    def get_all_metadata(self, where=None) -> list:
        validate_where(where)
        if getattr(self, "_has_meta_array", True):
            where_json = _filter_json(where)
            cursor = 0
            metas: list = []
            try:
                while True:
                    reply = self._exec("mp_meta_array", str(cursor), where_json)
                    _, more, cursor, _ = _GET_HEAD.unpack_from(reply, 0)
                    chunk = _JSON_DECODE(_UTF8_DECODE(memoryview(reply)[_GET_HEAD.size :])[0])
                    if _FLAG_BYTES in reply or b"\\u" in reply:
                        _decode([], chunk)
                    if not metas:
                        metas = chunk
                    else:
                        metas.extend(chunk)
                    if not more:
                        return metas
            except WormDBProcedureError as exc:
                if "unknown" in str(exc).lower() or "not found" in str(exc).lower():
                    self._has_meta_array = False
                else:
                    raise
        rows, _ = self._fetch(INC_META, where=where, need_ids=False)
        metas = rows.metadatas()
        if rows.may_have_escaped:
            _decode([], metas)
        return metas

    def get_all_rows(self, where=None, include=None) -> GetResult:
        return self.get(where=where, include=list(include) if include else ["metadatas"])

    def get_recent(
        self, *, limit, where=None, order_field: str = "filed_at", include=None
    ) -> GetResult:
        """The newest ``limit`` records by ``order_field``, exact at any size.

        The server keeps what every distinct metadata string says about time,
        so the read is one pass over a column, with ``where`` applied in the
        same pass (every filter this backend accepts is evaluated there; none
        is checked record by record here, so nothing bounds the walk).

        A timestamp with a UTC offset has an exact instant. When every row that
        could be among the newest has one, which is what MemPalace writes
        today, the server returns the answer already ordered. A timestamp
        without an offset is local time in *this* process's zone, and Python's
        parser decides what else is a timestamp, so otherwise the server
        returns the rows that could still make the cut (a row is left out only
        when at least ``limit`` rows are certainly newer) and the ordering is
        finished here with the same ``recency_key`` every backend must match.

        One bound: an already-ordered reply names at most about 15 MiB of ids.
        Past that (a ``limit`` in the hundreds of thousands) this falls back
        to the scan-and-sort default, which is approximate above ``limit``.
        """
        validate_where(where)
        limit = int(limit)
        if limit <= 0:
            return GetResult.empty()
        spec = _IncludeSpec.resolve(include, default_distances=False)
        flags = 0
        if spec.metadatas or spec.documents:
            flags |= INC_META  # a document is decoded by its record's flag
        if spec.documents:
            flags |= INC_DOCS
        where_json = _filter_json(where)

        rows, order, ids, values, cursor = _Rows(), None, [], [], 0
        while order is None:
            try:
                reply = self._exec(
                    "mp_recent", str(flags), str(limit), where_json, order_field, str(cursor)
                )
            except WormDBProcedureError as exc:
                if "response_too_large" not in str(exc):
                    raise
                return super().get_recent(
                    limit=limit, where=where, order_field=order_field, include=include
                )
            count, ranked, more, cursor, dim, whole = _RECENT_HEAD.unpack_from(reply, 0)
            pos = _RECENT_HEAD.size
            if ranked:
                named = _Rows()
                pos = rows.parse(reply, pos, whole, flags, dim, scored=False)
                named.parse(reply, pos, count - whole, 0, dim, scored=False)
                order = named.ids
                break
            for _ in range(count):
                (size,) = _U32.unpack_from(reply, pos)
                pos += 4
                ids.append(reply[pos : pos + size].decode("utf-8"))
                pos += size
                (size,) = _U32.unpack_from(reply, pos)
                pos += 4
                values.append(decode_value(reply[pos : pos + size].decode("utf-8")))
                pos += size
            if not more:
                # Candidates arrive in storage order, which a stable sort keeps
                # for ties, exactly as the reference ordering does.
                newest = sorted(range(len(ids)), key=lambda i: recency_key(values[i]), reverse=True)
                order = [ids[i] for i in newest[:limit]]

        if flags:
            for start in range(0, len(order), RECENT_FETCH_IDS):
                fetched, _ = self._fetch(flags, ids=order[start : start + RECENT_FETCH_IDS])
                rows.ids += fetched.ids
                rows.raw_metas += fetched.raw_metas
                rows.docs += fetched.docs
        else:
            rows.ids += order
        metas = rows.metadatas()
        _decode(rows.docs, metas)
        return GetResult(
            ids=rows.ids,
            documents=rows.docs if spec.documents else [],
            metadatas=metas if spec.metadatas else [],
            embeddings=None,
        )

    def lexical_search(self, *, query: str, n_results: int = 10, where=None) -> LexicalResult:
        """BM25 over the stored documents, scored inside the server.

        Tokens and formula are ``mempalace.lexical``'s; the statistics are the
        whole collection's, and ``where`` only narrows which records may come
        back. The server builds its word index from the stored documents the
        first time a collection is searched after a start (a few seconds per
        100k drawers) and keeps it current on every write after that.
        """
        validate_where(where)
        flags = INC_META | INC_DOCS
        reply = self._exec(
            "mp_lexical",
            str(flags),
            str(max(0, int(n_results))),
            _filter_json(where),
            _UNINDEXABLE.sub(" ", query or ""),
        )
        count, dim = _QUERY_HEAD.unpack_from(reply, 0)
        rows = _Rows()
        rows.parse(reply, _QUERY_HEAD.size, count, flags, dim, scored=True)
        metas = rows.metadatas()
        if rows.may_have_escaped:
            _decode(rows.docs, metas)
        return LexicalResult(
            hits=[
                LexicalHit(id=doc_id, document=document, metadata=meta, score=float(score))
                for doc_id, document, meta, score in zip(rows.ids, rows.docs, metas, rows.distances)
            ]
        )

    def facet_counts(self, field: str, where=None, limit: int = 1000) -> dict:
        validate_where(where)
        reply = self._exec("mp_facets", field, _filter_json(where), str(max(0, int(limit))))
        (count,) = _U32.unpack_from(reply, 0)
        pos, out = 4, {}
        for _ in range(count):
            (size,) = _U32.unpack_from(reply, pos)
            pos += 4
            value = str(decode_value(reply[pos : pos + size].decode("utf-8")))
            pos += size
            out[value] = out.get(value, 0) + _U64.unpack_from(reply, pos)[0]
            pos += 8
        return out

    def query(
        self,
        *,
        query_texts=None,
        query_embeddings=None,
        n_results=10,
        where=None,
        where_document=None,
        include=None,
    ) -> QueryResult:
        if query_embeddings is None:
            raise ValueError(
                "wormdb requires query_embeddings; open the collection through "
                "mempalace.palace.get_collection"
            )
        if not len(query_embeddings):
            raise ValueError("query input must be a non-empty list")
        validate_where(where)
        validate_where(where_document)
        spec = _IncludeSpec.resolve(include, default_distances=True)
        q_count, q_dim, q_raw = _pack_vectors(query_embeddings, "query")
        n_results = max(0, int(n_results))

        flags = INC_EMB if spec.embeddings else 0
        if spec.metadatas or spec.documents or where_document:
            flags |= INC_META
        if spec.documents:
            flags |= INC_DOCS
        pushed = document_filter_candidate(where_document) if where_document else None
        q_bytes = q_raw if type(q_raw) is bytes else bytes(q_raw)
        reply = self._exec(
            "mp_query",
            str(flags),
            str(n_results),
            _filter_json(where),
            json.dumps(pushed, ensure_ascii=False) if pushed else "",
            _QUERY_HEAD.pack(q_count, q_dim) + q_bytes,
        )
        nq, dim = _QUERY_HEAD.unpack_from(reply, 0)
        pos = _QUERY_HEAD.size
        reply_may_escape = bool((flags & INC_META) and (_FLAG_BYTES in reply or b"\\u" in reply))
        results, exact = [], not where_document or pushed == where_document
        if nq == 1:
            (count,) = _U32.unpack_from(reply, pos)
            rows = _Rows()
            pos = rows.parse(reply, pos + 4, count, flags, dim, scored=True, check_escaped=False)
            metas = rows.metadatas()
            if reply_may_escape and _decode(rows.docs, metas) and where_document:
                exact = False
            results.append((rows, metas))
        else:
            parsed_rows = []
            counts = []
            all_raw_metas: list = []
            for _ in range(nq):
                (count,) = _U32.unpack_from(reply, pos)
                rows = _Rows()
                pos = rows.parse(
                    reply, pos + 4, count, flags, dim, scored=True, check_escaped=False
                )
                parsed_rows.append(rows)
                counts.append(len(rows.raw_metas))
                if rows.raw_metas:
                    all_raw_metas.extend(rows.raw_metas)
            all_metas = (
                _JSON_DECODE(_UTF8_DECODE(b"[" + b",".join(all_raw_metas) + b"]")[0])
                if all_raw_metas
                else []
            )
            off = 0
            for rows, mcount in zip(parsed_rows, counts):
                metas = all_metas[off : off + mcount]
                off += mcount
                if reply_may_escape and _decode(rows.docs, metas) and where_document:
                    exact = False
                results.append((rows, metas))
        if not exact:
            results = self._query_decoded(
                _matrix(query_embeddings, "query"), n_results, where, where_document, pushed, flags
            )

        return QueryResult(
            ids=[rows.ids for rows, _ in results],
            documents=[rows.docs if spec.documents else [] for rows, _ in results],
            metadatas=[metas if spec.metadatas else [] for _, metas in results],
            distances=[rows.distances if spec.distances else [] for rows, _ in results],
            embeddings=[
                [vector.astype(float).tolist() for vector in rows.embeddings] for rows, _ in results
            ]
            if spec.embeddings
            else None,
        )

    def _query_decoded(self, queries, n_results, where, where_document, pushed, flags) -> list:
        """Rank in the client, over candidates whose decoded text really matches.

        Only reached when a ``where_document`` candidate is stored escaped (or
        the filter text itself needs escaping): the server's match on stored
        bytes cannot decide those, and a wrong candidate would take a real
        hit's place in the top k.
        """
        rows, _ = self._fetch(INC_META | INC_DOCS | INC_EMB, where=where, pushed_doc=pushed)
        docs, metas = rows.docs, rows.metadatas()
        _decode(docs, metas)
        keep = [i for i, doc in enumerate(docs) if matches_where_document(doc, where_document)]
        out = []
        for query in queries:
            picked = _Rows()
            kept_metas: list = []
            if keep and n_results:
                matrix = np.stack([rows.embeddings[i] for i in keep]).astype(np.float64)
                norms = np.linalg.norm(matrix, axis=1) * float(np.linalg.norm(query))
                dots = matrix @ query.astype(np.float64)
                sims = np.divide(dots, norms, out=np.zeros_like(dots), where=norms > 0)
                distances = np.clip(1.0 - sims, 0.0, 2.0)
                for j in np.lexsort((np.arange(len(keep)), distances))[:n_results]:
                    i = keep[int(j)]
                    picked.ids.append(rows.ids[i])
                    picked.distances.append(float(distances[j]))
                    if flags & INC_DOCS:
                        picked.docs.append(docs[i])
                    if flags & INC_EMB:
                        picked.embeddings.append(rows.embeddings[i])
                    kept_metas.append(metas[i])
            out.append((picked, kept_metas))
        return out

    # -- identity / maintenance -------------------------------------------

    def get_stored_embedder_identity(self):
        raw = self._exec("mp_identity")
        try:
            entry = json.loads(raw) if raw else None
        except ValueError:
            return None
        if not isinstance(entry, dict) or not entry.get("model_name"):
            return None
        return EmbedderIdentity(
            model_name=str(entry["model_name"]), dimension=int(entry.get("dimension") or 0)
        )

    def set_embedder_identity(self, identity) -> None:
        if not identity or not getattr(identity, "model_name", ""):
            return
        dimension = int(getattr(identity, "dimension", 0) or 0)
        if not dimension:
            # 0 means "not probed": it never replaces a known dimension.
            stored = self.get_stored_embedder_identity()
            if stored and stored.model_name == identity.model_name:
                dimension = stored.dimension
        self._exec(
            "mp_identity",
            json.dumps({"model_name": identity.model_name, "dimension": dimension}),
        )

    def maintenance_state(self) -> dict:
        stats = json.loads(self._exec("mp_stats"))
        state = {
            "backend": self._backend.name,
            "row_count": stats["count"],
            "consistency_token": [stats["next_seq"], stats["writes"]],
            # False on an unpatched engine: a reply to a write then only means
            # "queued for the WAL writer".
            "durable_ack": bool(stats.get("durable_ack", False)),
            "index": stats,
        }
        if self._link.data_dir:
            wal = os.path.join(self._link.data_dir, "wormdb.wal")
            state["wal_bytes"] = os.path.getsize(wal) if os.path.isfile(wal) else 0
        return state


# ---------------------------------------------------------------------------
# Backend
# ---------------------------------------------------------------------------


def _name_token(collection_name: str) -> str:
    if _SAFE_NAME.fullmatch(collection_name):
        return collection_name
    return "x" + hashlib.sha1(collection_name.encode("utf-8")).hexdigest()[:32]


class WormWireBackend(BaseBackend):
    name = "wormwire"
    capabilities = frozenset(
        {
            "requires_explicit_embeddings",
            "supports_embeddings_in",
            "supports_embeddings_passthrough",
            "supports_embeddings_out",
            "supports_metadata_filters",
            "supports_metadata_facets",
            "supports_update",
            "supports_recency_order",
            "supports_lexical_search",
            "local_mode",
        }
    )

    def __init__(self):
        self._links: dict = {}
        self._lock = threading.RLock()
        self._closed = False
        atexit.register(self.close)

    def _link_for(self, palace_path: str) -> tuple:
        """``(link, namespace prefix)`` for a palace."""
        url = os.environ.get(URL_ENV)
        key = url or palace_path
        with self._lock:
            if self._closed:
                raise BackendClosedError("WormWireBackend has been closed")
            link = self._links.get(key)
            if link is None or link.closed:
                if url:
                    host, _, port = url.rpartition(":")
                    link = _Link(None, host or "127.0.0.1", int(port))
                else:
                    link = _Link(os.path.join(palace_path, DATA_DIRNAME))
                self._links[key] = link
        if not url:
            return link, ""
        digest = hashlib.sha1(os.path.normcase(palace_path).encode("utf-8")).hexdigest()[:16]
        return link, f"p{digest}."

    def get_collection(
        self,
        *,
        palace: PalaceRef,
        collection_name: str,
        create: bool = False,
        options: Optional[dict] = None,
    ) -> WormWireCollection:
        if self._closed:
            raise BackendClosedError("WormWireBackend has been closed")
        self.require_namespace_support(palace)
        if not palace.local_path:
            raise PalaceNotFoundError("wormwire needs PalaceRef.local_path")
        palace_path = os.path.abspath(palace.local_path)
        if (options or {}).get("read_only"):
            create = False
        marker = os.path.join(palace_path, MARKER_FILENAME)
        if not os.path.isfile(marker):
            if not create:
                raise PalaceNotFoundError(marker)
            os.makedirs(palace_path, exist_ok=True)
            try:
                os.chmod(palace_path, 0o700)
            except (OSError, NotImplementedError):
                pass
            atomic_write_json(
                marker, {"backend": self.name, "schema_version": 1, "created_at": utc_now_iso()}
            )
        link, prefix = self._link_for(palace_path)
        ns = prefix + _name_token(collection_name)
        try:
            link.exec("mp_open", ns, "1" if create else "0")
        except CollectionNotInitializedError:
            raise CollectionNotInitializedError(
                f"collection {collection_name!r} has not been created in {palace_path}"
            ) from None
        return WormWireCollection(self, link, palace_path, collection_name, ns)

    def close_palace(self, palace: PalaceRef) -> None:
        if not palace.local_path or os.environ.get(URL_ENV):
            return
        with self._lock:
            link = self._links.pop(os.path.abspath(palace.local_path), None)
        if link is not None:
            link.close()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            links, self._links = list(self._links.values()), {}
        for link in links:
            link.close()

    @classmethod
    def detect(cls, path: str) -> bool:
        """Whether ``path`` holds a palace that was created under this class's name.

        ``wormwire`` and ``wormdb`` share one on-disk format, and MemPalace
        refuses a palace whose detected backend is not the selected one. So
        each name answers only for the palaces whose marker carries it: a
        palace is then detected under exactly one name, the one it reopens as.
        """
        return _marker_backend(path) == cls.name


class WormDBBackend(WormWireBackend):
    """User-facing alias for :class:`WormWireBackend` (``--backend wormdb``).

    Shares the exact same on-disk format and server process. A palace keeps
    the name it was created under (see :meth:`WormWireBackend.detect`).
    """

    name = "wormdb"


def _marker_backend(path: str) -> Optional[str]:
    """The backend name in a palace's marker; ``None`` when there is no marker.

    A marker that cannot be read, or that names anything but ``wormdb``,
    counts as ``wormwire``: that was the only name before the alias existed.
    """
    marker = os.path.join(path, MARKER_FILENAME)
    if not os.path.isfile(marker):
        return None
    try:
        with open(marker, encoding="utf-8") as fh:
            said = json.load(fh)
    except (OSError, ValueError):
        return WormWireBackend.name
    named = said.get("backend") if isinstance(said, dict) else None
    return WormDBBackend.name if named == WormDBBackend.name else WormWireBackend.name


def register() -> None:
    """Make ``wormdb`` and ``wormwire`` selectable (``MEMPALACE_BACKEND=wormdb``).

    Installed wheels declare the same names via ``mempalace.backends`` entry
    points automatically.
    """
    from mempalace.backends import register as _register

    _register(WormWireBackend.name, WormWireBackend)
    _register(WormDBBackend.name, WormDBBackend)


if __name__ == "__main__":  # pragma: no cover - manual smoke test
    target = sys.argv[1] if len(sys.argv) > 1 else "127.0.0.1:6399"
    host, _, port = target.rpartition(":")
    print(_ping(host or "127.0.0.1", int(port)))
