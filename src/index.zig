//! The per-collection index the domain keeps inside the engine process.
//!
//! Source of truth: ONE key-value entry per drawer,
//!
//!     mp/<ns>/r/<id>  ->  header | f32 vector | metadata JSON | verbatim document
//!
//! so a drawer is written by a single WAL record and can never be half there
//! (the generic mem_add procedure writes three keys). Everything below is
//! derived state, rebuilt from the stored records the first time a namespace
//! is touched after a restart (see `Collection.load`):
//!
//! - where each row's vector is, so the query path takes no shard lock: for a
//!   row the store was opened with, in the store's own memory, which stays
//!   put for as long as the store is open; for a row written since, in a copy
//!   kept here. There is no second copy of what the store already holds still;
//! - metadata parsed once into dictionary-encoded columns (filter.zig);
//! - id -> row, a live count, and rows kept in insertion (sequence) order so
//!   paging is stable and resumable by sequence number;
//! - an inverted index over the documents' words (lexicon.zig), built in the
//!   background as soon as a collection has loaded and kept current after that.
//!
//! Documents are not copied here: they stay in the store and are read by key
//! for the rows a reply actually returns.

const std = @import("std");
const wormdb = @import("wormdb");
const coarse = @import("coarse.zig");
const filter = @import("filter.zig");
const lexicon = @import("lexicon.zig");
const pool = @import("pool.zig");
const subspace = @import("subspace.zig");

const compat = wormdb.core.compat;
const Futex = compat.Futex;
const Store = wormdb.storage.Store;
const distance = wormdb.vector.distance;

/// Index state outlives every request arena.
pub const gpa = std.heap.c_allocator;

/// True when the engine says which of its bytes stay put (`Store.isStable`
/// for snapshot + append-only live slabs, or upstream `Store.inSnapshot`).
/// Without it every row's vector is copied.
pub const borrows = @hasDecl(Store, "isStable") or @hasDecl(Store, "inSnapshot");

/// True when the engine exposes `Store.setReturningStable`, returning
/// immutable store-lifetime slices for live writes so the index borrows
/// live vectors zero-copy without duplicating them.
pub const stable_writes = @hasDecl(Store, "setReturningStable");

pub inline fn isStableBytes(store: *const Store, bytes: []const u8) bool {
    if (@hasDecl(Store, "isStable")) return store.isStable(bytes);
    if (@hasDecl(Store, "inSnapshot")) return store.inSnapshot(bytes);
    return false;
}

/// Vector copies the index holds, over every collection: made for a row and
/// not given back yet. The tests hold it against the rows that say they own
/// one.
pub var vectors_held: std.atomic.Value(usize) = .init(0);

fn newVector(len: usize) ![]f32 {
    const v = try gpa.alloc(f32, len);
    _ = vectors_held.fetchAdd(1, .monotonic);
    return v;
}

pub fn copyVector(v: []align(1) const f32) ![]f32 {
    const copy = try newVector(v.len);
    @memcpy(std.mem.sliceAsBytes(copy), std.mem.sliceAsBytes(v));
    return copy;
}

fn dropVector(v: []f32) void {
    gpa.free(v);
    _ = vectors_held.fetchSub(1, .monotonic);
}

/// What the place of a deleted row reads instead of its record. The record has
/// left the store, which may give its bytes back (`Store.reclaimSlabs`), and a
/// scan of every row still reads every place. Grown when a longer one is
/// needed and never freed, since places point at the one before.
var zeros_lock: compat.Mutex = .{};
var zeros: []const f32 = &.{};

/// Zeros for `dim` floats, to be had without failing by `Collection.remove`.
pub fn zerosFor(dim: usize) ![*]align(1) const f32 {
    zeros_lock.lock();
    defer zeros_lock.unlock();
    if (zeros.len < dim) {
        const more = try gpa.alloc(f32, @max(dim, 1024));
        @memset(more, 0);
        zeros = more;
    }
    return zeros.ptr;
}

pub const MAX_NS_LEN = 96;
pub const MAX_ID_LEN = 1024;
pub const MAX_KEY_LEN = MAX_NS_LEN + MAX_ID_LEN + 8;

// ---------------------------------------------------------------------------
// Stored record
// ---------------------------------------------------------------------------

pub const HEADER_LEN = 24;
const MAGIC: u8 = 'M';
const VERSION: u8 = 1;

pub const Record = struct {
    seq: u64,
    vector: []align(1) const f32,
    meta: []const u8,
    doc: []const u8,
};

pub fn decodeRecord(value: []const u8) ?Record {
    if (value.len < HEADER_LEN or value[0] != MAGIC or value[1] != VERSION) return null;
    const seq = std.mem.readInt(u64, value[4..12], .little);
    const dim: u64 = std.mem.readInt(u32, value[12..16], .little);
    const meta_len: u64 = std.mem.readInt(u32, value[16..20], .little);
    const doc_len: u64 = std.mem.readInt(u32, value[20..24], .little);
    if (HEADER_LEN + dim * 4 + meta_len + doc_len != value.len) return null;
    const vec_end: usize = @intCast(HEADER_LEN + dim * 4);
    const meta_end: usize = vec_end + @as(usize, @intCast(meta_len));
    return .{
        .seq = seq,
        .vector = std.mem.bytesAsSlice(f32, value[HEADER_LEN..vec_end]),
        .meta = value[vec_end..meta_end],
        .doc = value[meta_end..],
    };
}

pub fn encodeRecord(
    alloc: std.mem.Allocator,
    seq: u64,
    vector: []align(1) const f32,
    meta: []const u8,
    doc: []const u8,
) ![]u8 {
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(alloc);
    try writeRecord(&buf, alloc, seq, vector, meta, doc);
    return buf.toOwnedSlice(alloc);
}

/// Like `encodeRecord`, into a buffer that is reused across a batch.
pub fn writeRecord(
    buf: *std.ArrayList(u8),
    alloc: std.mem.Allocator,
    seq: u64,
    vector: []align(1) const f32,
    meta: []const u8,
    doc: []const u8,
) !void {
    const vec_bytes = std.mem.sliceAsBytes(vector);
    buf.clearRetainingCapacity();
    try buf.ensureTotalCapacity(alloc, HEADER_LEN + vec_bytes.len + meta.len + doc.len);
    var head: [HEADER_LEN]u8 = undefined;
    head[0] = MAGIC;
    head[1] = VERSION;
    head[2] = 0;
    head[3] = 0;
    std.mem.writeInt(u64, head[4..12], seq, .little);
    std.mem.writeInt(u32, head[12..16], @intCast(vector.len), .little);
    std.mem.writeInt(u32, head[16..20], @intCast(meta.len), .little);
    std.mem.writeInt(u32, head[20..24], @intCast(doc.len), .little);
    buf.appendSliceAssumeCapacity(&head);
    buf.appendSliceAssumeCapacity(vec_bytes);
    buf.appendSliceAssumeCapacity(meta);
    buf.appendSliceAssumeCapacity(doc);
}

pub fn recordKey(buf: []u8, ns: []const u8, id: []const u8) ![]const u8 {
    return std.fmt.bufPrint(buf, "mp/{s}/r/{s}", .{ ns, id });
}

pub fn recordPrefix(buf: []u8, ns: []const u8) ![]const u8 {
    return std.fmt.bufPrint(buf, "mp/{s}/r/", .{ns});
}

pub fn namespacePrefix(buf: []u8, ns: []const u8) ![]const u8 {
    return std.fmt.bufPrint(buf, "mp/{s}/", .{ns});
}

pub fn configKey(buf: []u8, ns: []const u8) ![]const u8 {
    return std.fmt.bufPrint(buf, "mp/{s}/c", .{ns});
}

pub fn identityKey(buf: []u8, ns: []const u8) ![]const u8 {
    return std.fmt.bufPrint(buf, "mp/{s}/i", .{ns});
}

// ---------------------------------------------------------------------------
// Rows
// ---------------------------------------------------------------------------

pub const Row = struct {
    /// Owned (`own_blob = true`): `id ++ metadata JSON` heap buffer.
    /// Borrowed (`own_blob = false`): `id` slice in store-lifetime memory.
    blob: []const u8 = &.{},
    id_len: u32 = 0,
    seq: u64 = 0,
    alive: bool = false,
    /// True when the row's vector is a copy the index owns, not the store's
    /// bytes (`Collection.vecs`).
    own_vec: bool = false,
    /// True when `blob` is heap-allocated by the index (`gpa`) rather than
    /// borrowed from immutable store memory.
    own_blob: bool = false,
    /// True when `vecs[idx]` points into an immutable store-lifetime record
    /// (`[HEADER|vec|meta|doc]`), allowing zero-copy `rowMeta` and `rowDoc`.
    borrowed_rec: bool = false,

    pub inline fn id(self: *const Row) []const u8 {
        return self.blob[0..self.id_len];
    }

    pub fn free(self: *Row) void {
        if (self.own_blob and self.blob.len > 0) gpa.free(@constCast(self.blob));
        self.blob = &.{};
        self.id_len = 0;
        self.own_blob = false;
        self.borrowed_rec = false;
        self.alive = false;
    }
};

/// A row ready to enter the index: its entry plus its metadata as column values.
pub const Built = struct {
    row: Row = .{},
    pairs: []const filter.Pair = &.{},
    /// The row's vector, in a buffer the index takes over; null when the row
    /// keeps the vector it has or borrows immutable store bytes via `borrowed_vec`.
    vec: ?[]f32 = null,
    /// Immutable vector slice borrowed directly from the store's live slab
    /// (zero-copy, `own_vec = false`).
    borrowed_vec: ?[]align(1) const f32 = null,
    /// False on metadata/doc-only `mp_update` when `borrowed_vec` carries the
    /// same vector floats in a newer record (skips redundant `invNorm` + `encode`).
    vec_changed: bool = true,

    /// Give back what `install` did not take.
    pub fn free(self: *Built) void {
        self.row.free();
        if (self.vec) |v| dropVector(v);
        self.vec = null;
        self.borrowed_vec = null;
    }
};

/// Allocate an owned `id ++ meta_json` blob (fallback when store write is not slab-backed).
pub fn allocRowBlob(id: []const u8, meta_json: []const u8) ![]u8 {
    const blob = try gpa.alloc(u8, id.len + meta_json.len);
    @memcpy(blob[0..id.len], id);
    @memcpy(blob[id.len..], meta_json);
    return blob;
}

/// 1 / |v|, or 0 for a zero vector (which then scores cosine 0, distance 1).
pub fn invNorm(v: []align(1) const f32) f32 {
    const n = @sqrt(distance.dot(v, v));
    return if (n > 0) 1.0 / n else 0;
}

pub const Collection = struct {
    lock: compat.ShardedRwLock = .{},
    ns: []const u8,
    /// False until the namespace has been read from the store.
    loaded: bool = false,
    /// Whether the collection's config key exists.
    exists: bool = false,
    dim: u32 = 0,
    next_seq: u64 = 1,
    rows: std.ArrayList(Row) = .empty,
    /// Where each row's vector is. A row in snapshot or immutable live slab is
    /// read in place (`Store.isStable`), with zero duplication.
    vecs: std.ArrayList([*]align(1) const f32) = .empty,
    /// 1 / |row|, so a query costs one dot product and one multiply per row.
    inv_norms: std.ArrayList(f32) = .empty,
    /// Every row again at one byte per dimension, and what goes with it: what
    /// a query reads first, to find the few rows worth reading in full
    /// (coarse.zig). Derived from the vectors, and kept in step with them.
    codes: std.ArrayList(coarse.RowCode) = .empty,
    factors: std.ArrayList(coarse.Factor) = .empty,
    /// Queries that first pass narrowed down since this process started, and
    /// the rows it left them to score exactly.
    narrowed: std.atomic.Value(u64) = .init(0),
    narrowed_rows: std.atomic.Value(u64) = .init(0),
    by_id: std.StringHashMapUnmanaged(u32) = .empty,
    dead: usize = 0,
    /// Metadata of every row, dictionary-encoded into columns (filter.zig).
    meta: filter.Meta = .{},
    /// Records skipped at load time (unreadable header or wrong dimension).
    skipped: usize = 0,
    /// Writes applied since this process loaded the namespace.
    writes: u64 = 0,
    /// True if any document in this collection started with `\x01mpesc:`.
    has_escaped_docs: bool = false,
    /// Words of the documents, for `mp_lexical`.
    lex: lexicon.Index = .{},
    /// 1 while a thread of its own is building `lex` (`wordsThread`).
    words_pending: std.atomic.Value(u32) = .init(0),
    /// Adaptive 32-d orthonormal subspace pre-filter (subspace.zig).
    sub: subspace.Index = .{},
    /// 1 while a background thread is building `sub`.
    sub_pending: std.atomic.Value(u32) = .init(0),

    pub fn liveCount(self: *const Collection) usize {
        return self.rows.items.len - self.dead;
    }

    pub inline fn vector(self: *const Collection, idx: usize) []align(1) const f32 {
        return self.vecs.items[idx][0..self.dim];
    }

    /// Metadata JSON for row `idx`, zero-copy from store bytes when `borrowed_rec`.
    pub inline fn rowMeta(self: *const Collection, idx: usize) []const u8 {
        const r = &self.rows.items[idx];
        if (r.borrowed_rec) {
            const base: [*]const u8 = @as([*]const u8, @ptrCast(self.vecs.items[idx])) - HEADER_LEN;
            const meta_len = std.mem.readInt(u32, base[16..20], .little);
            return (base + HEADER_LEN + @as(usize, self.dim) * 4)[0..meta_len];
        }
        return r.blob[r.id_len..];
    }

    /// Document bytes for row `idx` directly from store memory when `borrowed_rec`,
    /// or null when the caller must read via `DocReader`.
    pub inline fn rowDoc(self: *const Collection, idx: usize) ?[]const u8 {
        const r = &self.rows.items[idx];
        if (!r.borrowed_rec) return null;
        const base: [*]const u8 = @as([*]const u8, @ptrCast(self.vecs.items[idx])) - HEADER_LEN;
        const meta_len = std.mem.readInt(u32, base[16..20], .little);
        const doc_len = std.mem.readInt(u32, base[20..24], .little);
        return (base + HEADER_LEN + @as(usize, self.dim) * 4 + meta_len)[0..doc_len];
    }

    /// Give back the index's copy of row `idx`'s vector, if it has one.
    fn freeVector(self: *Collection, idx: usize) void {
        const row = &self.rows.items[idx];
        if (!row.own_vec) return;
        const mine: [*]f32 = @alignCast(@constCast(self.vecs.items[idx]));
        dropVector(mine[0..self.dim]);
        row.own_vec = false;
    }

    /// Shared lock for readers; loads the namespace first if needed.
    pub fn lockShared(self: *Collection, store: *Store) !void {
        self.lock.lockShared();
        if (self.loaded) return;
        self.lock.unlockShared();
        try self.lockExclusive(store);
        self.lock.unlock();
        self.lock.lockShared();
    }

    /// Exclusive lock for writers; loads the namespace first if needed.
    pub fn lockExclusive(self: *Collection, store: *Store) !void {
        self.lock.lock();
        if (self.loaded) return;
        self.load(store) catch |e| {
            self.lock.unlock();
            return e;
        };
    }

    /// The sequence number a write of `id` must carry: its existing one when
    /// the row is being replaced (it keeps its place), a fresh one otherwise.
    pub fn seqFor(self: *Collection, id: []const u8) u64 {
        if (self.by_id.get(id)) |idx| return self.rows.items[idx].seq;
        const seq = self.next_seq;
        self.next_seq += 1;
        return seq;
    }

    /// Parse metadata and optionally allocate the row's index entry. When
    /// `defer_blob` is true (live `stable_writes`), no `blob` or `vec` copy is
    /// allocated here — the caller fills borrowed slices from `setDurableStable`.
    pub fn build(
        self: *Collection,
        scratch: std.mem.Allocator,
        id: []const u8,
        meta_json: []const u8,
        seq: u64,
        vec: ?[]align(1) const f32,
        defer_blob: bool,
    ) !Built {
        var pairs: std.ArrayList(filter.Pair) = .empty;
        try self.meta.parse(gpa, scratch, meta_json, &pairs);
        if (defer_blob) {
            return .{
                .row = .{ .seq = seq, .alive = true },
                .pairs = pairs.items,
                .vec = null,
            };
        }
        const blob = try allocRowBlob(id, meta_json);
        errdefer gpa.free(blob);
        var own: ?[]f32 = null;
        if (vec) |v| {
            own = try copyVector(v);
        }
        return .{
            .row = .{ .blob = blob, .id_len = @intCast(id.len), .seq = seq, .alive = true, .own_blob = true },
            .pairs = pairs.items,
            .vec = own,
        };
    }

    /// Balanced growth helper: above 64k rows, grow by +33% instead of Zig's
    /// default +50%, avoiding excessive realloc page faults while cutting peak
    /// unused commit slack by ~50-100 MB at 500k-1M scale.
    fn reserveTight(comptime T: type, list: *std.ArrayList(T), needed_items: usize, stride: usize) !void {
        const cur_rows = list.capacity / stride;
        if (cur_rows >= needed_items) return;
        if (needed_items <= 65536) {
            try list.ensureTotalCapacity(gpa, needed_items * stride);
        } else {
            const target = needed_items + needed_items / 3;
            try list.ensureTotalCapacityPrecise(gpa, target * stride);
        }
    }

    /// Make room so that `extra` calls to `install` cannot fail.
    pub fn reserve(self: *Collection, extra: usize) !void {
        const needed = self.rows.items.len + extra;
        try reserveTight(Row, &self.rows, needed, 1);
        try reserveTight([*]align(1) const f32, &self.vecs, needed, 1);
        try reserveTight(f32, &self.inv_norms, needed, 1);
        if (self.dim > 0) try reserveTight(coarse.RowCode, &self.codes, needed, self.dim);
        try reserveTight(coarse.Factor, &self.factors, needed, 1);
        if (self.sub.ready) {
            try reserveTight(subspace.RowCode, &self.sub.codes, needed, subspace.K);
            try reserveTight(subspace.SubFactor, &self.sub.factors, needed, 1);
        }
        try self.by_id.ensureUnusedCapacity(gpa, @intCast(extra));
        try self.meta.reserveRows(gpa, extra);
    }

    /// Install a built row, replacing the row with the same id in place, and
    /// take over what it brought. Returns the row's number.
    pub fn install(self: *Collection, built: Built) u32 {
        self.writes += 1;
        if (self.by_id.get(built.row.id())) |idx| {
            const old = &self.rows.items[idx];
            const owned = old.own_vec;
            _ = self.by_id.remove(old.id()); // the key borrows the old blob
            old.free();
            old.* = built.row;
            old.own_vec = owned;
            self.by_id.putAssumeCapacity(old.id(), idx);
            self.meta.setRow(idx, built.pairs);
            if (built.vec) |vec| {
                self.freeVector(idx);
                self.vecs.items[idx] = vec.ptr;
                old.own_vec = true;
                old.borrowed_rec = false;
                self.inv_norms.items[idx] = invNorm(vec);
                self.encode(idx);
                self.sub.updateRow(idx, vec, self.inv_norms.items[idx]);
            } else if (built.borrowed_vec) |bvec| {
                self.freeVector(idx);
                self.vecs.items[idx] = bvec.ptr;
                old.own_vec = false;
                if (built.vec_changed) {
                    self.inv_norms.items[idx] = invNorm(bvec);
                    self.encode(idx);
                    self.sub.updateRow(idx, bvec, self.inv_norms.items[idx]);
                }
            }
            return idx;
        }
        const idx: u32 = @intCast(self.rows.items.len);
        self.rows.appendAssumeCapacity(built.row);
        self.meta.appendRowAssumeCapacity(built.pairs);
        if (built.vec) |vec| {
            self.rows.items[idx].own_vec = true;
            self.rows.items[idx].borrowed_rec = false;
            self.vecs.appendAssumeCapacity(vec.ptr);
            self.inv_norms.appendAssumeCapacity(invNorm(vec));
        } else {
            const bvec = built.borrowed_vec.?;
            self.rows.items[idx].own_vec = false;
            self.vecs.appendAssumeCapacity(bvec.ptr);
            self.inv_norms.appendAssumeCapacity(invNorm(bvec));
        }
        _ = self.codes.addManyAsSliceAssumeCapacity(self.dim);
        _ = self.factors.addOneAssumeCapacity();
        self.encode(idx);
        self.sub.appendRowAssumeCapacity(self.vector(idx), self.inv_norms.items[idx]);
        self.by_id.putAssumeCapacity(self.rows.items[idx].id(), idx);
        return idx;
    }

    /// Write row `idx`'s one-byte copy from its vector.
    fn encode(self: *Collection, idx: usize) void {
        const dim: usize = self.dim;
        self.factors.items[idx] = coarse.encode(self.vector(idx), self.inv_norms.items[idx], self.codes.items[idx * dim ..][0..dim]);
    }

    /// A deleted row keeps its place until it is squeezed out (`compact`), and
    /// its place a vector: its own copy, or zeros (`zerosFor`, which the caller
    /// has had for this collection's dimension) in place of the store's bytes.
    pub fn remove(self: *Collection, idx: u32) void {
        const row = &self.rows.items[idx];
        if (!row.alive) return;
        if (!row.own_vec) {
            zeros_lock.lock();
            std.debug.assert(zeros.len >= self.dim);
            self.vecs.items[idx] = zeros.ptr;
            zeros_lock.unlock();
        }
        _ = self.by_id.remove(row.id());
        row.free();
        self.factors.items[idx] = .gone;
        self.sub.markGone(idx);
        self.meta.setRow(idx, &.{});
        self.lex.remove(idx);
        self.dead += 1;
        self.writes += 1;
    }

    /// Row `idx` now holds `doc`: keep the lexical index in step. The index
    /// is derived state, so if it cannot follow it is dropped, and the next
    /// search rebuilds it from the stored documents.
    pub fn indexDocument(self: *Collection, a: std.mem.Allocator, scratch: *lexicon.Scratch, idx: u32, doc: []const u8) void {
        if (!self.lex.ready) return;
        const terms = lexicon.termsOf(a, scratch, doc) catch return self.lex.clear(gpa);
        self.lex.set(gpa, idx, terms) catch self.lex.clear(gpa);
    }

    /// Shared lock for a search by text: loads the namespace first if needed,
    /// and waits for the lexical index, or builds it, if it is not there.
    pub fn lockSharedIndexed(self: *Collection, store: *Store) !void {
        while (true) {
            try self.lockShared(store);
            if (self.lex.ready) return;
            self.lock.unlockShared();
            if (self.words_pending.load(.acquire) != 0) {
                // On its way: the thread building it reads under the shared
                // lock, which a build of our own would only queue behind.
                Futex.timedWait(&self.words_pending, 1, 20_000_000);
                continue;
            }
            try self.lockExclusive(store);
            defer self.lock.unlock();
            if (!self.lex.ready) try self.buildLexicon(store);
        }
    }

    /// With the exclusive lock held: build the lexical index now.
    fn buildLexicon(self: *Collection, store: *Store) !void {
        var built: lexicon.Index = .{};
        errdefer built.clear(gpa);
        try self.indexWords(store, &built, pool.run);
        self.lex.clear(gpa);
        self.lex = built;
        self.lex.ready = true;
    }

    /// Index the stored document of every live row into `out`, which is
    /// empty, on as many threads as the pool lends. The caller holds the
    /// collection's lock, shared or exclusive, so the rows stay put. `run`
    /// is how the pool is asked: `pool.run`, or `pool.runInBackground` when
    /// no request is waiting for the result.
    fn indexWords(self: *const Collection, store: *Store, out: *lexicon.Index, run: *const fn (*anyopaque, pool.Work, usize) void) !void {
        var key_buf: [MAX_KEY_LEN]u8 = undefined;
        const rows = self.rows.items.len;
        var words = Words{
            .col = self,
            .store = store,
            .prefix = try recordPrefix(&key_buf, self.ns),
            .out = out,
            .builder = try lexicon.Builder.init(gpa, pool.slots(), rows),
        };
        defer words.deinit();
        try words.start();
        run(&words, Words.rowsPart, (rows + Words.PART - 1) / Words.PART);
        try words.check();
        run(&words, Words.tablePart, lexicon.PARTS);
        try words.check();
        try words.builder.finish(gpa, out);
    }

    /// With the exclusive lock held, after a load: have the lexical index
    /// built by a thread of its own, so that neither the load nor the first
    /// search by text waits for all of it.
    fn indexWordsInBackground(self: *Collection, store: *Store) void {
        if (self.rows.items.len == 0 or self.lex.ready) return;
        if (self.words_pending.swap(1, .acq_rel) != 0) return;
        const thread = std.Thread.spawn(compat.thread_start, wordsThread, .{ self, store }) catch {
            // The first search by text builds it instead.
            self.words_pending.store(0, .release);
            return;
        };
        thread.detach();
    }

    fn wordsThread(self: *Collection, store: *Store) void {
        self.buildWordsLoop(store);
        // Hand off seamlessly to building the adaptive subspace index without
        // blocking lexical waiters or leaving a gap for `resetAll`.
        const do_sub = self.sub_pending.swap(1, .acq_rel) == 0;
        self.words_pending.store(0, .release);
        Futex.wake(&self.words_pending, std.math.maxInt(u32));
        if (do_sub) {
            defer {
                self.sub_pending.store(0, .release);
                Futex.wake(&self.sub_pending, std.math.maxInt(u32));
            }
            self.buildSubspaceOnce(pool.runInBackground);
        }
    }

    fn buildWordsLoop(self: *Collection, store: *Store) void {
        // Readers go on while this reads; writers wait. A write that gets in
        // between the two locks makes the result out of date, which is rare
        // enough that starting over is the simplest answer.
        for (0..3) |_| {
            self.lock.lockShared();
            if (!self.loaded or self.lex.ready) return self.lock.unlockShared();
            const writes = self.writes;
            var built: lexicon.Index = .{};
            // Nobody waits for this yet: a request that needs the helpers goes first.
            const done = self.indexWords(store, &built, pool.runInBackground);
            self.lock.unlockShared();
            done catch return built.clear(gpa);

            self.lock.lock();
            defer self.lock.unlock();
            if (self.loaded and !self.lex.ready and self.writes == writes) {
                self.lex.clear(gpa);
                self.lex = built;
                self.lex.ready = true;
                return;
            }
            built.clear(gpa);
        }
    }

    /// Launch a non-blocking background build of the adaptive subspace index
    /// (called under shared lock on query once the collection is large enough).
    pub fn buildSubspaceInBackground(self: *Collection) void {
        if (self.sub.attempted or self.liveCount() < subspace.MIN_ROWS or self.dim < subspace.MIN_DIM) return;
        if (self.words_pending.load(.acquire) != 0) return;
        if (self.sub_pending.swap(1, .acq_rel) != 0) return;
        const thread = std.Thread.spawn(compat.thread_start, subThread, .{self}) catch {
            self.sub_pending.store(0, .release);
            return;
        };
        thread.detach();
    }

    fn subThread(self: *Collection) void {
        defer {
            self.sub_pending.store(0, .release);
            Futex.wake(&self.sub_pending, std.math.maxInt(u32));
        }
        // Triggered on an active query workload: use foreground pool slots so a
        // query burst doesn't starve the one-time 10-50 ms subspace build.
        self.buildSubspaceOnce(pool.run);
    }

    fn buildSubspaceOnce(self: *Collection, run: *const fn (*anyopaque, pool.Work, usize) void) void {
        for (0..3) |_| {
            self.lock.lockShared();
            if (!self.loaded or self.sub.attempted or self.liveCount() < subspace.MIN_ROWS or self.dim < subspace.MIN_DIM) {
                self.lock.unlockShared();
                return;
            }
            const writes = self.writes;
            const n = self.rows.items.len;
            const room = n + @min(@max(n / 64, 256), 4096);
            var built = subspace.Index.build(
                gpa,
                self.vecs.items,
                self.inv_norms.items,
                self.factors.items,
                self.dim,
                room,
                run,
            ) catch {
                self.lock.unlockShared();
                return;
            };
            self.lock.unlockShared();

            self.lock.lock();
            defer self.lock.unlock();
            if (self.loaded and !self.sub.attempted and self.writes == writes) {
                self.sub.clear(gpa);
                self.sub = built;
                return;
            }
            built.clear(gpa);
        }
    }

    pub const Evacuated = struct {
        moved: usize = 0,
        /// Waiting for the lock, and holding it.
        wait_ns: u64 = 0,
        held_ns: u64 = 0,
    };

    /// Have the store move the records this collection reads in place out of
    /// the slabs it is emptying (`ranges`, from `Store.markedRanges`), and read
    /// them where they are now.
    pub fn evacuate(self: *Collection, store: *Store, ranges: []const Store.SlabRange) !Evacuated {
        const asked = compat.nowNs();
        self.lock.lock();
        defer self.lock.unlock();
        const got = compat.nowNs();
        const moved = try self.evacuateLocked(store, ranges);
        return .{ .moved = moved, .wait_ns = @intCast(got - asked), .held_ns = @intCast(compat.nowNs() - got) };
    }

    fn evacuateLocked(self: *Collection, store: *Store, ranges: []const Store.SlabRange) !usize {
        if (!self.loaded or ranges.len == 0) return 0;
        var moved: usize = 0;
        var key_buf: [MAX_KEY_LEN]u8 = undefined;
        for (self.rows.items, 0..) |*row, i| {
            if (!row.alive or (row.own_vec and row.own_blob)) continue;
            // A row's vector and id are in the same record: where either is
            // tells, without reading it, whether that record is being moved.
            const at = if (!row.own_vec) @intFromPtr(self.vecs.items[i]) else @intFromPtr(row.blob.ptr);
            if (!Store.inRanges(ranges, at)) continue;
            const id = row.id();
            const now = (try store.relocate(try recordKey(&key_buf, self.ns, id))) orelse continue;
            // The same bytes, somewhere else.
            const rec = decodeRecord(now.value).?;
            if (!row.own_vec) self.vecs.items[i] = rec.vector.ptr;
            if (!row.own_blob) {
                const new_id = now.key[now.key.len - id.len ..];
                // The map's key is the id the row read in the old record.
                self.by_id.getKeyPtr(id).?.* = new_id;
                row.blob = new_id;
            }
            moved += 1;
        }
        return moved;
    }

    /// Squeeze out deleted rows once they are the majority, keeping order.
    pub fn compact(self: *Collection) void {
        if (self.dead < 256 or self.dead * 2 < self.rows.items.len) return;
        const dim = self.dim;
        // The lexical index names rows by number and needs the old-to-new map;
        // without room for one it is dropped, to be rebuilt by the next search.
        var moved: ?[]u32 = null;
        if (self.lex.ready) {
            moved = gpa.alloc(u32, self.rows.items.len) catch null;
            if (moved == null) self.lex.clear(gpa);
        }
        defer if (moved) |m| gpa.free(m);
        var w: usize = 0;
        for (self.rows.items, 0..) |row, r| {
            if (moved) |m| m[r] = if (row.alive) @intCast(w) else lexicon.GONE;
            if (!row.alive) {
                self.freeVector(r);
                continue;
            }
            if (w != r) {
                self.rows.items[w] = row;
                self.meta.moveRow(w, r);
                self.vecs.items[w] = self.vecs.items[r];
                self.inv_norms.items[w] = self.inv_norms.items[r];
                std.mem.copyForwards(coarse.RowCode, self.codes.items[w * dim ..][0..dim], self.codes.items[r * dim ..][0..dim]);
                self.factors.items[w] = self.factors.items[r];
                self.sub.moveRow(w, r);
            }
            w += 1;
        }
        self.rows.shrinkRetainingCapacity(w);
        self.meta.truncateRows(w);
        self.vecs.shrinkRetainingCapacity(w);
        self.inv_norms.shrinkRetainingCapacity(w);
        self.codes.shrinkRetainingCapacity(w * dim);
        self.factors.shrinkRetainingCapacity(w);
        self.sub.shrinkRetainingCapacity(w);
        self.by_id.clearRetainingCapacity();
        for (self.rows.items, 0..) |*row, i| self.by_id.putAssumeCapacity(row.id(), @intCast(i));
        self.dead = 0;
        if (moved) |m| self.lex.renumber(gpa, m, w);
    }

    /// Index of the first row whose sequence number is greater than `cursor`.
    pub fn firstAfter(self: *const Collection, cursor: u64) usize {
        var lo: usize = 0;
        var hi: usize = self.rows.items.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (self.rows.items[mid].seq > cursor) hi = mid else lo = mid + 1;
        }
        return lo;
    }

    /// Forget everything (the namespace was dropped).
    pub fn clear(self: *Collection) void {
        for (self.rows.items, 0..) |*row, i| {
            self.freeVector(i);
            row.free();
        }
        self.rows.clearAndFree(gpa);
        self.vecs.clearAndFree(gpa);
        self.inv_norms.clearAndFree(gpa);
        self.codes.clearAndFree(gpa);
        self.factors.clearAndFree(gpa);
        self.by_id.clearAndFree(gpa);
        self.meta.deinit(gpa);
        self.lex.clear(gpa);
        self.sub.clear(gpa);
        self.dead = 0;
        self.dim = 0;
        self.next_seq = 1;
        self.exists = false;
        self.skipped = 0;
        self.has_escaped_docs = false;
        self.writes += 1;
    }

    /// Rebuild the index from the stored records. One pass on this thread
    /// finds the records and the order they were written in; then every row
    /// is filled in where it will stay, by as many threads as the pool lends:
    /// its vector found where the store keeps it, or copied if the store may
    /// yet move it, and its metadata parsed from its own copy.
    fn load(self: *Collection, store: *Store) !void {
        const started = compat.nowNs();
        var key_buf: [MAX_KEY_LEN]u8 = undefined;
        if (try store.getValueDupe(try configKey(&key_buf, self.ns), gpa)) |cfg| {
            defer gpa.free(cfg);
            self.exists = true;
            if (cfg.len >= 5) self.dim = std.mem.readInt(u32, cfg[1..5], .little);
        }

        const prefix = try recordPrefix(&key_buf, self.ns);
        var found = Found{ .col = self, .store = store, .prefix_len = prefix.len };
        defer found.deinit();
        try found.reserve(store.countPrefix(prefix));
        store.scanPrefixCallback(prefix, &found, Found.onEntry) catch |e| {
            if (found.failed == null) found.failed = e;
        };
        if (found.failed) |e| return e;
        // The store hands records back in key order; insertion order is the
        // sequence number each one carries.
        found.sortBySeq();

        var fill = Fill{ .col = self, .store = store, .prefix = prefix, .found = &found };
        fill.run() catch |e| {
            // Nothing half built is left behind; the next call starts over.
            const exists = self.exists;
            const dim = self.dim;
            self.clear();
            self.exists = exists;
            self.dim = dim;
            return e;
        };
        self.skipped += found.skipped;
        self.loaded = true;
        self.indexWordsInBackground(store);
        std.log.info("mempalace: {s}: {d} rows indexed in {d:.1} ms", .{
            self.ns, self.rows.items.len, @as(f64, @floatFromInt(compat.nowNs() - started)) / 1e6,
        });
    }
};

/// First pass of a load: the id, sequence number, and (when immutable in store
/// memory) direct value slice of every usable record — eliminating all Pass 2
/// store lookups and shard locks on snapshot & WAL-replayed drawers.
const Found = struct {
    col: *Collection,
    store: *const Store,
    prefix_len: usize,
    /// Fallback id storage for non-stable entries only.
    ids: std.ArrayList(u8) = .empty,
    keys: std.ArrayList(Key) = .empty,
    in_order: bool = true,
    last_seq: u64 = 0,
    skipped: usize = 0,
    failed: ?anyerror = null,

    const Key = struct {
        seq: u64,
        /// When `stable == true`: borrowed `name` pointer in store memory.
        /// When `stable == false`: offset into `Found.ids` stored in `at`.
        name_ptr: [*]const u8 = undefined,
        val_ptr: [*]const u8 = undefined,
        at: usize = 0,
        name_len: u32 = 0,
        val_len: u32 = 0,
        stable: bool = false,
    };

    fn deinit(self: *Found) void {
        self.ids.deinit(gpa);
        self.keys.deinit(gpa);
    }

    fn reserve(self: *Found, records: usize) !void {
        try self.keys.ensureTotalCapacity(gpa, records);
    }

    fn id(self: *const Found, key: Key) []const u8 {
        return if (key.stable) key.name_ptr[0..key.name_len] else self.ids.items[key.at..][0..key.name_len];
    }

    fn onEntry(raw: *anyopaque, key: []const u8, value: []const u8, _: u64, _: bool) Store.ScanAction {
        const self: *Found = @ptrCast(@alignCast(raw));
        self.add(key, value) catch |e| {
            self.failed = e;
            return .stop;
        };
        return .cont;
    }

    fn add(self: *Found, key: []const u8, value: []const u8) !void {
        const col = self.col;
        const name = key[self.prefix_len..];
        const rec = decodeRecord(value) orelse {
            self.skipped += 1;
            return;
        };
        if (col.dim == 0) col.dim = @intCast(rec.vector.len);
        if (rec.vector.len != col.dim or rec.vector.len == 0 or name.len == 0 or name.len > MAX_ID_LEN) {
            self.skipped += 1;
            return;
        }
        try self.keys.ensureUnusedCapacity(gpa, 1);
        if (isStableBytes(self.store, key) and isStableBytes(self.store, value)) {
            self.keys.appendAssumeCapacity(.{
                .seq = rec.seq,
                .name_ptr = name.ptr,
                .val_ptr = value.ptr,
                .name_len = @intCast(name.len),
                .val_len = @intCast(value.len),
                .stable = true,
            });
        } else {
            const at = self.ids.items.len;
            try self.ids.appendSlice(gpa, name);
            self.keys.appendAssumeCapacity(.{
                .seq = rec.seq,
                .at = at,
                .name_len = @intCast(name.len),
                .stable = false,
            });
        }
        if (rec.seq < self.last_seq) self.in_order = false;
        self.last_seq = rec.seq;
    }

    fn sortBySeq(self: *Found) void {
        if (self.in_order) return;
        std.sort.pdq(Key, self.keys.items, {}, struct {
            fn lessThan(_: void, a: Key, b: Key) bool {
                return a.seq < b.seq;
            }
        }.lessThan);
    }
};

/// Second pass of a load: every row built in its final place, in parallel.
const Fill = struct {
    col: *Collection,
    store: *Store,
    prefix: []const u8,
    found: *const Found,
    /// Per row, where its metadata fields wait until the dictionaries merge.
    staged: []Staged = &.{},
    slots: []Slot = &.{},
    post_failed: [2]?anyerror = .{ null, null },

    /// Rows per part: small enough that the threads finish together.
    const PART = 256;

    const Staged = struct { at: usize = 0, len: u32 = 0, slot: u32 = 0 };

    /// What one thread keeps to itself while it fills rows.
    const Slot = struct {
        scratch: std.heap.ArenaAllocator align(64),
        /// The keys and values this thread has seen, under its own ids.
        meta: filter.Meta = .{},
        pairs: std.ArrayList(filter.Pair) = .empty,
        unusable: usize = 0,
        saw_escaped: bool = false,
        failed: ?anyerror = null,
    };

    fn run(self: *Fill) !void {
        const col = self.col;
        const n = self.found.keys.items.len;
        if (n == 0) return;
        const dim: usize = col.dim;
        // Modest headroom for writes after restart without 12.5% permanent slack.
        const room = n + @min(@max(n / 64, 256), 4096);
        try col.rows.ensureTotalCapacityPrecise(gpa, room);
        try col.vecs.ensureTotalCapacityPrecise(gpa, room);
        try col.inv_norms.ensureTotalCapacityPrecise(gpa, room);
        try col.codes.ensureTotalCapacityPrecise(gpa, room * dim);
        try col.factors.ensureTotalCapacityPrecise(gpa, room);
        try col.by_id.ensureTotalCapacity(gpa, @intCast(room));
        col.rows.items.len = n;
        @memset(col.rows.items, .{});
        col.vecs.items.len = n;
        col.inv_norms.items.len = n;
        col.codes.items.len = n * dim;
        col.factors.items.len = n;

        self.staged = try gpa.alloc(Staged, n);
        defer gpa.free(self.staged);
        @memset(self.staged, .{});
        self.slots = try gpa.alloc(Slot, pool.slots());
        for (self.slots) |*slot| slot.* = .{ .scratch = std.heap.ArenaAllocator.init(gpa) };
        defer {
            for (self.slots) |*slot| {
                slot.scratch.deinit();
                slot.meta.deinit(gpa);
                slot.pairs.deinit(gpa);
            }
            gpa.free(self.slots);
        }

        pool.run(self, rowsPart, (n + PART - 1) / PART);
        for (self.slots) |*slot| {
            if (slot.failed) |e| return e;
            col.dead += slot.unusable;
            if (slot.saw_escaped) col.has_escaped_docs = true;
        }
        col.skipped = col.dead;
        col.next_seq = @max(col.next_seq, self.found.keys.items[n - 1].seq + 1);

        // The two things left need the rows but not each other.
        pool.run(self, afterRows, 2);
        for (self.post_failed) |failed| {
            if (failed) |e| return e;
        }
    }

    fn rowsPart(raw: *anyopaque, part: usize, slot_no: usize) void {
        const self: *Fill = @ptrCast(@alignCast(raw));
        const slot = &self.slots[slot_no];
        if (slot.failed != null) return;
        self.fillRows(part, slot, @intCast(slot_no)) catch |e| {
            slot.failed = e;
        };
    }

    fn fillRows(self: *Fill, part: usize, slot: *Slot, slot_no: u32) !void {
        const col = self.col;
        const dim: usize = col.dim;
        var key_buf: [MAX_KEY_LEN]u8 = undefined;
        @memcpy(key_buf[0..self.prefix.len], self.prefix);
        const end = @min((part + 1) * PART, self.found.keys.items.len);
        for (part * PART..end) |row| {
            const key = self.found.keys.items[row];
            const name = self.found.id(key);
            var taken = false;
            var meta_slice: []const u8 = "";

            if (key.stable) {
                // Zero-copy, zero-lock fast path: key & value live in immutable store memory.
                const value = key.val_ptr[0..key.val_len];
                if (decodeRecord(value)) |rec| {
                    if (rec.seq == key.seq and rec.vector.len == dim) {
                        if (std.mem.startsWith(u8, rec.doc, "\x01mpesc:")) slot.saw_escaped = true;
                        col.rows.items[row] = .{
                            .blob = name,
                            .id_len = @intCast(name.len),
                            .seq = rec.seq,
                            .alive = true,
                            .own_vec = false,
                            .own_blob = false,
                            .borrowed_rec = true,
                        };
                        col.vecs.items[row] = rec.vector.ptr;
                        col.inv_norms.items[row] = invNorm(rec.vector);
                        meta_slice = rec.meta;
                        taken = true;
                    }
                }
            } else {
                @memcpy(key_buf[self.prefix.len..][0..name.len], name);
                var copy = Copy{ .col = col, .store = self.store, .row = row, .seq = key.seq, .name = name };
                _ = self.store.readWithCallback(key_buf[0 .. self.prefix.len + name.len], &copy, Copy.take);
                if (copy.failed) |e| return e;
                if (copy.saw_escaped) slot.saw_escaped = true;
                taken = copy.taken;
                if (taken) meta_slice = col.rowMeta(row);
            }

            if (taken) {
                col.encode(row);
                _ = slot.scratch.reset(.retain_capacity);
                var pairs: std.ArrayList(filter.Pair) = .empty;
                if (slot.meta.parse(gpa, slot.scratch.allocator(), meta_slice, &pairs)) |_| {
                    self.staged[row] = .{ .at = slot.pairs.items.len, .len = @intCast(pairs.items.len), .slot = slot_no };
                    try slot.pairs.appendSlice(gpa, pairs.items);
                    continue;
                } else |e| switch (e) {
                    error.BadMetadata => col.rows.items[row].free(),
                    else => return e,
                }
            }
            // The record changed since the first pass, or its metadata cannot
            // be read: the row stays, empty, as a deleted one would. Its place
            // needs a vector all the same: the one just found, or nothing.
            var own_vec = col.rows.items[row].own_vec;
            if (!taken) {
                const blank = try newVector(dim);
                @memset(blank, 0);
                col.vecs.items[row] = blank.ptr;
                own_vec = true;
            }
            col.rows.items[row] = .{ .seq = key.seq, .own_vec = own_vec };
            col.inv_norms.items[row] = 0;
            @memset(col.codes.items[row * dim ..][0..dim], coarse.ZERO_CODE);
            col.factors.items[row] = .gone;
            slot.unusable += 1;
        }
    }

    /// Fallback path under the store's lock when an entry is not slab/snapshot-backed.
    const Copy = struct {
        col: *Collection,
        store: *Store,
        row: usize,
        seq: u64,
        name: []const u8,
        taken: bool = false,
        saw_escaped: bool = false,
        failed: ?anyerror = null,

        fn take(self: *Copy, value: []const u8) void {
            const col = self.col;
            const rec = decodeRecord(value) orelse return;
            if (rec.seq != self.seq or rec.vector.len != col.dim) return;
            if (std.mem.startsWith(u8, rec.doc, "\x01mpesc:")) self.saw_escaped = true;
            const stable = isStableBytes(self.store, value);
            var own: ?[]f32 = null;
            if (!stable) {
                const copy = copyVector(rec.vector) catch |e| {
                    self.failed = e;
                    return;
                };
                own = copy;
            }
            const blob = allocRowBlob(self.name, rec.meta) catch |e| {
                if (own) |o| dropVector(o);
                self.failed = e;
                return;
            };
            col.rows.items[self.row] = .{
                .blob = blob,
                .id_len = @intCast(self.name.len),
                .seq = rec.seq,
                .alive = true,
                .own_vec = own != null,
                .own_blob = true,
                .borrowed_rec = stable,
            };
            col.vecs.items[self.row] = if (own) |o| o.ptr else rec.vector.ptr;
            col.inv_norms.items[self.row] = invNorm(rec.vector);
            self.taken = true;
        }
    };

    fn afterRows(raw: *anyopaque, part: usize, _: usize) void {
        const self: *Fill = @ptrCast(@alignCast(raw));
        if (part == 0) {
            const col = self.col;
            for (col.rows.items, 0..) |*row, i| {
                if (row.alive) col.by_id.putAssumeCapacity(row.id(), @intCast(i));
            }
        } else self.mergeMetadata() catch |e| {
            self.post_failed[part] = e;
        };
    }

    /// One dictionary out of the threads' own, then the columns.
    fn mergeMetadata(self: *Fill) !void {
        const col = self.col;
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const maps = try arena.allocator().alloc(filter.Meta.Remap, self.slots.len);
        // Room for all of them at once, so no table is rebuilt between two.
        var total: filter.Meta.Size = .{};
        for (self.slots) |*slot| {
            const one = slot.meta.size();
            total = .{
                .strings = total.strings + one.strings,
                .numbers = total.numbers + one.numbers,
                .values = total.values + one.values,
                .string_bytes = total.string_bytes + one.string_bytes,
            };
        }
        try col.meta.reserve(gpa, total);
        for (self.slots, maps) |*slot, *map| map.* = try col.meta.absorb(gpa, arena.allocator(), &slot.meta);
        try col.meta.startRows(gpa, col.rows.items.len, col.rows.capacity);
        for (self.staged, 0..) |where, row| {
            if (where.len == 0) continue;
            col.meta.setRowMapped(row, self.slots[where.slot].pairs.items[where.at..][0..where.len], maps[where.slot]);
        }
    }
};

/// Reads the stored document of every live row into a lexical index, in two
/// parallel steps: the rows (tokenize), then the index's tables (assemble).
const Words = struct {
    col: *const Collection,
    store: *Store,
    prefix: []const u8,
    out: *lexicon.Index,
    builder: lexicon.Builder,
    /// One per thread: the document it is reading, out of the store's hands.
    docs: []Doc = &.{},

    const PART = 256;

    const Doc = struct {
        text: std.ArrayList(u8) align(64) = .empty,
        found: bool = false,
        failed: ?anyerror = null,

        /// Runs under the store's lock on one record: copies, and nothing else.
        fn take(self: *Doc, value: []const u8) void {
            const rec = decodeRecord(value) orelse return;
            self.text.clearRetainingCapacity();
            self.text.appendSlice(gpa, rec.doc) catch |e| {
                self.failed = e;
                return;
            };
            self.found = true;
        }
    };

    fn start(self: *Words) !void {
        self.docs = try gpa.alloc(Doc, self.builder.slots.len);
        for (self.docs) |*doc| doc.* = .{};
    }

    fn deinit(self: *Words) void {
        for (self.docs) |*doc| doc.text.deinit(gpa);
        gpa.free(self.docs);
        self.builder.deinit(gpa);
    }

    fn check(self: *const Words) !void {
        for (self.docs) |*doc| {
            if (doc.failed) |e| return e;
        }
    }

    fn rowsPart(raw: *anyopaque, part: usize, slot_no: usize) void {
        const self: *Words = @ptrCast(@alignCast(raw));
        const doc = &self.docs[slot_no];
        if (doc.failed != null) return;
        var key_buf: [MAX_KEY_LEN]u8 = undefined;
        @memcpy(key_buf[0..self.prefix.len], self.prefix);
        const rows = self.col.rows.items;
        for (part * PART..@min((part + 1) * PART, rows.len)) |i| {
            if (!rows[i].alive) continue;
            if (self.col.rowDoc(i)) |borrowed_doc| {
                self.builder.add(gpa, slot_no, @intCast(i), borrowed_doc) catch |e| {
                    doc.failed = e;
                    return;
                };
                continue;
            }
            const name = rows[i].id();
            @memcpy(key_buf[self.prefix.len..][0..name.len], name);
            doc.found = false;
            _ = self.store.readWithCallback(key_buf[0 .. self.prefix.len + name.len], doc, Doc.take);
            if (doc.failed != null) return;
            if (!doc.found) continue;
            self.builder.add(gpa, slot_no, @intCast(i), doc.text.items) catch |e| {
                doc.failed = e;
                return;
            };
        }
    }

    fn tablePart(raw: *anyopaque, part: usize, slot_no: usize) void {
        const self: *Words = @ptrCast(@alignCast(raw));
        self.builder.finishPart(gpa, self.out, part) catch |e| {
            self.docs[slot_no].failed = e;
        };
    }
};

// ---------------------------------------------------------------------------
// Registry: (store, namespace) -> collection
// ---------------------------------------------------------------------------

var registry_lock: compat.RwLock = .{};
var registry: std.StringHashMapUnmanaged(*Collection) = .empty;

pub fn acquire(store: *Store, ns: []const u8) !*Collection {
    var key_buf: [MAX_NS_LEN + 32]u8 = undefined;
    const key = try std.fmt.bufPrint(&key_buf, "{x}/{s}", .{ @intFromPtr(store), ns });

    registry_lock.lockShared();
    if (registry.get(key)) |col| {
        registry_lock.unlockShared();
        return col;
    }
    registry_lock.unlockShared();

    registry_lock.lock();
    defer registry_lock.unlock();
    if (registry.get(key)) |col| return col;

    const col = try gpa.create(Collection);
    errdefer gpa.destroy(col);
    const owned_ns = try gpa.dupe(u8, ns);
    errdefer gpa.free(owned_ns);
    const owned_key = try gpa.dupe(u8, key);
    errdefer gpa.free(owned_key);
    col.* = .{ .ns = owned_ns };
    try registry.put(gpa, owned_key, col);
    return col;
}

/// The collections of `store` the registry holds, in a slice of `a`'s.
/// Collections are only ever freed by `resetAll`.
pub fn collectionsOf(store: *Store, a: std.mem.Allocator) ![]*Collection {
    var prefix_buf: [32]u8 = undefined;
    const prefix = try std.fmt.bufPrint(&prefix_buf, "{x}/", .{@intFromPtr(store)});
    registry_lock.lockShared();
    defer registry_lock.unlockShared();
    var list: std.ArrayList(*Collection) = .empty;
    errdefer list.deinit(a);
    var it = registry.iterator();
    while (it.next()) |e| {
        if (std.mem.startsWith(u8, e.key_ptr.*, prefix)) try list.append(a, e.value_ptr.*);
    }
    return list.toOwnedSlice(a);
}

/// Drop every index. For tests, where stores come and go at the same address.
pub fn resetAll() void {
    registry_lock.lock();
    defer registry_lock.unlock();
    var it = registry.iterator();
    while (it.next()) |e| {
        const col = e.value_ptr.*;
        // A thread still indexing its documents or subspace must be done with it first.
        while (col.words_pending.load(.acquire) != 0) Futex.timedWait(&col.words_pending, 1, 10_000_000);
        while (col.sub_pending.load(.acquire) != 0) Futex.timedWait(&col.sub_pending, 1, 10_000_000);
        col.clear();
        gpa.free(col.ns);
        gpa.destroy(col);
        gpa.free(e.key_ptr.*);
    }
    registry.clearAndFree(gpa);
}

test "record round trip" {
    const vec = [_]f32{ 0.25, -1.0, 3.5 };
    const bytes = try encodeRecord(std.testing.allocator, 42, &vec, "{\"wing\":\"w\"}", "verbatim \x00 text");
    defer std.testing.allocator.free(bytes);
    const rec = decodeRecord(bytes).?;
    try std.testing.expectEqual(@as(u64, 42), rec.seq);
    try std.testing.expectEqual(@as(usize, 3), rec.vector.len);
    try std.testing.expectEqual(@as(f32, 3.5), rec.vector[2]);
    try std.testing.expectEqualStrings("{\"wing\":\"w\"}", rec.meta);
    try std.testing.expectEqualStrings("verbatim \x00 text", rec.doc);
    try std.testing.expect(decodeRecord(bytes[0 .. bytes.len - 1]) == null);
    try std.testing.expect(decodeRecord("short") == null);
}
