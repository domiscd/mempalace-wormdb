//! MemPalace domain for WormDB.
//!
//! One procedure per MemPalace storage-backend operation, so a backend call is
//! one WormWire EXEC round trip and the work happens next to the data:
//!
//!   mp_open      create / look up a collection        -> dim, count
//!   mp_count     live drawer count
//!   mp_upsert    write a batch (add | upsert)          one record per drawer
//!   mp_update    merge metadata / replace parts        existing ids only
//!   mp_get       ids / where / where_document, paged   stable insertion order
//!   mp_recent    newest first by a timestamp field     exact at any size
//!   mp_query     exact cosine top-k, filter first      many queries per call
//!   mp_lexical   BM25 over the documents' words        MemPalace's tokenizer
//!   mp_delete    by ids and/or where
//!   mp_facets    value counts of one metadata field
//!   mp_identity  read / write the embedder identity
//!   mp_drop      delete a collection
//!   mp_stats     index state, as JSON
//!   mp_flush     durability barrier; mp_checkpoint: snapshot + empty the WAL
//!   mp_retire    the server checkpoints if it should, then exits by itself
//!
//! A server that runs on folds its log into the snapshot by itself once the
//! log has grown long against the snapshot (`fold_while_running`).
//!   mp_ping      domain version and the data directory being served
//!   mp_tokens    the tokenizer's reading of a text, for parity checks
//!
//! Scalars travel as text arguments; ids, metadata, documents and vectors
//! travel packed in one binary argument (codec.zig). Errors start with a code
//! token the client maps to MemPalace's typed errors.

const std = @import("std");
const wormdb = @import("wormdb");
const coarse = @import("coarse.zig");
const codec = @import("codec.zig");
const filter = @import("filter.zig");
const index = @import("index.zig");
const jsonmerge = @import("jsonmerge.zig");
const kernel = @import("kernel.zig");
const lexicon = @import("lexicon.zig");
pub const pool = @import("pool.zig");
const stamp = @import("stamp.zig");
const subspace = @import("subspace.zig");

const Ctx = wormdb.procedures.context.Ctx;
const dom = wormdb.procedures.domain;
const Store = wormdb.storage.Store;
const Collection = index.Collection;

pub const VERSION = "0.2.0";

/// A page of `mp_get` or `mp_recent` stops growing here; the client asks for
/// the next page.
pub var response_budget: usize = 8 << 20;
/// WormWire frames are capped at 16 MiB.
const RESPONSE_LIMIT: usize = 15 << 20;

const INC_DOCS: u32 = 1;
const INC_META: u32 = 2;
const INC_EMB: u32 = 4;

// ---------------------------------------------------------------------------
// Argument and error helpers
// ---------------------------------------------------------------------------

fn failf(ctx: *Ctx, comptime fmt: []const u8, args: anytype) Ctx.Result {
    return .{ .err = std.fmt.allocPrint(ctx.allocator, fmt, args) catch "internal: out of memory" };
}

fn refuse(ctx: *Ctx, e: anyerror) Ctx.Result {
    return switch (e) {
        error.BadNamespace => ctx.err("bad_request: namespace must be 1-96 characters of [A-Za-z0-9._-]"),
        error.PermissionDenied => ctx.err("permission_denied"),
        error.UnsupportedFilter => ctx.err("unsupported_filter: unknown operator"),
        error.BadFilter => ctx.err("bad_request: filter is not valid JSON"),
        error.BadInteger => ctx.err("bad_request: expected an integer argument"),
        error.Truncated => ctx.err("bad_request: truncated binary argument"),
        else => failf(ctx, "internal: {s}", .{@errorName(e)}),
    };
}

fn intArg(ctx: *const Ctx, comptime T: type, i: usize, default: T) error{BadInteger}!T {
    const text = ctx.arg(i) orelse return default;
    if (text.len == 0) return default;
    return std.fmt.parseInt(T, text, 10) catch error.BadInteger;
}

fn textArg(ctx: *const Ctx, i: usize) []const u8 {
    return ctx.arg(i) orelse "";
}

const Access = enum { read, write, delete };

/// The collection named by argument 0, if the caller may use it that way.
fn collectionFor(ctx: *Ctx, access: Access) !*Collection {
    const ns = ctx.arg(0) orelse return error.BadNamespace;
    if (ns.len == 0 or ns.len > index.MAX_NS_LEN) return error.BadNamespace;
    for (ns) |c| switch (c) {
        'a'...'z', 'A'...'Z', '0'...'9', '.', '_', '-' => {},
        else => return error.BadNamespace,
    };
    var buf: [index.MAX_NS_LEN + 8]u8 = undefined;
    const prefix = try index.namespacePrefix(&buf, ns);
    const allowed = switch (access) {
        .read => ctx.permits(.get, prefix),
        .write => ctx.permits(.set, prefix),
        .delete => ctx.permits(.delete, prefix),
    };
    if (!allowed) return error.PermissionDenied;
    return index.acquire(ctx.store, ns);
}

fn validId(id: []const u8) bool {
    return id.len > 0 and id.len <= index.MAX_ID_LEN;
}

fn writeConfig(ctx: *Ctx, ns: []const u8, dim: u32) !void {
    var key_buf: [index.MAX_KEY_LEN]u8 = undefined;
    var val: [5]u8 = undefined;
    val[0] = 1;
    std.mem.writeInt(u32, val[1..5], dim, .little);
    try ctx.setDurable(try index.configKey(&key_buf, ns), &val);
}

/// True when the engine offers a durability barrier (`Ctx.flushDurable`,
/// proposed upstream in igorls/wormdb#104). Without it WormDB acknowledges a
/// write as soon as it is queued for the WAL writer thread.
pub const durable_ack = @hasDecl(Ctx, "flushDurable");

/// True when the engine can empty its WAL behind a snapshot (`Store.checkpoint`,
/// same patch). Upstream never truncates the WAL in sync_writes mode.
pub const can_checkpoint = @hasDecl(Store, "checkpoint");

/// Returns once everything this procedure wrote is on stable storage. A server
/// started with `--no-sync` asked for no fsync at all, so there the reply does
/// not wait: the write has been handed to the operating system, nothing more.
fn durable(ctx: *Ctx) !void {
    if (durable_ack and ctx.store.config.sync_writes) try ctx.flushDurable();
}

// ---------------------------------------------------------------------------
// Giving back the memory of records that left the store
//
// The index reads rows in place, out of the store's live slabs. A slab none
// of whose records is in the store any more can be freed (`Store.reclaimSlabs`)
// once nothing points into it. Readers point only at records that are in the
// store: a row that is replaced points at its new record, and a deleted row at
// zeros (`index.zerosFor`). A write points at a record it has just replaced
// until it updates the row, under its collection's lock. So the slabs are
// given back only when no write is under way; the first write that ends at a
// quiet moment does it.
// ---------------------------------------------------------------------------

/// True when the engine frees what nothing holds any more (`Store.reclaimSlabs`).
/// Without it every record ever written stays in memory until the server stops.
pub const can_reclaim = @hasDecl(Store, "reclaimSlabs");

var writes_under_way: std.atomic.Value(u32) = .init(0);
/// Held to start a write, and to give slabs back: never both at once.
var reclaim_lock: wormdb.core.compat.Mutex = .{};

fn beginWrite() void {
    reclaim_lock.lock();
    _ = writes_under_way.fetchAdd(1, .acq_rel);
    reclaim_lock.unlock();
}

fn endWrite() void {
    _ = writes_under_way.fetchSub(1, .acq_rel);
}

/// Run `body`, a procedure that replaces or deletes records, as a write.
fn asWrite(ctx: *Ctx, comptime body: anytype) !Ctx.Result {
    beginWrite();
    const result = body(ctx);
    endWrite();
    reclaimIfQuiet(ctx.store);
    evacuateIfSparse(ctx.store);
    return result;
}

/// Give back the slabs no record holds, unless a write is under way or
/// someone else is at it.
fn reclaimIfQuiet(store: *Store) void {
    if (comptime !can_reclaim) return;
    if (!reclaim_lock.tryLock()) return;
    defer reclaim_lock.unlock();
    if (writes_under_way.load(.acquire) != 0) return;
    _ = store.reclaimSlabs();
}

// A slab is freed only once none of its records is in the store. Records that
// stay, written among many that are replaced, would keep whole slabs of the
// replaced ones in memory. So when slabs that are mostly such leftovers add up
// to `evacuate_at`, the records left in them are moved into the slab being
// filled (the same bytes: nothing is logged), and the slabs freed.

/// True when the engine can move records out of mostly empty slabs.
pub const can_evacuate = @hasDecl(Store, "markSparseSlabs");

/// Bytes of replaced and deleted records, in slabs that also hold records
/// still in the store, at which those records are moved out.
pub var evacuate_at: usize = 64 << 20;

/// 1 while an evacuation started by a write runs.
var evacuating: std.atomic.Value(u32) = .init(0);

pub const Evacuated = struct {
    slabs: usize = 0,
    moved: usize = 0,
    /// The longest a collection's lock was waited for, and held.
    wait_ns: u64 = 0,
    held_ns: u64 = 0,
};

/// Move the records left in mostly empty slabs, and free those slabs. A write
/// of its own: no slab is freed while records are moved and the index is
/// pointed at where they went.
pub fn evacuate(store: *Store) !Evacuated {
    var out: Evacuated = .{};
    if (comptime !can_evacuate) return out;
    beginWrite();
    defer {
        endWrite();
        reclaimIfQuiet(store);
    }
    out.slabs = store.markSparseSlabs();
    if (out.slabs == 0) return out;
    defer store.unmarkSlabs();
    const ranges = try store.markedRanges(index.gpa);
    defer index.gpa.free(ranges);
    // First the records the index reads in place, collection by collection
    // under its lock; then the rest, which nobody reads in place.
    const cols = try index.collectionsOf(store, index.gpa);
    defer index.gpa.free(cols);
    for (cols) |col| {
        const done = try col.evacuate(store, ranges);
        out.moved += done.moved;
        out.wait_ns = @max(out.wait_ns, done.wait_ns);
        out.held_ns = @max(out.held_ns, done.held_ns);
    }
    out.moved += try store.evacuateMarked();
    return out;
}

/// Last step of a write, with no lock held: if slabs of leftovers have added
/// up, have them emptied by a thread of its own.
fn evacuateIfSparse(store: *Store) void {
    if (comptime !can_evacuate) return;
    if (store.sparseSlabBytes() < evacuate_at) return;
    if (retiring.load(.seq_cst)) return;
    if (evacuating.swap(1, .seq_cst) != 0) return;
    if (@import("builtin").single_threaded) {
        _ = evacuate(store) catch {};
        return doneEvacuating();
    }
    const thread = std.Thread.spawn(wormdb.core.compat.thread_start, evacuateInBackground, .{store}) catch return doneEvacuating();
    thread.detach();
}

fn evacuateInBackground(store: *Store) void {
    defer doneEvacuating();
    const compat = wormdb.core.compat;
    const started = compat.nowNs();
    if (evacuate(store)) |done| {
        if (done.slabs > 0) std.log.info("mempalace: {d} records moved out of {d} mostly empty slabs in {d:.1} ms (a collection lock waited for {d:.1} ms at most, held {d:.1} ms)", .{
            done.moved,                                              done.slabs,
            @as(f64, @floatFromInt(compat.nowNs() - started)) / 1e6, @as(f64, @floatFromInt(done.wait_ns)) / 1e6,
            @as(f64, @floatFromInt(done.held_ns)) / 1e6,
        });
    } else |e| std.log.err("mempalace: could not empty sparse slabs: {s}", .{@errorName(e)});
}

fn doneEvacuating() void {
    evacuating.store(0, .seq_cst);
    wormdb.core.compat.Futex.wake(&evacuating, std.math.maxInt(u32));
}

/// Returns once no evacuation started by a write is running. For whoever is
/// about to take the store away.
pub fn waitForEvacuation() void {
    while (evacuating.load(.seq_cst) != 0) wormdb.core.compat.Futex.timedWait(&evacuating, 1, 1_000_000);
}

/// Last step of a write procedure: `result` was produced under the collection
/// lock, which is released by now, so the wait for the fsync holds up neither
/// readers nor other writers, and concurrent writers share one fsync.
fn acknowledged(ctx: *Ctx, result: Ctx.Result) !Ctx.Result {
    switch (result) {
        .err => return result,
        else => {},
    }
    try durable(ctx);
    foldIfLong(ctx.store);
    return result;
}

/// `where` evaluated for every row at once, or null when there is no filter.
fn whereMask(a: std.mem.Allocator, col: *const Collection, where: ?filter.Node) !?[]const u8 {
    const node = where orelse return null;
    const mask = try a.alloc(u8, col.meta.rows);
    try filter.fillMask(a, &node, &col.meta, mask);
    return mask;
}

/// Reads verbatim documents back out of the store, one record at a time,
/// reusing one buffer.
const DocReader = struct {
    store: *Store,
    ns: []const u8,
    scratch: std.heap.ArenaAllocator,

    fn init(ctx: *Ctx, ns: []const u8) DocReader {
        return .{ .store = ctx.store, .ns = ns, .scratch = std.heap.ArenaAllocator.init(ctx.allocator) };
    }

    fn deinit(self: *DocReader) void {
        self.scratch.deinit();
    }

    /// The document stored under `id`. Valid until the next call.
    fn read(self: *DocReader, id: []const u8) ![]const u8 {
        _ = self.scratch.reset(.retain_capacity);
        var key_buf: [index.MAX_KEY_LEN]u8 = undefined;
        const key = try index.recordKey(&key_buf, self.ns, id);
        const value = (try self.store.getValueDupe(key, self.scratch.allocator())) orelse return "";
        const rec = index.decodeRecord(value) orelse return "";
        return rec.doc;
    }
};

/// Writes result rows: id, then the parts the caller asked to include.
const Emitter = struct {
    col: *const Collection,
    w: *codec.Writer,
    docs: *DocReader,
    flags: u32,

    fn row(self: *Emitter, idx: usize, known_doc: ?[]const u8) !void {
        const r = &self.col.rows.items[idx];
        try self.w.blob(r.id());
        if (self.flags & INC_META != 0) try self.w.blob(self.col.rowMeta(idx));
        if (self.flags & INC_DOCS != 0) try self.w.blob(known_doc orelse self.col.rowDoc(idx) orelse try self.docs.read(r.id()));
        if (self.flags & INC_EMB != 0) try self.w.floats(self.col.vector(idx));
    }

    /// Write `[blob id][f32 val]` followed by included parts in one pass (no memmove).
    fn rowWithFloat(self: *Emitter, idx: usize, val: f32, known_doc: ?[]const u8) !void {
        const r = &self.col.rows.items[idx];
        try self.w.blob(r.id());
        try self.w.int(u32, @bitCast(val));
        if (self.flags & INC_META != 0) try self.w.blob(self.col.rowMeta(idx));
        if (self.flags & INC_DOCS != 0) try self.w.blob(known_doc orelse self.col.rowDoc(idx) orelse try self.docs.read(r.id()));
        if (self.flags & INC_EMB != 0) try self.w.floats(self.col.vector(idx));
    }
};

/// Fast SIMD two-byte (first + last byte) substring search over raw document bytes.
fn simdContains(hay: []const u8, needle: []const u8) bool {
    if (needle.len == 0) return true;
    if (needle.len > hay.len) return false;
    if (needle.len == 1) return std.mem.indexOfScalar(u8, hay, needle[0]) != null;

    const first = needle[0];
    const last = needle[needle.len - 1];
    const span = needle.len - 1;
    const limit = hay.len - span;
    const V = @Vector(32, u8);
    const v_first: V = @splat(first);
    const v_last: V = @splat(last);
    var i: usize = 0;
    while (i + 32 <= limit) : (i += 32) {
        const a: V = hay[i..][0..32].*;
        const b: V = hay[i + span ..][0..32].*;
        var mask: u32 = @bitCast(@select(bool, a == v_first, b == v_last, @as(@Vector(32, bool), @splat(false))));
        while (mask != 0) : (mask &= mask - 1) {
            const off = i + @ctz(mask);
            if (needle.len == 2 or std.mem.eql(u8, hay[off + 1 .. off + span], needle[1..span])) return true;
        }
    }
    while (i < limit) : (i += 1) {
        if (hay[i] == first and hay[i + span] == last) {
            if (needle.len == 2 or std.mem.eql(u8, hay[i + 1 .. i + span], needle[1..span])) return true;
        }
    }
    return false;
}

/// Evaluate a `where_document` node using SIMD substring search.
fn matchesDocFast(node: *const filter.Node, doc: []const u8) bool {
    return switch (node.*) {
        .never => false,
        .doc_contains => |needle| simdContains(doc, needle),
        .all => |kids| for (kids) |*k| {
            if (!matchesDocFast(k, doc)) break false;
        } else true,
        .any => |kids| for (kids) |*k| {
            if (matchesDocFast(k, doc)) break true;
        } else false,
        .cmp => true,
    };
}

/// Extract a required `$contains` needle (at root or inside top-level `$and`)
/// for exact lexical posting-list pre-filtering.
fn extractRequiredNeedle(node: *const filter.Node) ?[]const u8 {
    return switch (node.*) {
        .doc_contains => |needle| needle,
        .all => |kids| blk: {
            var best: ?[]const u8 = null;
            for (kids) |*k| {
                if (extractRequiredNeedle(k)) |n| {
                    if (best == null or n.len > best.?.len) best = n;
                }
            }
            break :blk best;
        },
        else => null,
    };
}

// ---------------------------------------------------------------------------
// mp_open <ns> <create 0|1>  ->  [u32 dim][u64 count]
// mp_count <ns>              ->  [u64 count]
// ---------------------------------------------------------------------------

fn describe(ctx: *Ctx, col: *const Collection) !Ctx.Result {
    var w = codec.Writer.init(ctx.allocator);
    try w.int(u32, col.dim);
    try w.int(u64, col.liveCount());
    return .{ .value = w.slice() };
}

fn mpOpen(ctx: *Ctx) anyerror!Ctx.Result {
    const create = (intArg(ctx, u8, 1, 0) catch |e| return refuse(ctx, e)) != 0;
    const col = collectionFor(ctx, if (create) .write else .read) catch |e| return refuse(ctx, e);
    if (create) return acknowledged(ctx, try createLocked(ctx, col));
    try col.lockShared(ctx.store);
    defer col.lock.unlockShared();
    if (!col.exists) return ctx.err("not_found");
    return describe(ctx, col);
}

fn createLocked(ctx: *Ctx, col: *Collection) !Ctx.Result {
    try col.lockExclusive(ctx.store);
    defer col.lock.unlock();
    if (!col.exists) {
        try writeConfig(ctx, col.ns, col.dim);
        col.exists = true;
    }
    return describe(ctx, col);
}

fn mpCount(ctx: *Ctx) anyerror!Ctx.Result {
    const col = collectionFor(ctx, .read) catch |e| return refuse(ctx, e);
    try col.lockShared(ctx.store);
    defer col.lock.unlockShared();
    if (!col.exists) return ctx.err("not_found");
    var w = codec.Writer.init(ctx.allocator);
    try w.int(u64, col.liveCount());
    return .{ .value = w.slice() };
}

// ---------------------------------------------------------------------------
// mp_upsert <ns> <add|upsert> <batch>  ->  [u32 written][u64 count]
//
// batch: [u32 n][u32 dim] then n x ([blob id][blob metadata JSON][blob document][f32 * dim])
//
// The whole batch is checked (ids, dimension, duplicate ids for `add`,
// metadata JSON) before the first record is written.
// ---------------------------------------------------------------------------

const Item = struct {
    id: []const u8,
    meta: []const u8,
    doc: []const u8,
    vec: []align(1) const f32,
    built: index.Built = .{},
};

fn mpUpsert(ctx: *Ctx) anyerror!Ctx.Result {
    return acknowledged(ctx, try asWrite(ctx, upsertLocked));
}

fn upsertLocked(ctx: *Ctx) !Ctx.Result {
    const a = ctx.allocator;
    const col = collectionFor(ctx, .write) catch |e| return refuse(ctx, e);
    const mode = textArg(ctx, 1);
    const is_add = std.mem.eql(u8, mode, "add");
    if (!is_add and !std.mem.eql(u8, mode, "upsert")) return ctx.err("bad_request: mode must be add or upsert");

    var r = codec.Reader.init(textArg(ctx, 2));
    const n = r.int(u32) catch |e| return refuse(ctx, e);
    const dim = r.int(u32) catch |e| return refuse(ctx, e);
    if (n > 0 and dim == 0) return ctx.err("bad_request: embeddings must have at least one dimension");
    if (@as(u64, n) * 12 > r.buf.len) return ctx.err("bad_request: truncated binary argument");

    const items = try a.alloc(Item, n);
    for (items) |*it| {
        const id = r.blob() catch |e| return refuse(ctx, e);
        const meta = r.blob() catch |e| return refuse(ctx, e);
        const doc = r.blob() catch |e| return refuse(ctx, e);
        const vec = r.floats(dim) catch |e| return refuse(ctx, e);
        if (!validId(id)) return failf(ctx, "invalid_id: ids must be 1-{d} bytes", .{index.MAX_ID_LEN});
        it.* = .{ .id = id, .meta = meta, .doc = doc, .vec = vec };
    }
    if (!r.done()) return ctx.err("bad_request: trailing bytes after the batch");

    try col.lockExclusive(ctx.store);
    defer col.lock.unlock();
    if (!col.exists) return ctx.err("not_found");
    if (n > 0 and col.dim != 0 and col.dim != dim) {
        return failf(ctx, "dimension_mismatch: collection holds {d}-d embeddings, got {d}-d", .{ col.dim, dim });
    }

    // Pass 1: everything that can be refused, before anything is written.
    var built: usize = 0;
    var installed: usize = 0;
    defer for (items[installed..built]) |*it| it.built.free();

    var seen: std.StringHashMapUnmanaged(u64) = .empty;
    try seen.ensureTotalCapacity(a, n);
    for (items) |*it| {
        var seq: u64 = undefined;
        if (seen.get(it.id)) |earlier| {
            if (is_add) return failf(ctx, "duplicate_id: {s} appears twice in the batch", .{it.id});
            seq = earlier;
        } else {
            if (is_add and col.by_id.contains(it.id)) return failf(ctx, "duplicate_id: {s} already exists", .{it.id});
            seq = col.seqFor(it.id);
            seen.putAssumeCapacity(it.id, seq);
        }
        it.built = col.build(a, it.id, it.meta, seq, if (index.stable_writes) null else it.vec, index.stable_writes) catch |e| switch (e) {
            error.BadMetadata => return failf(ctx, "bad_metadata: metadata of {s} is not a JSON object", .{it.id}),
            else => return e,
        };
        built += 1;
    }

    // Pass 2: one durable record per drawer, then the index entry.
    if (n > 0 and col.dim == 0) {
        try writeConfig(ctx, col.ns, dim);
        col.dim = dim;
    }
    try col.reserve(n);
    var record: std.ArrayList(u8) = .empty;
    var words: lexicon.Scratch = .{};
    var key_buf: [index.MAX_KEY_LEN]u8 = undefined;
    for (items) |*it| {
        if (std.mem.startsWith(u8, it.doc, "\x01mpesc:")) col.has_escaped_docs = true;
        try index.writeRecord(&record, a, it.built.row.seq, it.vec, it.meta, it.doc);
        if (comptime index.stable_writes) {
            if (try ctx.setDurableStable(try index.recordKey(&key_buf, col.ns, it.id), record.items)) |stable| {
                it.built.row.blob = stable.key[stable.key.len - it.id.len ..];
                it.built.row.id_len = @intCast(it.id.len);
                it.built.row.own_blob = false;
                it.built.row.borrowed_rec = true;
                it.built.borrowed_vec = index.decodeRecord(stable.value).?.vector;
            } else {
                const blob = try index.allocRowBlob(it.id, it.meta);
                it.built.row.blob = blob;
                it.built.row.id_len = @intCast(it.id.len);
                it.built.row.own_blob = true;
                it.built.row.borrowed_rec = false;
                it.built.vec = try index.copyVector(it.vec);
            }
        } else {
            try ctx.setDurable(try index.recordKey(&key_buf, col.ns, it.id), record.items);
        }
        const idx = col.install(it.built);
        installed += 1;
        col.indexDocument(a, &words, idx, it.doc);
    }

    var w = codec.Writer.init(a);
    try w.int(u32, n);
    try w.int(u64, col.liveCount());
    return .{ .value = w.slice() };
}

// ---------------------------------------------------------------------------
// mp_update <ns> <parts> <batch>  ->  [u32 updated][u64 count]
//
// parts says what the batch carries for each id: metadata to merge (2), a new
// document (1), a new embedding (4).
// batch: [u32 n][u32 dim] then n x ([blob id], then each part carried, in this
//        order: [blob metadata JSON] [blob document] [f32 * dim])
//
// An id that does not exist is skipped: an update never creates a record. The
// metadata sent is merged into the stored object key by key (jsonmerge.zig);
// whatever the batch does not carry stays as stored, and the row keeps its
// place. Every entry is read against the records as they were before the call,
// and an id named twice gets its last entry. As with mp_upsert, the whole
// batch is checked before the first record is written.
// ---------------------------------------------------------------------------

const Change = struct {
    idx: u32,
    id: []const u8,
    meta: []const u8,
    doc: []const u8,
    vec: []align(1) const f32,
    built: index.Built = .{},
};

fn mpUpdate(ctx: *Ctx) anyerror!Ctx.Result {
    return acknowledged(ctx, try asWrite(ctx, updateLocked));
}

fn updateLocked(ctx: *Ctx) !Ctx.Result {
    const a = ctx.allocator;
    const col = collectionFor(ctx, .write) catch |e| return refuse(ctx, e);
    const parts = intArg(ctx, u32, 1, 0) catch |e| return refuse(ctx, e);
    if (parts == 0 or parts > (INC_DOCS | INC_META | INC_EMB)) {
        return ctx.err("bad_request: parts must name metadata, documents or embeddings");
    }
    const has_meta = parts & INC_META != 0;
    const has_doc = parts & INC_DOCS != 0;
    const has_vec = parts & INC_EMB != 0;

    var r = codec.Reader.init(textArg(ctx, 2));
    const n = r.int(u32) catch |e| return refuse(ctx, e);
    const dim = r.int(u32) catch |e| return refuse(ctx, e);
    if (has_vec and n > 0 and dim == 0) return ctx.err("bad_request: embeddings must have at least one dimension");
    if (@as(u64, n) * 4 > r.buf.len) return ctx.err("bad_request: truncated binary argument");

    const Entry = struct {
        id: []const u8,
        meta: []const u8 = "",
        doc: []const u8 = "",
        vec: []align(1) const f32 = &.{},
    };
    const entries = try a.alloc(Entry, n);
    for (entries) |*entry| {
        entry.* = .{ .id = r.blob() catch |e| return refuse(ctx, e) };
        if (has_meta) entry.meta = r.blob() catch |e| return refuse(ctx, e);
        if (has_doc) entry.doc = r.blob() catch |e| return refuse(ctx, e);
        if (has_vec) entry.vec = r.floats(dim) catch |e| return refuse(ctx, e);
    }
    if (!r.done()) return ctx.err("bad_request: trailing bytes after the batch");

    try col.lockExclusive(ctx.store);
    defer col.lock.unlock();
    if (!col.exists) return ctx.err("not_found");

    // Pass 1: the record each id that exists will hold. Nothing is written yet.
    var changes: std.ArrayList(Change) = .empty;
    try changes.ensureTotalCapacity(a, n);
    var installed: usize = 0;
    defer for (changes.items[installed..]) |*c| c.built.free();
    var slots: std.AutoHashMapUnmanaged(u32, u32) = .empty; // row -> its place in `changes`
    try slots.ensureTotalCapacity(a, n);

    var key_buf: [index.MAX_KEY_LEN]u8 = undefined;
    for (entries) |entry| {
        const idx = col.by_id.get(entry.id) orelse continue;
        if (has_vec and dim != col.dim) {
            return failf(ctx, "dimension_mismatch: collection holds {d}-d embeddings, got {d}-d", .{ col.dim, dim });
        }
        var old_meta: []const u8 = "";
        var old_doc: []const u8 = "";
        var old_vec: []align(1) const f32 = &.{};
        if (col.rows.items[idx].borrowed_rec) {
            old_meta = col.rowMeta(idx);
            old_doc = col.rowDoc(idx).?;
            old_vec = col.vector(idx);
        } else {
            const stored = (try ctx.store.getValueDupe(try index.recordKey(&key_buf, col.ns, entry.id), a)) orelse
                return failf(ctx, "internal: the record of {s} is missing from the store", .{entry.id});
            const rec = index.decodeRecord(stored) orelse
                return failf(ctx, "internal: the record of {s} is unreadable", .{entry.id});
            old_meta = rec.meta;
            old_doc = rec.doc;
            old_vec = rec.vector;
        }
        const meta = if (has_meta) jsonmerge.merge(a, old_meta, entry.meta) catch |e| switch (e) {
            error.BadMetadata => return failf(ctx, "bad_metadata: metadata of {s} is not a JSON object", .{entry.id}),
            else => return e,
        } else old_meta;
        var change = Change{
            .idx = idx,
            .id = entry.id,
            .meta = meta,
            .doc = if (has_doc) entry.doc else old_doc,
            .vec = if (has_vec) entry.vec else old_vec,
        };
        // Only a new embedding gets a copy (or borrows the store's immutable
        // live slab when `stable_writes` is active): a row whose vector stays
        // keeps it where it is.
        change.built = col.build(a, entry.id, meta, col.rows.items[idx].seq, if (has_vec and !index.stable_writes) entry.vec else null, index.stable_writes) catch |e| switch (e) {
            error.BadMetadata => return failf(ctx, "bad_metadata: metadata of {s} is not a JSON object", .{entry.id}),
            else => return e,
        };
        const slot = slots.getOrPutAssumeCapacity(idx);
        if (slot.found_existing) {
            const earlier = &changes.items[slot.value_ptr.*];
            earlier.built.free();
            earlier.* = change;
        } else {
            slot.value_ptr.* = @intCast(changes.items.len);
            changes.appendAssumeCapacity(change);
        }
    }

    // Pass 2: one durable record per drawer, then its index entry in place.
    var record: std.ArrayList(u8) = .empty;
    var words: lexicon.Scratch = .{};
    for (changes.items) |*c| {
        if (std.mem.startsWith(u8, c.doc, "\x01mpesc:")) col.has_escaped_docs = true;
        try index.writeRecord(&record, a, c.built.row.seq, c.vec, c.meta, c.doc);
        if (comptime index.stable_writes) {
            if (try ctx.setDurableStable(try index.recordKey(&key_buf, col.ns, c.id), record.items)) |stable| {
                c.built.row.blob = stable.key[stable.key.len - c.id.len ..];
                c.built.row.id_len = @intCast(c.id.len);
                c.built.row.own_blob = false;
                c.built.row.borrowed_rec = true;
                c.built.borrowed_vec = index.decodeRecord(stable.value).?.vector;
                c.built.vec_changed = has_vec;
            } else {
                const blob = try index.allocRowBlob(c.id, c.meta);
                c.built.row.blob = blob;
                c.built.row.id_len = @intCast(c.id.len);
                c.built.row.own_blob = true;
                c.built.row.borrowed_rec = false;
                // A vector the row reads in the record just replaced is copied
                // too: that record's bytes may be given back (`reclaimIfQuiet`).
                if (has_vec or !col.rows.items[c.idx].own_vec) c.built.vec = try index.copyVector(c.vec);
            }
        } else {
            try ctx.setDurable(try index.recordKey(&key_buf, col.ns, c.id), record.items);
        }
        _ = col.install(c.built);
        installed += 1;
        if (has_doc) col.indexDocument(a, &words, c.idx, c.doc);
    }

    var w = codec.Writer.init(a);
    try w.int(u32, @intCast(changes.items.len));
    try w.int(u64, col.liveCount());
    return .{ .value = w.slice() };
}

// ---------------------------------------------------------------------------
// mp_get <ns> <include> <limit> <offset> <cursor> <where> <where_document> <ids>
//   ->  [u32 n][u8 more][u64 next_cursor][u32 dim] then n rows
//
// ids: empty, or [u32 n] x [blob id]. Without ids, rows come back in insertion
// order and `cursor` is the sequence number of the last row already received;
// with ids they come back in request order and `cursor` is how many ids were
// already consumed. `more` = 1 means the page hit the size budget: ask again
// with next_cursor (and offset 0, limit reduced by n).
// ---------------------------------------------------------------------------

fn mpGet(ctx: *Ctx) anyerror!Ctx.Result {
    const a = ctx.allocator;
    const col = collectionFor(ctx, .read) catch |e| return refuse(ctx, e);
    const flags = intArg(ctx, u32, 1, 0) catch |e| return refuse(ctx, e);
    const limit_arg = intArg(ctx, i64, 2, -1) catch |e| return refuse(ctx, e);
    const limit: u64 = if (limit_arg < 0) std.math.maxInt(u64) else @intCast(limit_arg);
    const offset = intArg(ctx, u64, 3, 0) catch |e| return refuse(ctx, e);
    const cursor = intArg(ctx, u64, 4, 0) catch |e| return refuse(ctx, e);
    const ids_blob = textArg(ctx, 7);

    try col.lockShared(ctx.store);
    defer col.lock.unlockShared();
    if (!col.exists) return ctx.err("not_found");

    const where = filter.compileWhere(a, &col.meta, textArg(ctx, 5)) catch |e| return refuse(ctx, e);
    const where_doc = filter.compileWhereDocument(a, textArg(ctx, 6)) catch |e| return refuse(ctx, e);

    var w = codec.Writer.init(a);
    try w.int(u32, 0); // n, patched below
    try w.int(u8, 0); // more
    try w.int(u64, 0); // next_cursor
    try w.int(u32, col.dim);

    var docs = DocReader.init(ctx, col.ns);
    defer docs.deinit();
    var emit = Emitter{ .col = col, .w = &w, .docs = &docs, .flags = flags };

    var page = Page{ .limit = limit, .offset = offset, .next_cursor = cursor };
    const rows = col.rows.items;

    if (ids_blob.len > 0) {
        var ir = codec.Reader.init(ids_blob);
        const n_ids = ir.int(u32) catch |e| return refuse(ctx, e);
        var pos: u64 = 0;
        while (pos < n_ids) : (pos += 1) {
            const id = ir.blob() catch |e| return refuse(ctx, e);
            if (pos < cursor) continue;
            if (page.full()) break;
            const idx = col.by_id.get(id) orelse continue;
            if (!try page.take(&emit, idx, where, where_doc, pos + 1)) break;
        }
    } else {
        const mask = try whereMask(a, col, where);
        // Exact lexical pre-filter for `$contains` when the lexical index is ready
        // and no document uses `\x01mpesc:` escaping.
        var lex_cands: ?[]const u32 = null;
        if (where_doc) |*wd| {
            if (col.lex.ready and !col.has_escaped_docs) {
                if (extractRequiredNeedle(wd)) |needle| {
                    lex_cands = try col.lex.candidateRowsForNeedle(a, needle);
                }
            }
        }
        if (lex_cands) |cands| {
            const first = col.firstAfter(cursor);
            for (cands) |row_idx| {
                const i: usize = row_idx;
                if (i < first) continue;
                if (mask) |m| {
                    if (m[i] == 0) continue;
                }
                if (!rows[i].alive) continue;
                if (page.full()) break;
                if (!try page.take(&emit, i, null, where_doc, rows[i].seq)) break;
            }
        } else if (where_doc != null and rows.len - col.firstAfter(cursor) >= 8192 and pool.slots() > 1) {
            // Parallel windowed `$contains` scan over immutable borrowed documents:
            // fans out across cores while emitting matches in exact sequence order.
            const wd = &where_doc.?;
            var win_start = col.firstAfter(cursor);
            var fallback = false;
            var doc_scan = DocScan{
                .col = col,
                .mask = mask,
                .wd = wd,
            };
            defer doc_scan.deinit();
            while (win_start < rows.len and !page.full() and !page.more) {
                const win_end = @min(win_start + DocScan.WIN_ROWS, rows.len);
                const n_chunks = (win_end - win_start + DocScan.CHUNK_ROWS - 1) / DocScan.CHUNK_ROWS;
                const need_rem: usize = @intCast(@min(
                    @as(u64, DocScan.CHUNK_ROWS),
                    (page.offset -| page.skipped) +| (page.limit -| page.emitted),
                ));
                doc_scan.reset(win_start, win_end, need_rem);
                pool.run(&doc_scan, DocScan.part, n_chunks);
                if (doc_scan.fallback.load(.monotonic) != 0) {
                    fallback = true;
                    break;
                }
                for (0..n_chunks) |ci| {
                    for (doc_scan.matches[ci].items) |row_idx| {
                        const r_idx: usize = row_idx;
                        if (page.full()) break;
                        if (!try page.takeKnown(&emit, r_idx, col.rowDoc(r_idx).?, rows[r_idx].seq)) break;
                    }
                    if (page.full() or page.more) break;
                }
                win_start = win_end;
            }
            if (fallback) {
                var i = win_start;
                while (i < rows.len) : (i += 1) {
                    if (mask) |m| {
                        if (m[i] == 0) continue;
                    }
                    if (!rows[i].alive) continue;
                    if (page.full()) break;
                    if (!try page.take(&emit, i, null, where_doc, rows[i].seq)) break;
                }
            }
        } else {
            var i = col.firstAfter(cursor);
            while (i < rows.len) : (i += 1) {
                if (mask) |m| {
                    if (m[i] == 0) continue;
                }
                if (!rows[i].alive) continue;
                if (page.full()) break;
                if (!try page.take(&emit, i, null, where_doc, rows[i].seq)) break;
            }
        }
    }

    w.patchInt(u32, 0, page.emitted);
    w.patchInt(u8, 4, @intFromBool(page.more));
    w.patchInt(u64, 5, page.next_cursor);
    return .{ .value = w.slice() };
}

// ---------------------------------------------------------------------------
// mp_meta_array <ns> <cursor> <where>
//   -> [u32 n][u8 more][u64 next_cursor][u32 dim] followed by raw JSON array `[{...},...]`
//
// Fast bulk metadata transfer for `get_all_metadata`: emits one JSON array
// directly from zero-copy row metadata so Python parses the whole page in a
// single C `json.loads` call without per-row framing or a 100k Python loop.
// ---------------------------------------------------------------------------
fn mpMetaArray(ctx: *Ctx) anyerror!Ctx.Result {
    const a = ctx.allocator;
    const col = collectionFor(ctx, .read) catch |e| return refuse(ctx, e);
    const cursor = intArg(ctx, u64, 1, 0) catch |e| return refuse(ctx, e);

    try col.lockShared(ctx.store);
    defer col.lock.unlockShared();
    if (!col.exists) return ctx.err("not_found");

    const where = filter.compileWhere(a, &col.meta, textArg(ctx, 2)) catch |e| return refuse(ctx, e);
    const mask = try whereMask(a, col, where);
    const rows = col.rows.items;

    var w = codec.Writer.init(a);
    const first_row = col.firstAfter(cursor);
    const est_bytes = @min(response_budget + 1024, (rows.len -| first_row) * 96 + 64);
    try w.list.ensureTotalCapacity(a, est_bytes);
    try w.int(u32, 0); // n
    try w.int(u8, 0); // more
    try w.int(u64, cursor); // next_cursor
    try w.int(u32, col.dim);
    try w.list.append(a, '[');

    var emitted: u32 = 0;
    var more = false;
    var next_cursor = cursor;
    var i = first_row;
    while (i < rows.len) : (i += 1) {
        if (mask) |m| {
            if (m[i] == 0) continue;
        }
        if (!rows[i].alive) continue;
        if (w.len() >= response_budget) {
            more = true;
            break;
        }
        if (emitted > 0) try w.list.append(a, ',');
        const mjson = col.rowMeta(i);
        try w.list.appendSlice(a, if (mjson.len > 0) mjson else "{}");
        emitted += 1;
        next_cursor = rows[i].seq;
    }
    try w.list.append(a, ']');

    w.patchInt(u32, 0, emitted);
    w.patchInt(u8, 4, @intFromBool(more));
    w.patchInt(u64, 5, next_cursor);
    return .{ .value = w.slice() };
}

const Page = struct {
    limit: u64,
    offset: u64,
    next_cursor: u64,
    skipped: u64 = 0,
    emitted: u32 = 0,
    more: bool = false,

    fn full(self: *const Page) bool {
        return self.emitted >= self.limit;
    }

    /// Filter, skip or emit one row. False means the page is out of room.
    fn take(
        self: *Page,
        emit: *Emitter,
        idx: usize,
        where: ?filter.Node,
        where_doc: ?filter.Node,
        cursor_after: u64,
    ) !bool {
        const row = &emit.col.rows.items[idx];
        var doc: ?[]const u8 = null;
        if (where) |*node| {
            if (!filter.matches(node, &emit.col.meta, idx, null)) return true;
        }
        if (where_doc) |*node| {
            const d = emit.col.rowDoc(idx) orelse try emit.docs.read(row.id());
            if (!matchesDocFast(node, d)) return true;
            doc = d;
        }
        if (self.skipped < self.offset) {
            self.skipped += 1;
            // Skipped rows are behind the client for good: a later page must
            // not count them again.
            self.next_cursor = cursor_after;
            return true;
        }
        if (emit.w.len() >= response_budget) {
            self.more = true;
            return false;
        }
        try emit.row(idx, doc);
        self.emitted += 1;
        self.next_cursor = cursor_after;
        return true;
    }

    /// Emit a row whose document already matched `where_doc` in `DocScan`.
    fn takeKnown(self: *Page, emit: *Emitter, idx: usize, doc: []const u8, cursor_after: u64) !bool {
        if (self.skipped < self.offset) {
            self.skipped += 1;
            self.next_cursor = cursor_after;
            return true;
        }
        if (emit.w.len() >= response_budget) {
            self.more = true;
            return false;
        }
        try emit.row(idx, doc);
        self.emitted += 1;
        self.next_cursor = cursor_after;
        return true;
    }
};

/// Parallel windowed document substring scanner for pre-lexical `mp_get`.
const DocScan = struct {
    const CHUNKS: usize = 16;
    const CHUNK_ROWS: usize = 2048;
    const WIN_ROWS: usize = CHUNKS * CHUNK_ROWS;

    col: *const Collection,
    mask: ?[]const u8,
    wd: *const filter.Node,
    win_start: usize = 0,
    win_end: usize = 0,
    cap_per_chunk: usize = CHUNK_ROWS,
    matches: [CHUNKS]std.ArrayList(u32) = @splat(.empty),
    fallback: std.atomic.Value(u8) = .init(0),

    fn reset(self: *DocScan, start: usize, end: usize, cap: usize) void {
        self.win_start = start;
        self.win_end = end;
        self.cap_per_chunk = cap;
        self.fallback.store(0, .monotonic);
        for (&self.matches) |*m| m.clearRetainingCapacity();
    }

    fn deinit(self: *DocScan) void {
        for (&self.matches) |*m| m.deinit(std.heap.c_allocator);
    }

    fn part(raw: *anyopaque, p: usize, _: usize) void {
        const self: *DocScan = @ptrCast(@alignCast(raw));
        if (self.fallback.load(.monotonic) != 0) return;
        const lo = self.win_start + p * CHUNK_ROWS;
        const hi = @min(lo + CHUNK_ROWS, self.win_end);
        const rows = self.col.rows.items;
        const mask = self.mask;
        const cap = self.cap_per_chunk;
        var out = &self.matches[p];
        for (lo..hi) |i| {
            if (mask) |m| {
                if (m[i] == 0) continue;
            }
            if (!rows[i].alive) continue;
            const d = self.col.rowDoc(i) orelse {
                self.fallback.store(1, .monotonic);
                return;
            };
            if (matchesDocFast(self.wd, d)) {
                out.append(std.heap.c_allocator, @intCast(i)) catch {
                    self.fallback.store(1, .monotonic);
                    return;
                };
                if (out.items.len >= cap) break;
            }
        }
    }
};

// ---------------------------------------------------------------------------
// mp_query <ns> <include> <k> <where> <where_document> <queries>
//   ->  [u32 nq][u32 dim] then per query [u32 n] x ([blob id][f32 distance] + included parts)
//
// queries: [u32 nq][u32 dim][f32 * nq * dim]
//
// Exact cosine distance over the collection's vectors, read where they are
// kept (index.zig). The filter runs first, over metadata parsed at write time,
// so a filtered query scores only the rows that can be returned. No cap on k.
//
// A large scan is done in two steps: the one-byte copies of the rows first,
// which name the few rows that can be in the answer, then the floats of those
// rows only (coarse.zig). The answer is the full scan's, to the last bit.
// ---------------------------------------------------------------------------

const Hit = struct { sim: f32, idx: u32 };

/// True when `a` ranks below `b`: lower similarity, or the later row on a tie.
inline fn worse(a: Hit, b: Hit) bool {
    return a.sim < b.sim or (a.sim == b.sim and a.idx > b.idx);
}

fn better(_: void, a: Hit, b: Hit) bool {
    return worse(b, a);
}

/// Bounded heap whose root is the worst hit kept so far.
/// Uses hole-sifting (1 write per level) and direct min-heap extraction.
const TopK = struct {
    items: []Hit,
    len: usize = 0,

    inline fn offer(self: *TopK, hit: Hit) void {
        const heap = self.items;
        if (self.len == heap.len) {
            if (self.len == 0 or !worse(heap[0], hit)) return;
            self.siftDownReplace(hit);
            return;
        }
        var i = self.len;
        self.len += 1;
        while (i > 0) {
            const parent = (i - 1) / 2;
            if (!worse(hit, heap[parent])) break;
            heap[i] = heap[parent];
            i = parent;
        }
        heap[i] = hit;
    }

    inline fn siftDownReplace(self: *TopK, item: Hit) void {
        const heap = self.items;
        const n = self.len;
        var i: usize = 0;
        while (true) {
            const l = 2 * i + 1;
            if (l >= n) break;
            const r = l + 1;
            const child = if (r < n and worse(heap[r], heap[l])) r else l;
            if (!worse(heap[child], item)) break;
            heap[i] = heap[child];
            i = child;
        }
        heap[i] = item;
    }

    fn sorted(self: *TopK) []Hit {
        const hits = self.items[0..self.len];
        var end = self.len;
        while (end > 1) {
            end -= 1;
            const last = hits[end];
            hits[end] = hits[0];
            var i: usize = 0;
            while (true) {
                const l = 2 * i + 1;
                if (l >= end) break;
                const r = l + 1;
                const child = if (r < end and worse(hits[r], hits[l])) r else l;
                if (!worse(hits[child], last)) break;
                hits[i] = hits[child];
                i = child;
            }
            hits[i] = last;
        }
        return hits;
    }
};

const PREFETCH_AHEAD = 8;

inline fn prefetchRow(row: [*]align(1) const f32, dim: usize) void {
    const bytes: [*]const u8 = @ptrCast(row);
    var off: usize = 0;
    while (off < dim * @sizeOf(f32)) : (off += 64) @prefetch(bytes + off, .{});
}

/// Floats scored per claimed part of a parallel scan (~256 KiB of vectors,
/// balancing cores cleanly even on medium shortlists like k=500).
pub var scan_chunk_floats: usize = 1 << 16;

/// A scan at least this large (rows x dimensions) is split across the helper
/// pool; below it, waking other threads costs more than it saves.
pub var parallel_min_floats: usize = 1 << 18;

/// One query's pass over every row, or over the rows a filter left.
const Scan = struct {
    query: []const f32,
    /// Where each row's vector is (`Collection.vecs`).
    vecs: []const [*]align(1) const f32,
    inv_norms: []const f32,
    dim: usize,
    candidates: ?[]const u32,
    total: usize,
    chunk: usize,
    tops: []TopK,

    fn part(raw: *anyopaque, p: usize, slot: usize) void {
        const self: *Scan = @ptrCast(@alignCast(raw));
        const lo = p * self.chunk;
        // Work on a copy of the heap header: the slots' headers sit side by
        // side in memory and would otherwise share cache lines across cores.
        var top = self.tops[slot];
        self.range(&top, lo, @min(lo + self.chunk, self.total));
        self.tops[slot] = top;
    }

    fn range(self: *const Scan, top: *TopK, lo: usize, hi: usize) void {
        const dim = self.dim;
        const vecs = self.vecs;
        const inv = self.inv_norms;
        const q = self.query;
        // 4-way batched exact dot product: loads `q` once per 4 rows and overlaps
        // 4 cache-miss streams with bit-identical IEEE-754 order to `kernel.dot`.
        if (self.candidates) |c| {
            var j = lo;
            while (j + 4 <= hi) : (j += 4) {
                if (j + PREFETCH_AHEAD + 3 < c.len) {
                    inline for (0..4) |k| prefetchRow(vecs[c[j + PREFETCH_AHEAD + k]], dim);
                }
                const r0 = c[j];
                const r1 = c[j + 1];
                const r2 = c[j + 2];
                const r3 = c[j + 3];
                const dots = kernel.dotBatch4(q, .{
                    vecs[r0][0..dim],
                    vecs[r1][0..dim],
                    vecs[r2][0..dim],
                    vecs[r3][0..dim],
                });
                top.offer(.{ .sim = dots[0] * inv[r0], .idx = r0 });
                top.offer(.{ .sim = dots[1] * inv[r1], .idx = r1 });
                top.offer(.{ .sim = dots[2] * inv[r2], .idx = r2 });
                top.offer(.{ .sim = dots[3] * inv[r3], .idx = r3 });
            }
            while (j < hi) : (j += 1) {
                const idx = c[j];
                const sim = kernel.dot(q, vecs[idx][0..dim]) * inv[idx];
                top.offer(.{ .sim = sim, .idx = idx });
            }
        } else {
            var idx = lo;
            while (idx + 4 <= hi) : (idx += 4) {
                if (idx + PREFETCH_AHEAD + 3 < vecs.len) {
                    inline for (0..4) |k| prefetchRow(vecs[idx + PREFETCH_AHEAD + k], dim);
                }
                const dots = kernel.dotBatch4(q, .{
                    vecs[idx][0..dim],
                    vecs[idx + 1][0..dim],
                    vecs[idx + 2][0..dim],
                    vecs[idx + 3][0..dim],
                });
                inline for (0..4) |k| {
                    top.offer(.{ .sim = dots[k] * inv[idx + k], .idx = @intCast(idx + k) });
                }
            }
            while (idx < hi) : (idx += 1) {
                const sim = kernel.dot(q, vecs[idx][0..dim]) * inv[idx];
                top.offer(.{ .sim = sim, .idx = @intCast(idx) });
            }
        }
    }
};

fn mpQuery(ctx: *Ctx) anyerror!Ctx.Result {
    const a = ctx.allocator;
    const col = collectionFor(ctx, .read) catch |e| return refuse(ctx, e);
    const flags = intArg(ctx, u32, 1, 0) catch |e| return refuse(ctx, e);
    const k = intArg(ctx, u32, 2, 10) catch |e| return refuse(ctx, e);

    var qr = codec.Reader.init(textArg(ctx, 5));
    const nq = qr.int(u32) catch |e| return refuse(ctx, e);
    const qdim = qr.int(u32) catch |e| return refuse(ctx, e);
    const q_total = std.math.mul(usize, nq, qdim) catch return ctx.err("bad_request: query batch too large");
    const q_all = qr.floats(q_total) catch |e| return refuse(ctx, e);
    if (!qr.done()) return ctx.err("bad_request: trailing bytes after the queries");

    try col.lockShared(ctx.store);
    defer col.lock.unlockShared();
    if (!col.exists) return ctx.err("not_found");

    const where = filter.compileWhere(a, &col.meta, textArg(ctx, 3)) catch |e| return refuse(ctx, e);
    const where_doc = filter.compileWhereDocument(a, textArg(ctx, 4)) catch |e| return refuse(ctx, e);

    var w = codec.Writer.init(a);
    try w.int(u32, nq);
    try w.int(u32, col.dim);

    const rows = col.rows.items;
    if (nq > 0 and col.dim != 0 and qdim != col.dim) {
        return failf(ctx, "dimension_mismatch: collection holds {d}-d embeddings, got {d}-d", .{ col.dim, qdim });
    }
    if (col.liveCount() == 0 or k == 0 or nq == 0) {
        for (0..nq) |_| try w.int(u32, 0);
        return .{ .value = w.slice() };
    }

    var docs = DocReader.init(ctx, col.ns);
    defer docs.deinit();

    // Filter first. Null means "every row".
    var candidates: ?[]const u32 = null;
    if (where != null or where_doc != null) candidates = try eligible(a, col, where, where_doc, &docs);
    const live = if (candidates) |c| c.len else col.liveCount();
    const dim: usize = col.dim;
    const keep = @min(@as(usize, k), live);

    // Lazily build the adaptive 32-d orthonormal subspace index in the background
    // on the first query once the collection is large enough.
    if (!col.sub.attempted and col.liveCount() >= subspace.MIN_ROWS and col.dim >= subspace.MIN_DIM) {
        col.buildSubspaceInBackground();
    }

    // Tier 1 (32-d subspace, 40 B/row) and Tier 2 (full-dim coarse, dim B/row).
    // Respect `coarse.min_rows` as the master switch so parity tests forcing a
    // full exact scan (`coarse.min_rows = maxInt`) bypass both tiers.
    const sub_active = col.sub.ready and coarse.min_rows <= live and subspace.Search.worthIt(live, keep);
    const first_pass = coarse.Search.worthIt(live, keep);
    const any_prefilter = sub_active or first_pass;
    if (candidates == null and col.dead > 0 and !any_prefilter) candidates = try eligible(a, col, null, null, &docs);
    const total = if (candidates) |c| c.len else rows.len;

    // A scan worth waking other cores for gets one heap per thread; the
    // ranking is a total order, so merging them gives the serial answer.
    const fan_out = total * dim >= parallel_min_floats and pool.slots() > 1;
    const tops = try a.alloc(TopK, if (fan_out) pool.slots() else 1);
    const heaps = try a.alloc(Hit, keep * tops.len);
    const query = try a.alloc(f32, qdim);
    var scan = Scan{
        .query = query,
        .vecs = col.vecs.items,
        .inv_norms = col.inv_norms.items,
        .dim = dim,
        .candidates = candidates,
        .total = total,
        .chunk = @max(1, scan_chunk_floats / dim),
        .tops = tops,
    };
    var emit = Emitter{ .col = col, .w = &w, .docs = &docs, .flags = flags };

    // Tier 1: 32-d orthonormal subspace search (40 B/row, L3-resident).
    var sub_search: ?subspace.Search = null;
    if (sub_active) sub_search = try subspace.Search.init(a, &col.sub, candidates, total, keep, nq);
    defer if (sub_search) |*s| s.deinit();

    // Tier 2: full-dim coarse search (lazily initialized if Tier 1 is inactive or misses a query).
    var search: ?coarse.Search = null;
    if (!sub_active and first_pass) {
        search = try coarse.Search.init(a, col.codes.items, col.factors.items, dim, candidates, total, keep, nq);
    }
    defer if (search) |*s| s.deinit();

    const group: usize = if (sub_search) |*s| s.group else if (search) |*s| s.group else 1;
    const sub_prepared = try a.alloc(subspace.Query, if (sub_active) group else 0);
    const sub_place = try a.alloc(?usize, if (sub_active) group else 0);
    const qstride = dim * coarse.QUERY_CODE_STRIDE;
    var query_codes: []coarse.QueryCode = &.{};
    var prepared: []coarse.Query = &.{};
    var place: []?usize = &.{};
    if (!sub_active and first_pass) {
        query_codes = try a.alloc(coarse.QueryCode, group * qstride);
        prepared = try a.alloc(coarse.Query, group);
        place = try a.alloc(?usize, group);
    }

    var done: usize = 0;
    while (done < nq) : (done += group) {
        const batch = @min(group, nq - done);
        var coarse_ran = false;

        if (sub_search) |*ss| {
            var sub_fit: usize = 0;
            var sub_miss: usize = 0;
            for (sub_place[0..batch], done..) |*at, qi| {
                at.* = null;
                sub_prepared[sub_fit] = col.sub.prepare(q_all[qi * dim ..][0..dim]) orelse {
                    sub_miss += 1;
                    continue;
                };
                at.* = sub_fit;
                sub_fit += 1;
            }
            if (sub_fit > 0) ss.run(sub_prepared[0..sub_fit]);

            // Any out-of-subspace query falls back seamlessly to Tier 2 `coarse.Search`.
            if (sub_miss > 0 and first_pass) {
                if (search == null) {
                    search = try coarse.Search.init(a, col.codes.items, col.factors.items, dim, candidates, total, keep, nq);
                    query_codes = try a.alloc(coarse.QueryCode, group * qstride);
                    prepared = try a.alloc(coarse.Query, group);
                    place = try a.alloc(?usize, group);
                }
                var fit: usize = 0;
                for (place[0..batch], sub_place[0..batch], done..) |*cat, sat, qi| {
                    cat.* = null;
                    if (sat != null) continue;
                    prepared[fit] = coarse.prepare(q_all[qi * dim ..][0..dim], query_codes[fit * qstride ..][0..qstride]) orelse continue;
                    cat.* = fit;
                    fit += 1;
                }
                if (fit > 0) {
                    search.?.run(prepared[0..fit]);
                    coarse_ran = true;
                }
            }
        } else if (search) |*s| {
            var fit: usize = 0;
            for (place[0..batch], done..) |*at, qi| {
                at.* = null;
                prepared[fit] = coarse.prepare(q_all[qi * dim ..][0..dim], query_codes[fit * qstride ..][0..qstride]) orelse continue;
                at.* = fit;
                fit += 1;
            }
            s.run(prepared[0..fit]);
            coarse_ran = true;
        }

        for (0..batch) |g| {
            const qi = done + g;
            @memcpy(std.mem.sliceAsBytes(query), std.mem.sliceAsBytes(q_all[qi * dim ..][0..dim]));
            const inv_q = index.invNorm(query);

            var short: ?[]const u32 = null;
            if (sub_search) |*ss| {
                if (sub_place[g]) |at| {
                    if (try ss.shortlist(a, at)) |sub_list| {
                        short = sub_list;
                        // If Tier 1 left a large shortlist on a borderline query, narrow it
                        // further with a targeted Tier 2 `coarse.Search` over `sub_list`!
                        if (sub_list.len > @max(keep * 8, 512) and coarse.Search.worthIt(sub_list.len, keep)) {
                            const cq_buf = try a.alloc(coarse.QueryCode, qstride);
                            if (coarse.prepare(query, cq_buf)) |cq| {
                                var refine = try coarse.Search.init(a, col.codes.items, col.factors.items, dim, sub_list, sub_list.len, keep, 1);
                                defer refine.deinit();
                                const cqs = [_]coarse.Query{cq};
                                refine.run(&cqs);
                                if (try refine.shortlist(a, 0)) |refined| short = refined;
                            }
                        }
                    }
                }
            }
            if (short == null and coarse_ran) {
                if (search) |*s| {
                    if (place[g]) |at| short = try s.shortlist(a, at);
                }
            }
            if (short) |list| {
                _ = col.narrowed.fetchAdd(1, .monotonic);
                _ = col.narrowed_rows.fetchAdd(list.len, .monotonic);
                // Narrowed down to most of the rows is not narrowed down:
                // reading them all in order is quicker.
                const most = list.len * 2 > total and candidates == null and col.dead == 0;
                scan.candidates = if (most) null else list;
            } else {
                if (candidates == null and col.dead > 0) candidates = try eligible(a, col, null, null, &docs);
                scan.candidates = candidates;
            }
            scan.total = if (scan.candidates) |c| c.len else rows.len;

            const hits = rank(&scan, keep, heaps);
            try w.int(u32, @intCast(hits.len));
            for (hits) |hit| {
                if (w.len() > RESPONSE_LIMIT) return ctx.err("response_too_large: lower n_results or include less");
                const distance = std.math.clamp(1.0 - hit.sim * inv_q, 0.0, 2.0);
                try emit.rowWithFloat(hit.idx, distance, null);
            }
        }
    }
    return .{ .value = w.slice() };
}

/// The rows a query may return, in order: alive, and passing both filters.
fn eligible(
    a: std.mem.Allocator,
    col: *Collection,
    where: ?filter.Node,
    where_doc: ?filter.Node,
    docs: *DocReader,
) ![]const u32 {
    const mask = try whereMask(a, col, where);
    var list: std.ArrayList(u32) = .empty;
    if (where_doc) |*wd| {
        if (col.lex.ready and !col.has_escaped_docs) {
            if (extractRequiredNeedle(wd)) |needle| {
                if (try col.lex.candidateRowsForNeedle(a, needle)) |cands| {
                    for (cands) |row_idx| {
                        const i: usize = row_idx;
                        if (mask) |m| {
                            if (m[i] == 0) continue;
                        }
                        const row = &col.rows.items[i];
                        if (!row.alive) continue;
                        const d = col.rowDoc(i) orelse try docs.read(row.id());
                        if (!matchesDocFast(wd, d)) continue;
                        try list.append(a, row_idx);
                    }
                    return list.items;
                }
            }
        }
    }
    // Fast SIMD path for metadata-only filters (`where_doc == null`):
    // avoids reading `col.rows.items` (32 B/row) when `col.dead == 0`, counts
    // exact output size with 32-byte vectors, and extracts indices via `@ctz`.
    if (where_doc == null) {
        if (mask) |m| {
            const n = col.rows.items.len;
            const V = @Vector(32, u8);
            const zero_v: V = @splat(0);
            var matched: usize = 0;
            var i: usize = 0;
            while (i + 32 <= n) : (i += 32) {
                const v: V = m[i..][0..32].*;
                const bits: u32 = @bitCast(v != zero_v);
                matched += @popCount(bits);
            }
            while (i < n) : (i += 1) {
                if (m[i] != 0) matched += 1;
            }
            if (matched == 0) return &.{};
            const out = try a.alloc(u32, matched);
            var w: usize = 0;
            const rows_slice = col.rows.items;
            const no_dead = col.dead == 0;
            i = 0;
            while (i + 32 <= n) : (i += 32) {
                const v: V = m[i..][0..32].*;
                var bits: u32 = @bitCast(v != zero_v);
                while (bits != 0) : (bits &= bits - 1) {
                    const row_idx = i + @ctz(bits);
                    if (no_dead or rows_slice[row_idx].alive) {
                        out[w] = @intCast(row_idx);
                        w += 1;
                    }
                }
            }
            while (i < n) : (i += 1) {
                if (m[i] != 0 and (no_dead or rows_slice[i].alive)) {
                    out[w] = @intCast(i);
                    w += 1;
                }
            }
            return out[0..w];
        }
    }
    for (col.rows.items, 0..) |*row, i| {
        if (mask) |m| {
            if (m[i] == 0) continue;
        }
        if (!row.alive) continue;
        if (where_doc) |*node| {
            const d = col.rowDoc(i) orelse try docs.read(row.id());
            if (!matchesDocFast(node, d)) continue;
        }
        try list.append(a, @intCast(i));
    }
    return list.items;
}

/// The best `keep` of the scan's rows for its query, best first.
fn rank(scan: *Scan, keep: usize, heaps: []Hit) []Hit {
    const fan_out = scan.tops.len > 1 and scan.total * scan.dim >= parallel_min_floats;
    const tops = if (fan_out) scan.tops else scan.tops[0..1];
    for (tops, 0..) |*top, slot| top.* = .{ .items = heaps[slot * keep ..][0..keep] };
    if (fan_out) {
        pool.run(scan, Scan.part, (scan.total + scan.chunk - 1) / scan.chunk);
        for (tops[1..]) |*other| {
            for (other.items[0..other.len]) |hit| tops[0].offer(hit);
        }
    } else {
        scan.range(&tops[0], 0, scan.total);
    }
    return tops[0].sorted();
}

fn insertFloat(w: *codec.Writer, at: usize, v: f32) !void {
    var bytes: [4]u8 = undefined;
    std.mem.writeInt(u32, &bytes, @bitCast(v), .little);
    try w.list.insertSlice(w.alloc, at, &bytes);
}

// ---------------------------------------------------------------------------
// mp_recent <ns> <include> <limit> <where> <order_field> <cursor>
//   ->  [u32 n][u8 ranked][u8 more][u64 next_cursor][u32 dim][u32 whole] then n rows
//
// The newest `limit` rows by the timestamp in metadata field `order_field`,
// in MemPalace's order (mempalace.timeutil.recency_key): a parsed timestamp
// by its instant, then by its text; below those any other string; last, rows
// where the field is missing, empty or not a string, in storage order.
//
// What a string says about time was worked out when it entered the index
// (stamp.zig), so this is one pass over a column of value ids. A timestamp
// with an explicit offset has an exact instant. One without is local time in
// the reader's zone, and what else parses is for Python to say, so the server
// answers in one of two ways:
//
//   ranked = 1  every row that could be among the newest has an exact instant.
//               The rows are the answer, in order; the first `whole` of them
//               carry the included parts and the rest only their id, for the
//               client to fetch (a reply has a size budget).
//   ranked = 0  some candidate has to be read by the client. The rows are
//               [blob id][blob field text], in storage order: every row that
//               could still be among the newest `limit`, which is all the
//               client needs to finish the ordering exactly. `more` = 1: ask
//               again with next_cursor for the rest of them.
//
// Either way a row is left out only when at least `limit` rows are certainly
// newer: a timestamp without an offset is within a day of its reading as UTC.
// ---------------------------------------------------------------------------

const Timed = struct {
    row: u32,
    val: u32,
    naive: bool,
    micros: i64,
};

/// The earliest and the latest instant a stored timestamp can mean.
inline fn earliest(v: *const filter.Val) i64 {
    return if (v.when == .naive) v.int -| stamp.NAIVE_SLACK else v.int;
}

inline fn latest(v: *const filter.Val) i64 {
    return if (v.when == .naive) v.int +| stamp.NAIVE_SLACK else v.int;
}

/// What the tagged column cell `raw` says about time; `.none` for missing or non-string.
inline fn whenOf(meta: *const filter.Meta, raw: u32) stamp.Kind {
    const v = meta.value(raw) orelse return .none;
    return if (v.tag == .str) v.when else .none;
}

/// Newest first; the same instant by its text, highest first; then storage order.
fn newerFirst(meta: *const filter.Meta, x: Timed, y: Timed) bool {
    if (x.micros != y.micros) return x.micros > y.micros;
    if (x.val != y.val) switch (std.mem.order(u8, meta.strOf(meta.value(x.val).?), meta.strOf(meta.value(y.val).?))) {
        .gt => return true,
        .lt => return false,
        .eq => {},
    };
    return x.row < y.row;
}

/// Bounded min-heap of `Timed` whose root is the oldest of the newest `items.len` instant rows.
const TopTimed = struct {
    items: []Timed,
    len: usize = 0,

    inline fn offer(self: *TopTimed, meta: *const filter.Meta, t: Timed) void {
        const heap = self.items;
        if (self.len < heap.len) {
            var i = self.len;
            self.len += 1;
            while (i > 0) {
                const parent = (i - 1) / 2;
                if (!newerFirst(meta, heap[parent], t)) break;
                heap[i] = heap[parent];
                i = parent;
            }
            heap[i] = t;
            return;
        }
        if (heap.len == 0) return;
        // Fast reject: almost all rows are older than heap[0].micros.
        if (t.micros < heap[0].micros) return;
        if (!newerFirst(meta, t, heap[0])) return;
        var i: usize = 0;
        while (true) {
            const l = 2 * i + 1;
            if (l >= self.len) break;
            const r = l + 1;
            const child = if (r < self.len and newerFirst(meta, heap[l], heap[r])) r else l;
            if (!newerFirst(meta, t, heap[child])) break;
            heap[i] = heap[child];
            i = child;
        }
        heap[i] = t;
    }
};

/// The largest values offered, as many as `items` holds, kept as a min-heap:
/// once full, the root is the smallest of them.
const Largest = struct {
    items: []i64,
    len: usize = 0,

    inline fn offer(self: *Largest, v: i64) void {
        const heap = self.items;
        if (self.len < heap.len) {
            var i = self.len;
            self.len += 1;
            heap[i] = v;
            while (i > 0) {
                const parent = (i - 1) / 2;
                if (heap[parent] <= heap[i]) break;
                std.mem.swap(i64, &heap[i], &heap[parent]);
                i = parent;
            }
            return;
        }
        if (v <= heap[0]) return;
        heap[0] = v;
        var i: usize = 0;
        while (true) {
            var m = i;
            const l = 2 * i + 1;
            const r = l + 1;
            if (l < heap.len and heap[l] < heap[m]) m = l;
            if (r < heap.len and heap[r] < heap[m]) m = r;
            if (m == i) return;
            std.mem.swap(i64, &heap[i], &heap[m]);
            i = m;
        }
    }
};

fn mpRecent(ctx: *Ctx) anyerror!Ctx.Result {
    const a = ctx.allocator;
    const col = collectionFor(ctx, .read) catch |e| return refuse(ctx, e);
    const flags = intArg(ctx, u32, 1, 0) catch |e| return refuse(ctx, e);
    const limit_arg = intArg(ctx, u64, 2, 0) catch |e| return refuse(ctx, e);
    const cursor = intArg(ctx, u64, 5, 0) catch |e| return refuse(ctx, e);

    try col.lockShared(ctx.store);
    defer col.lock.unlockShared();
    if (!col.exists) return ctx.err("not_found");
    const where = filter.compileWhere(a, &col.meta, textArg(ctx, 3)) catch |e| return refuse(ctx, e);

    var w = codec.Writer.init(a);
    try w.int(u32, 0); // n, patched below
    try w.int(u8, 0); // ranked
    try w.int(u8, 0); // more
    try w.int(u64, cursor); // next_cursor
    try w.int(u32, col.dim);
    try w.int(u32, 0); // whole

    const rows = col.rows.items;
    const limit: usize = @intCast(@min(limit_arg, rows.len));
    if (limit == 0) return .{ .value = w.slice() };

    const mask = try whereMask(a, col, where);
    const column: ?[]const u32 = if (col.meta.lookupKey(textArg(ctx, 4))) |key| col.meta.column(key) else null;
    const meta_ptr = &col.meta;
    const values = col.meta.values.items;

    // Pass 1: maintain the top `limit` exact `.instant` timestamps in one pass.
    // If no `.naive` or `.other` timestamps appear (the common case), Pass 2 is skipped completely!
    var top_instant = TopTimed{ .items = try a.alloc(Timed, limit) };
    var lows = Largest{ .items = &.{} };
    var saw_naive = false;
    var timed_count: usize = 0;
    var unread: std.ArrayList(u32) = .empty; // strings only the client can place
    var blank: std.ArrayList(u32) = .empty; // no timestamp: the first `limit` in storage order

    if (column) |c| {
        for (0..rows.len) |i| {
            if (mask) |m| {
                if (m[i] == 0) continue;
            }
            const raw = c[i];
            if (raw == 0 or filter.isInline(raw)) {
                if (blank.items.len < limit and rows[i].alive) try blank.append(a, @intCast(i));
                continue;
            }
            const v = &values[filter.decodeDict(raw)];
            const when: stamp.Kind = if (v.tag == .str) v.when else .none;
            switch (when) {
                .instant => {
                    timed_count += 1;
                    if (!saw_naive) {
                        top_instant.offer(meta_ptr, .{ .row = @intCast(i), .val = raw, .naive = false, .micros = v.int });
                    } else {
                        lows.offer(v.int);
                    }
                },
                .naive => {
                    if (!saw_naive) {
                        saw_naive = true;
                        lows = .{ .items = try a.alloc(i64, limit) };
                        for (top_instant.items[0..top_instant.len]) |t| lows.offer(t.micros);
                    }
                    timed_count += 1;
                    lows.offer(earliest(v));
                },
                .other => try unread.append(a, @intCast(i)),
                .none => if (blank.items.len < limit and rows[i].alive) try blank.append(a, @intCast(i)),
            }
        }
    } else {
        for (0..rows.len) |i| {
            if (mask) |m| {
                if (m[i] == 0) continue;
            }
            if (rows[i].alive) {
                try blank.append(a, @intCast(i));
                if (blank.items.len >= limit) break;
            }
        }
    }

    // Blank rows come after every string, so they only fill what is left.
    const strings = timed_count + unread.items.len;
    const fill = if (strings >= limit) 0 else @min(blank.items.len, limit - strings);

    // 1-pass fast path: every timestamp was an exact `.instant` and no `.other` strings exist!
    if (!saw_naive and unread.items.len == 0) {
        const top = top_instant.items[0..top_instant.len];
        std.sort.pdq(Timed, top, meta_ptr, newerFirst);
        var docs = DocReader.init(ctx, col.ns);
        defer docs.deinit();
        var emit = Emitter{ .col = col, .w = &w, .docs = &docs, .flags = flags };
        var whole: u32 = 0;
        var in_budget = true;
        for (0..top.len + fill) |k| {
            const idx: u32 = if (k < top.len) top[k].row else blank.items[k - top.len];
            if (w.len() > RESPONSE_LIMIT) return ctx.err("response_too_large: lower the limit");
            in_budget = in_budget and w.len() < response_budget;
            if (in_budget) {
                try emit.row(idx, null);
                whole += 1;
            } else {
                try w.blob(rows[idx].id());
            }
        }
        w.patchInt(u32, 0, @intCast(top.len + fill));
        w.patchInt(u8, 4, 1);
        w.patchInt(u32, 18, whole);
        return .{ .value = w.slice() };
    }

    // Fallback 2-pass path for naive or unparsed timestamps.
    if (!saw_naive) {
        lows = .{ .items = try a.alloc(i64, limit) };
        for (top_instant.items[0..top_instant.len]) |t| lows.offer(t.micros);
    }
    const floor: i64 = if (timed_count > limit) lows.items[0] else std.math.minInt(i64);
    var timed: std.ArrayList(Timed) = .empty;
    var ranked = unread.items.len == 0;
    if (column) |c| {
        for (0..rows.len) |i| {
            const raw = c[i];
            const when = whenOf(meta_ptr, raw);
            if (when != .instant and when != .naive) continue;
            const v = meta_ptr.value(raw).?;
            if (latest(v) < floor) continue;
            if (mask) |m| {
                if (m[i] == 0) continue;
            }
            ranked = ranked and when == .instant;
            try timed.append(a, .{ .row = @intCast(i), .val = raw, .naive = when == .naive, .micros = v.int });
        }
    }

    if (ranked) {
        std.sort.pdq(Timed, timed.items, meta_ptr, newerFirst);
        const top = timed.items[0..@min(timed.items.len, limit)];
        var docs = DocReader.init(ctx, col.ns);
        defer docs.deinit();
        var emit = Emitter{ .col = col, .w = &w, .docs = &docs, .flags = flags };
        var whole: u32 = 0;
        var in_budget = true;
        for (0..top.len + fill) |k| {
            const idx: u32 = if (k < top.len) top[k].row else blank.items[k - top.len];
            if (w.len() > RESPONSE_LIMIT) return ctx.err("response_too_large: lower the limit");
            in_budget = in_budget and w.len() < response_budget;
            if (in_budget) {
                try emit.row(idx, null);
                whole += 1;
            } else {
                try w.blob(rows[idx].id());
            }
        }
        w.patchInt(u32, 0, @intCast(top.len + fill));
        w.patchInt(u8, 4, 1);
        w.patchInt(u32, 18, whole);
        return .{ .value = w.slice() };
    }

    // Hand the candidates over in storage order, which the client's stable
    // sort relies on for ties.
    const wanted = try a.alloc(u8, rows.len);
    @memset(wanted, 0);
    for (timed.items) |t| wanted[t.row] = 1;
    for (unread.items) |i| wanted[i] = 1;
    for (blank.items[0..fill]) |i| wanted[i] = 1;
    var n: u32 = 0;
    var i = col.firstAfter(cursor);
    while (i < rows.len) : (i += 1) {
        if (wanted[i] == 0) continue;
        if (w.len() >= response_budget) {
            w.patchInt(u8, 5, 1);
            break;
        }
        const raw: u32 = if (column) |c| c[i] else 0;
        try w.blob(rows[i].id());
        const text: []const u8 = if (meta_ptr.value(raw)) |v| (if (v.tag == .str) meta_ptr.strOf(v) else "") else "";
        try w.blob(text);
        n += 1;
        w.patchInt(u64, 6, rows[i].seq);
    }
    w.patchInt(u32, 0, n);
    return .{ .value = w.slice() };
}

// ---------------------------------------------------------------------------
// mp_lexical <ns> <include> <n_results> <where> <query>
//   ->  [u32 n][u32 dim] then n x ([blob id][f32 score] + included parts)
//
// Okapi BM25 over the documents' words, best first, only rows that score
// above zero. Tokens and formula are MemPalace's (lexicon.zig); the statistics
// are the collection's, and `where` only narrows which rows may come back.
// The index is built from the stored documents the first time a collection is
// searched after a start, and kept current by writes from then on.
// ---------------------------------------------------------------------------

fn mpLexical(ctx: *Ctx) anyerror!Ctx.Result {
    const a = ctx.allocator;
    const col = collectionFor(ctx, .read) catch |e| return refuse(ctx, e);
    const flags = intArg(ctx, u32, 1, 0) catch |e| return refuse(ctx, e);
    const n_results = intArg(ctx, u32, 2, 10) catch |e| return refuse(ctx, e);

    try col.lockSharedIndexed(ctx.store);
    defer col.lock.unlockShared();
    if (!col.exists) return ctx.err("not_found");
    const where = filter.compileWhere(a, &col.meta, textArg(ctx, 3)) catch |e| return refuse(ctx, e);

    var w = codec.Writer.init(a);
    try w.int(u32, 0); // n, patched below
    try w.int(u32, col.dim);

    const rows = col.rows.items;
    const mask = try whereMask(a, col, where);
    const hits = try col.lex.search(a, textArg(ctx, 4), rows.len, col.liveCount(), mask, n_results);

    var docs = DocReader.init(ctx, col.ns);
    defer docs.deinit();
    var emit = Emitter{ .col = col, .w = &w, .docs = &docs, .flags = flags };
    for (hits) |hit| {
        if (w.len() > RESPONSE_LIMIT) return ctx.err("response_too_large: lower n_results or include less");
        try emit.rowWithFloat(hit.row, @floatCast(hit.score), null);
    }
    w.patchInt(u32, 0, @intCast(hits.len));
    return .{ .value = w.slice() };
}

/// mp_tokens <text>  ->  the tokens of <text>, one per line
fn mpTokens(ctx: *Ctx) anyerror!Ctx.Result {
    return .{ .value = try lexicon.tokenLines(ctx.allocator, textArg(ctx, 0)) };
}

// ---------------------------------------------------------------------------
// mp_delete <ns> <where> <ids>  ->  [u32 deleted][u64 count]
//
// With ids and where, a row must match both. With neither, nothing is deleted.
// ---------------------------------------------------------------------------

fn mpDelete(ctx: *Ctx) anyerror!Ctx.Result {
    return acknowledged(ctx, try asWrite(ctx, deleteLocked));
}

fn deleteLocked(ctx: *Ctx) !Ctx.Result {
    const a = ctx.allocator;
    const col = collectionFor(ctx, .delete) catch |e| return refuse(ctx, e);
    const where_text = textArg(ctx, 1);
    const ids_blob = textArg(ctx, 2);

    try col.lockExclusive(ctx.store);
    defer col.lock.unlock();
    if (!col.exists) return ctx.err("not_found");

    const where = filter.compileWhere(a, &col.meta, where_text) catch |e| return refuse(ctx, e);
    var targets: std.ArrayList(u32) = .empty;
    if (ids_blob.len > 0) {
        var ir = codec.Reader.init(ids_blob);
        const n_ids = ir.int(u32) catch |e| return refuse(ctx, e);
        for (0..n_ids) |_| {
            const id = ir.blob() catch |e| return refuse(ctx, e);
            const idx = col.by_id.get(id) orelse continue;
            if (where) |*node| {
                if (!filter.matches(node, &col.meta, idx, null)) continue;
            }
            try targets.append(a, idx);
        }
    } else if (try whereMask(a, col, where)) |mask| {
        for (col.rows.items, mask, 0..) |*row, hit, i| {
            if (hit != 0 and row.alive) try targets.append(a, @intCast(i));
        }
    }

    var deleted: u32 = 0;
    var key_buf: [index.MAX_KEY_LEN]u8 = undefined;
    if (targets.items.len > 0) _ = try index.zerosFor(col.dim);
    for (targets.items) |idx| {
        const row = &col.rows.items[idx];
        if (!row.alive) continue; // the same id listed twice
        try ctx.deleteDurable(try index.recordKey(&key_buf, col.ns, row.id()));
        col.remove(idx);
        deleted += 1;
    }
    col.compact();

    var w = codec.Writer.init(a);
    try w.int(u32, deleted);
    try w.int(u64, col.liveCount());
    return .{ .value = w.slice() };
}

// ---------------------------------------------------------------------------
// mp_facets <ns> <field> <where> <limit>  ->  [u32 n] x ([blob value][u64 count])
//
// Most frequent first, then by value. Rows without the field are not counted.
// ---------------------------------------------------------------------------

const Facet = struct { value: []const u8, count: u64 };

fn facetOrder(_: void, x: Facet, y: Facet) bool {
    if (x.count != y.count) return x.count > y.count;
    return std.mem.order(u8, x.value, y.value) == .lt;
}

fn mpFacets(ctx: *Ctx) anyerror!Ctx.Result {
    const a = ctx.allocator;
    const col = collectionFor(ctx, .read) catch |e| return refuse(ctx, e);
    const field = textArg(ctx, 1);
    const limit = intArg(ctx, u32, 3, 1000) catch |e| return refuse(ctx, e);

    try col.lockShared(ctx.store);
    defer col.lock.unlockShared();
    if (!col.exists) return ctx.err("not_found");
    const where = filter.compileWhere(a, &col.meta, textArg(ctx, 2)) catch |e| return refuse(ctx, e);

    // One pass over the field's column, counting dictionary values + inline ints.
    var facets: std.ArrayList(Facet) = .empty;
    if (col.meta.lookupKey(field)) |key| {
        const counts = try a.alloc(u64, @max(col.meta.values.items.len, 1));
        @memset(counts, 0);
        var inline_counts: std.AutoHashMapUnmanaged(i32, u64) = .empty;
        const mask = try whereMask(a, col, where);
        for (col.meta.column(key), 0..) |raw, row| {
            if (raw == 0) continue;
            if (mask) |m| {
                if (m[row] == 0) continue;
            }
            if (filter.isInline(raw)) {
                const gop = try inline_counts.getOrPut(a, filter.decodeInline(raw));
                if (gop.found_existing) gop.value_ptr.* += 1 else gop.value_ptr.* = 1;
            } else {
                counts[filter.decodeDict(raw)] += 1;
            }
        }
        counts[0] = 0;
        for (counts, 0..) |count, dict_id| {
            if (count == 0) continue;
            const v = &col.meta.values.items[dict_id];
            const text: []const u8 = switch (v.tag) {
                .str => col.meta.strOf(v), // valid while the shared lock is held
                .int => try std.fmt.allocPrint(a, "{d}", .{v.int}),
                .float => try std.fmt.allocPrint(a, "{d}", .{v.num()}),
                .boolean => if (v.int != 0) "True" else "False",
                else => continue,
            };
            try facets.append(a, .{ .value = text, .count = count });
        }
        var it = inline_counts.iterator();
        while (it.next()) |e| {
            const text = try std.fmt.allocPrint(a, "{d}", .{e.key_ptr.*});
            try facets.append(a, .{ .value = text, .count = e.value_ptr.* });
        }
    }
    std.sort.heap(Facet, facets.items, {}, facetOrder);

    const keep = @min(facets.items.len, limit);
    var w = codec.Writer.init(a);
    try w.int(u32, @intCast(keep));
    for (facets.items[0..keep]) |f| {
        try w.blob(f.value);
        try w.int(u64, f.count);
    }
    return .{ .value = w.slice() };
}

// ---------------------------------------------------------------------------
// mp_identity <ns>         ->  stored embedder identity, or null
// mp_identity <ns> <json>  ->  ok
// ---------------------------------------------------------------------------

fn mpIdentity(ctx: *Ctx) anyerror!Ctx.Result {
    const writing = ctx.argCount() > 1;
    const col = collectionFor(ctx, if (writing) .write else .read) catch |e| return refuse(ctx, e);
    var key_buf: [index.MAX_KEY_LEN]u8 = undefined;
    const key = try index.identityKey(&key_buf, col.ns);
    if (writing) {
        try ctx.setDurable(key, textArg(ctx, 1));
        try durable(ctx);
        return ctx.ok();
    }
    return .{ .value = try ctx.store.getValueDupe(key, ctx.allocator) };
}

// ---------------------------------------------------------------------------
// mp_drop <ns>  ->  [u64 keys deleted]
// ---------------------------------------------------------------------------

const KeyCollector = struct {
    alloc: std.mem.Allocator,
    keys: std.ArrayList([]const u8) = .empty,
    failed: bool = false,

    fn onEntry(raw: *anyopaque, key: []const u8, _: []const u8, _: u64, _: bool) Store.ScanAction {
        const self: *KeyCollector = @ptrCast(@alignCast(raw));
        const owned = self.alloc.dupe(u8, key) catch {
            self.failed = true;
            return .stop;
        };
        self.keys.append(self.alloc, owned) catch {
            self.failed = true;
            return .stop;
        };
        return .cont;
    }
};

fn mpDrop(ctx: *Ctx) anyerror!Ctx.Result {
    return acknowledged(ctx, try asWrite(ctx, dropLocked));
}

fn dropLocked(ctx: *Ctx) !Ctx.Result {
    const col = collectionFor(ctx, .delete) catch |e| return refuse(ctx, e);
    try col.lockExclusive(ctx.store);
    defer col.lock.unlock();

    var prefix_buf: [index.MAX_NS_LEN + 8]u8 = undefined;
    var collector = KeyCollector{ .alloc = ctx.allocator };
    try ctx.store.scanPrefixCallback(try index.namespacePrefix(&prefix_buf, col.ns), &collector, KeyCollector.onEntry);
    if (collector.failed) return error.OutOfMemory;
    // Stopped part way, the index must not go on reading records that are
    // gone: it is dropped, and read again from what is left.
    errdefer {
        col.clear();
        col.loaded = false;
    }
    for (collector.keys.items) |key| try ctx.deleteDurable(key);
    col.clear();

    var w = codec.Writer.init(ctx.allocator);
    try w.int(u64, collector.keys.items.len);
    return .{ .value = w.slice() };
}

// ---------------------------------------------------------------------------
// mp_stats <ns>  ->  JSON
// ---------------------------------------------------------------------------

fn mpStats(ctx: *Ctx) anyerror!Ctx.Result {
    const col = collectionFor(ctx, .read) catch |e| return refuse(ctx, e);
    try col.lockShared(ctx.store);
    defer col.lock.unlockShared();

    var blob_bytes: usize = 0;
    // Rows whose vector is a copy of the index's own, not the store's bytes.
    var own_vectors: usize = 0;
    for (col.rows.items) |*row| {
        if (row.own_blob) blob_bytes += row.blob.len;
        if (row.own_vec) own_vectors += 1;
    }
    const vector_bytes = own_vectors * col.dim * @sizeOf(f32) + col.vecs.capacity * @sizeOf(usize) +
        col.inv_norms.capacity * @sizeOf(f32);
    const coarse_bytes = col.codes.capacity + col.factors.capacity * @sizeOf(coarse.Factor);
    const subspace_bytes = col.sub.memoryBytes();
    const lexical_bytes = col.lex.bytes();
    const index_bytes = blob_bytes + col.meta.bytes() + vector_bytes + coarse_bytes + subspace_bytes + lexical_bytes +
        col.rows.capacity * @sizeOf(index.Row);
    const waits_for_fsync = durable_ack and ctx.store.config.sync_writes;
    // The log sizes at which this server folds it into the snapshot: when it
    // is told to stop (0: whatever the size), and by itself while it runs
    // (0: never).
    const fold_leaving_bytes: u64 = if (durable_ack) fold_when_leaving.floor(snapshotBytes(ctx.store)) else 0;
    const fold_running_bytes: u64 = if (durable_ack and can_checkpoint)
        fold_while_running.floor(snapshotBytes(ctx.store))
    else
        0;
    // The store's live slabs, over every collection: what they hold now, and
    // what has been given back since the server started.
    const slabs = if (comptime can_reclaim) ctx.store.slabStats() else Store.SlabStats{ .slabs = 0, .bytes = 0, .drained = 0, .sparse_bytes = 0, .reclaimed_bytes = 0 };
    const slab_json = try std.fmt.allocPrint(
        ctx.allocator,
        "\"slab_reclaim\":{},\"slabs\":{d},\"slab_bytes\":{d},\"slabs_drained\":{d},\"slab_sparse_bytes\":{d},\"slab_bytes_reclaimed\":{d}",
        .{ can_reclaim, slabs.slabs, slabs.bytes, slabs.drained, slabs.sparse_bytes, slabs.reclaimed_bytes },
    );
    const text = try std.fmt.allocPrint(
        ctx.allocator,
        "{{\"exists\":{},\"count\":{d},\"dim\":{d},\"rows\":{d},\"dead\":{d},\"next_seq\":{d},\"writes\":{d}," ++
            "\"metadata_keys\":{d},\"metadata_values\":{d},\"metadata_bytes\":{d},\"skipped_records\":{d}," ++
            "\"index_bytes\":{d},\"own_vectors\":{d},\"coarse_bytes\":{d},\"coarse_queries\":{d},\"coarse_rows\":{d}," ++
            "\"kernel\":\"{s}\",\"domain\":\"{s}\"," ++
            "\"durable_ack\":{},\"wal_checkpoint\":{},\"wal_bytes\":{d},\"scan_threads\":{d}," ++
            "\"fold_leaving_bytes\":{d},\"fold_running_bytes\":{d}," ++
            "\"stable_writes\":{},\"subspace_ready\":{},\"subspace_bytes\":{d}," ++
            "\"lexical_ready\":{},\"lexical_terms\":{d},\"lexical_postings\":{d},\"lexical_bytes\":{d},{s}}}",
        .{
            col.exists,                     col.liveCount(),
            col.dim,                        col.rows.items.len,
            col.dead,                       col.next_seq,
            col.writes,                     col.meta.key_names.items.len,
            col.meta.values.items.len -| 1, col.meta.bytes(),
            col.skipped,                    index_bytes,
            own_vectors,                    coarse_bytes,
            col.narrowed.load(.monotonic),  col.narrowed_rows.load(.monotonic),
            kernel.name,                    VERSION,
            waits_for_fsync,                can_checkpoint,
            ctx.store.walSize() catch 0,    pool.slots(),
            fold_leaving_bytes,             fold_running_bytes,
            index.stable_writes,            col.sub.ready,
            subspace_bytes,                 col.lex.ready,
            col.lex.termCount(),            col.lex.live,
            lexical_bytes,                  slab_json,
        },
    );
    return .{ .value = text };
}

// ---------------------------------------------------------------------------
// mp_flush  ->  ok once every acknowledged write is on stable storage
//
// mp_checkpoint <min_wal_bytes>  ->  [u8 done][u64 wal_bytes]
//
// Writes a snapshot and empties the WAL when the WAL holds at least
// min_wal_bytes, so the next start does not replay it. wal_bytes is the size
// found before deciding.
// ---------------------------------------------------------------------------

fn mpFlush(ctx: *Ctx) anyerror!Ctx.Result {
    try durable(ctx);
    return ctx.ok();
}

fn mpCheckpoint(ctx: *Ctx) anyerror!Ctx.Result {
    if (!ctx.permits(.set, "mp/")) return ctx.err("permission_denied");
    const floor = intArg(ctx, u64, 0, 0) catch |e| return refuse(ctx, e);
    const folded = try fold(ctx.store, floor);
    var w = codec.Writer.init(ctx.allocator);
    try w.int(u8, @intFromBool(folded.done));
    try w.int(u64, folded.wal_bytes);
    return .{ .value = w.slice() };
}

const Folded = struct { done: bool, wal_bytes: u64 };

/// Keeps folds apart, so that the second of two decides on the log the first left.
var fold_lock: wormdb.core.compat.Mutex = .{};

/// Snapshot and empty the WAL if it holds at least `floor` bytes; with no
/// floor given, if a server that is leaving should (`fold_when_leaving`).
fn fold(store: *Store, floor: ?u64) !Folded {
    fold_lock.lock();
    defer fold_lock.unlock();
    const wal_bytes: u64 = store.walSize() catch 0;
    const at = floor orelse at: {
        const rule = fold_when_leaving;
        // Under the least a log is short whatever the snapshot: no look at it.
        break :at if (wal_bytes < rule.least) rule.least else rule.floor(snapshotBytes(store));
    };
    // Without the barrier a snapshot is the only way to get queued records on
    // disk before the server is stopped, so that engine always takes one. Its
    // save() leaves the WAL in place, to be replayed again at the next start.
    const due = wal_bytes >= at or !durable_ack;
    if (due) {
        if (can_checkpoint) try store.checkpoint() else try store.save();
        // Not looked at here: a server that is leaving has no use for the new
        // size, and the first open of a file just written is slow where
        // something scans it (7 ms for 44 MB, measured on Windows).
        snapshot_bytes.store(SIZE_UNKNOWN, .release);
    }
    return .{ .done = due, .wal_bytes = wal_bytes };
}

// ---------------------------------------------------------------------------
// When the log is folded into the snapshot
//
// What a megabyte of log costs does not depend on the size of the palace:
// every later start replays it, about 0.9 ms, and that server then holds its
// rows as values of their own, which the index cannot read in place, about
// 2 MB. A fold costs by the size of the snapshot, about half a millisecond a
// megabyte, and rewrites all of it. So both rules fold when the log has grown
// to a share of the snapshot: what a start has to replay and how often a byte
// is rewritten are both bounded, whatever the size.
//
// Now and then a fold takes two to three seconds instead of a tenth of one:
// the rename of the new snapshot over the one before it is refused for a
// while and tried again (seen on Windows in about one fold in 150 that
// replaced a snapshot written a second earlier; who holds the file was not
// established). Writers and readers do not notice. A server that is told to
// stop meanwhile is gone that much later.
// ---------------------------------------------------------------------------

/// The log is due once it holds `least` bytes and one `share`th of the snapshot.
pub const FoldRule = struct {
    least: u64,
    share: u64,

    pub const leaving: FoldRule = .{ .least = 1 << 20, .share = 32 };
    pub const running: FoldRule = .{ .least = 16 << 20, .share = 4 };

    pub fn floor(self: FoldRule, snapshot: u64) u64 {
        return @max(self.least, snapshot / self.share);
    }

    /// Due at `bytes` of log, whatever the size of the snapshot.
    pub fn fixed(bytes: u64) FoldRule {
        return .{ .least = bytes, .share = std.math.maxInt(u64) };
    }
};

/// For a server that is told to stop. Nobody waits for it, and what it folds
/// no later start has to replay: at 100,000 drawers that is a log of 7 MiB,
/// 6 ms of a start that takes 90.
pub var fold_when_leaving: FoldRule = .leaving;

/// For a server that runs on. A fold here spares no ordinary start anything,
/// since the server folds again when it leaves: it bounds the log file and the
/// start of a server that was killed, and it is written while clients are
/// being answered. Killed at any moment, the next start has little more than
/// a quarter of the snapshot to replay (16 MiB for a small palace: 14 ms).
/// Killed at the end of loading 100,000 drawers into a new palace, with a fold
/// unfinished and so its log at its longest, it answers after 151 ms and
/// holds 379 MB, where a server that never folded while it ran answers after
/// 251 ms and holds 518 MB.
///
/// What it costs, same load: nine folds, 2% of the speed of the load (1 to 3%
/// in three sittings), and 866 MiB of snapshot written where the one fold at
/// the end wrote 211. While a fold is written, 0.17 s at that size, a query
/// takes a fifth to two fifths longer (0.59 ms to 0.7 or 0.8); none took more
/// than 1.8 ms. With half of the snapshot and 64 MiB at least it was three
/// folds and no measurable slowdown of the load, for twice to four times as
/// much to replay.
/// `--wal-max-mb` puts a fixed size in its place.
pub var fold_while_running: FoldRule = .running;

const SIZE_UNKNOWN = std.math.maxInt(u64);

/// Size of the snapshot file when it was last looked at. A fold makes it
/// unknown again; whoever needs it next looks.
var snapshot_bytes: std.atomic.Value(u64) = .init(SIZE_UNKNOWN);

fn snapshotBytes(store: *const Store) u64 {
    const known = snapshot_bytes.load(.acquire);
    return if (known == SIZE_UNKNOWN) lookAtSnapshot(store) else known;
}

fn lookAtSnapshot(store: *const Store) u64 {
    const compat = wormdb.core.compat;
    var size: u64 = 0;
    if (compat.Dir.openFile(compat.cwd(), store.config.snapshot_path, .{})) |file| {
        defer compat.File.close(file);
        if (compat.File.stat(file)) |found| size = found.size else |_| {}
    } else |_| {}
    snapshot_bytes.store(size, .release);
    return size;
}

/// 1 while a fold started by `foldIfLong` is being written.
var folding: std.atomic.Value(u32) = .init(0);

/// After a fold that failed: the log size at which the next one is tried.
var fold_again_at: std.atomic.Value(u64) = .init(0);

/// Last step of a write, with no lock held: if the log has grown long, have it
/// folded by a thread of its own. The write that finds it long is not held up
/// and neither is anyone else: a fold lists the rows in about a millisecond
/// and writes them from where they are, and writers go on appending behind it.
fn foldIfLong(store: *Store) void {
    if (!can_checkpoint or !durable_ack or @import("builtin").single_threaded) return;
    const wal_bytes: u64 = store.walSize() catch return;
    const rule = fold_while_running;
    // Nearly always decided here, without a look at the snapshot.
    if (wal_bytes < rule.least or wal_bytes < fold_again_at.load(.monotonic)) return;
    const floor = rule.floor(snapshotBytes(store));
    if (wal_bytes < floor) return;
    // A server that is leaving folds on its way out, by its own rule.
    if (retiring.load(.seq_cst)) return;
    if (folding.swap(1, .seq_cst) != 0) return;
    const thread = std.Thread.spawn(wormdb.core.compat.thread_start, foldInBackground, .{ store, floor }) catch {
        doneFolding();
        return;
    };
    thread.detach();
}

fn foldInBackground(store: *Store, floor: u64) void {
    const compat = wormdb.core.compat;
    defer doneFolding();
    const started = compat.nowNs();
    if (fold(store, floor)) |folded| {
        fold_again_at.store(0, .monotonic);
        if (folded.done) std.log.info("mempalace: {d} bytes of WAL folded into the snapshot in {d:.1} ms, while serving", .{
            folded.wal_bytes, @as(f64, @floatFromInt(compat.nowNs() - started)) / 1e6,
        });
        // Here, where nobody waits, and not in the write that asks next.
        _ = snapshotBytes(store);
    } else |e| {
        // The log is whole. A disk that is full stays full for a while, so
        // this is not tried again on every write from here on.
        const now: u64 = store.walSize() catch 0;
        fold_again_at.store(now + @max(floor / 8, 4096), .monotonic);
        std.log.err("mempalace: could not fold the WAL into the snapshot: {s}", .{@errorName(e)});
    }
}

fn doneFolding() void {
    folding.store(0, .seq_cst);
    wormdb.core.compat.Futex.wake(&folding, std.math.maxInt(u32));
}

/// Returns once no fold started by a write is running. For whoever is about
/// to take the store away.
pub fn waitForFold() void {
    while (folding.load(.seq_cst) != 0) wormdb.core.compat.Futex.timedWait(&folding, 1, 1_000_000);
}

// ---------------------------------------------------------------------------
// mp_retire [min_wal_bytes]  ->  [u8 leaving]
//
// The process that started this server is done with it. What a clean stop
// takes is the server's work, not the caller's wait:
//
//   leaving = 1  The server has stopped announcing itself and takes itself
//                down: it writes a checkpoint if the WAL is long enough to be
//                worth it (`fold_when_leaving`; or holds at least
//                min_wal_bytes, when given), then exits. The caller does not wait and must
//                not stop the process. Until it is gone it still answers the
//                connections it has, and answers mp_ping with an error, which
//                is what keeps a new client from attaching to it. Every write
//                that was answered is on
//                disk already, so nothing depends on the checkpoint: it only
//                keeps the next start from replaying a long WAL. A server
//                started meanwhile waits for this one to let go of the data
//                directory.
//   leaving = 0  An engine without the durability barrier or without
//                checkpoints: the snapshot was taken before this answer, as
//                mp_checkpoint does there, and stopping the process is still
//                the caller's job.
// ---------------------------------------------------------------------------

/// Set by the server's own main: takes down what it put up for others to find
/// the server by, so nobody new is sent to a server that is leaving.
pub var on_retire: ?*const fn () void = null;

/// How a server that is done ends. Its own main leaves this alone; a test
/// cannot have its process end.
pub var leave_process: *const fn () void = exitNow;

fn exitNow() void {
    std.process.exit(0);
}

var retiring: std.atomic.Value(bool) = .init(false);

/// A leaving server with nothing to write stays this long, so that its answer
/// to mp_retire is on its way before the process is gone.
const LEAVE_GRACE_NS: i128 = 2_000_000;

fn mpRetire(ctx: *Ctx) anyerror!Ctx.Result {
    if (!ctx.permits(.set, "mp/")) return ctx.err("permission_denied");
    const floor: ?u64 = if (textArg(ctx, 0).len == 0)
        null
    else
        intArg(ctx, u64, 0, 0) catch |e| return refuse(ctx, e);
    const leaving = durable_ack and can_checkpoint and startLeaving(ctx.store, floor);
    if (!leaving) _ = try fold(ctx.store, floor);
    var w = codec.Writer.init(ctx.allocator);
    try w.int(u8, @intFromBool(leaving));
    return .{ .value = w.slice() };
}

/// False when the thread that does the leaving could not be started.
fn startLeaving(store: *Store, floor: ?u64) bool {
    if (retiring.swap(true, .seq_cst)) return true; // told before: on its way out
    if (on_retire) |withdraw| withdraw();
    const thread = std.Thread.spawn(wormdb.core.compat.thread_start, leave, .{ store, floor }) catch {
        retiring.store(false, .seq_cst);
        return false;
    };
    thread.detach();
    return true;
}

fn leave(store: *Store, floor: ?u64) void {
    const compat = wormdb.core.compat;
    const started = compat.nowNs();
    // With --no-sync a write is answered while its record is still queued:
    // this is where the queue reaches the file.
    store.flushWal() catch |e| std.log.err("mempalace: leaving: could not flush the WAL: {s}", .{@errorName(e)});
    if (fold(store, floor)) |folded| {
        if (folded.done) std.log.info("mempalace: leaving: {d} bytes of WAL folded into the snapshot in {d:.1} ms", .{
            folded.wal_bytes, @as(f64, @floatFromInt(compat.nowNs() - started)) / 1e6,
        });
    } else |e| {
        // The WAL is whole: the next start replays it.
        std.log.err("mempalace: leaving: checkpoint failed: {s}", .{@errorName(e)});
    }
    var never: std.atomic.Value(u32) = .init(0);
    while (true) {
        const left = LEAVE_GRACE_NS - (compat.nowNs() - started);
        if (left <= 0) break;
        compat.Futex.timedWait(&never, 0, left);
    }
    leave_process();
}

/// What `mp_ping` reports after the version: the data directory this server
/// owns, so a client can tell it reached the server it meant to.
pub var instance_label: []const u8 = "";

fn mpPing(ctx: *Ctx) anyerror!Ctx.Result {
    // A ping is how a client decides to attach to this server. One that read
    // the address just before it was taken down must not settle here.
    if (retiring.load(.seq_cst)) return ctx.err("retiring");
    return .{ .value = try std.fmt.allocPrint(ctx.allocator, "mempalace-domain {s}\n{s}", .{ VERSION, instance_label }) };
}

pub const manifest = dom.Domain{
    .name = "mempalace",
    .procedures = &.{
        .{ .name = "mp_ping", .func = mpPing },
        .{ .name = "mp_open", .func = mpOpen },
        .{ .name = "mp_count", .func = mpCount },
        .{ .name = "mp_upsert", .func = mpUpsert },
        .{ .name = "mp_update", .func = mpUpdate },
        .{ .name = "mp_get", .func = mpGet },
        .{ .name = "mp_meta_array", .func = mpMetaArray },
        .{ .name = "mp_recent", .func = mpRecent },
        .{ .name = "mp_query", .func = mpQuery },
        .{ .name = "mp_lexical", .func = mpLexical },
        .{ .name = "mp_tokens", .func = mpTokens },
        .{ .name = "mp_delete", .func = mpDelete },
        .{ .name = "mp_facets", .func = mpFacets },
        .{ .name = "mp_identity", .func = mpIdentity },
        .{ .name = "mp_drop", .func = mpDrop },
        .{ .name = "mp_stats", .func = mpStats },
        .{ .name = "mp_flush", .func = mpFlush },
        .{ .name = "mp_checkpoint", .func = mpCheckpoint },
        .{ .name = "mp_retire", .func = mpRetire },
    },
};

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

const testing = std.testing;

const Harness = struct {
    store: Store,
    arena: std.heap.ArenaAllocator,

    fn create() !*Harness {
        return open(.{ .persistence = .none });
    }

    fn open(config: wormdb.core.config.Config) !*Harness {
        const self = try testing.allocator.create(Harness);
        errdefer testing.allocator.destroy(self);
        self.* = .{
            .store = try Store.init(testing.allocator, config),
            .arena = std.heap.ArenaAllocator.init(testing.allocator),
        };
        return self;
    }

    fn destroy(self: *Harness) void {
        // A fold a write started still reads this store; and the next store is
        // another snapshot.
        waitForFold();
        waitForEvacuation();
        evacuate_at = 64 << 20;
        snapshot_bytes.store(SIZE_UNKNOWN, .release);
        fold_again_at.store(0, .monotonic);
        fold_when_leaving = .leaving;
        fold_while_running = .running;
        index.resetAll();
        // Every copy of a vector the index made has been given back.
        if (index.vectors_held.load(.monotonic) != 0) @panic("the index still holds vector copies");
        self.arena.deinit();
        self.store.deinit();
        testing.allocator.destroy(self);
    }

    fn call(self: *Harness, proc: dom.ProcFn, args: []const []const u8) !Ctx.Result {
        var ctx = Ctx.init(&self.store, args, self.arena.allocator(), null, null, null, null);
        defer ctx.deinit();
        return proc(&ctx);
    }

    fn value(self: *Harness, proc: dom.ProcFn, args: []const []const u8) ![]const u8 {
        const res = try self.call(proc, args);
        switch (res) {
            .value => |v| return v orelse error.TestUnexpectedNull,
            .err => |msg| {
                std.debug.print("procedure error: {s}\n", .{msg});
                return error.TestProcedureFailed;
            },
            else => return error.TestUnexpectedResult,
        }
    }

    fn failure(self: *Harness, proc: dom.ProcFn, args: []const []const u8) ![]const u8 {
        const res = try self.call(proc, args);
        return switch (res) {
            .err => |msg| msg,
            else => error.TestExpectedFailure,
        };
    }

    const Drawer = struct { id: []const u8, meta: []const u8, doc: []const u8, vec: []const f32 };

    fn batch(self: *Harness, drawers: []const Drawer) ![]const u8 {
        var w = codec.Writer.init(self.arena.allocator());
        try w.int(u32, @intCast(drawers.len));
        try w.int(u32, if (drawers.len > 0) @intCast(drawers[0].vec.len) else 0);
        for (drawers) |d| {
            try w.blob(d.id);
            try w.blob(d.meta);
            try w.blob(d.doc);
            try w.floats(d.vec);
        }
        return w.slice();
    }

    fn idList(self: *Harness, ids: []const []const u8) ![]const u8 {
        var w = codec.Writer.init(self.arena.allocator());
        try w.int(u32, @intCast(ids.len));
        for (ids) |id| try w.blob(id);
        return w.slice();
    }

    fn queries(self: *Harness, dim: u32, vecs: []const []const f32) ![]const u8 {
        var w = codec.Writer.init(self.arena.allocator());
        try w.int(u32, @intCast(vecs.len));
        try w.int(u32, dim);
        for (vecs) |v| try w.floats(v);
        return w.slice();
    }

    const Patch = struct { id: []const u8, meta: []const u8 = "", doc: []const u8 = "", vec: []const f32 = &.{} };

    /// An mp_update batch carrying `parts` for every entry.
    fn patches(self: *Harness, parts: u32, dim: u32, entries: []const Patch) ![]const u8 {
        var w = codec.Writer.init(self.arena.allocator());
        try w.int(u32, @intCast(entries.len));
        try w.int(u32, dim);
        for (entries) |e| {
            try w.blob(e.id);
            if (parts & INC_META != 0) try w.blob(e.meta);
            if (parts & INC_DOCS != 0) try w.blob(e.doc);
            if (parts & INC_EMB != 0) try w.floats(e.vec);
        }
        return w.slice();
    }

    fn updated(self: *Harness, ns: []const u8, parts: []const u8, batch_bytes: []const u8) !u32 {
        const reply = try self.value(mpUpdate, &.{ ns, parts, batch_bytes });
        return std.mem.readInt(u32, reply[0..4], .little);
    }

    /// One drawer with every part, as mp_get returns it.
    const Whole = struct { meta: []const u8, doc: []const u8, vec: []align(1) const f32 };

    fn whole(self: *Harness, ns: []const u8, id: []const u8) !Whole {
        var r = codec.Reader.init(try self.value(mpGet, &.{ ns, "7", "", "", "", "", "", try self.idList(&.{id}) }));
        try testing.expectEqual(@as(u32, 1), try r.int(u32));
        _ = try r.int(u8);
        _ = try r.int(u64);
        const dim = try r.int(u32);
        try testing.expectEqualStrings(id, try r.blob());
        return .{ .meta = try r.blob(), .doc = try r.blob(), .vec = try r.floats(dim) };
    }

    const Recent = struct { ranked: bool, more: bool, next: []const u8, whole: u32, ids: []const u8 };

    /// An mp_recent reply asked for with include = 0: its header, and its ids
    /// joined with commas.
    fn recent(self: *Harness, args: []const []const u8) !Recent {
        const a = self.arena.allocator();
        var r = codec.Reader.init(try self.value(mpRecent, args));
        const n = try r.int(u32);
        const ranked = (try r.int(u8)) != 0;
        const more = (try r.int(u8)) != 0;
        const next = try std.fmt.allocPrint(a, "{d}", .{try r.int(u64)});
        _ = try r.int(u32);
        const whole_rows = try r.int(u32);
        var out: std.ArrayList(u8) = .empty;
        for (0..n) |i| {
            if (i > 0) try out.append(a, ',');
            try out.appendSlice(a, try r.blob());
            if (!ranked) _ = try r.blob();
        }
        try testing.expect(r.done());
        return .{ .ranked = ranked, .more = more, .next = next, .whole = whole_rows, .ids = out.items };
    }

    /// Ids of an mp_lexical reply asked for with include = 0, best first.
    fn lexIds(self: *Harness, ns: []const u8, query: []const u8, where: []const u8) ![]const u8 {
        const a = self.arena.allocator();
        var r = codec.Reader.init(try self.value(mpLexical, &.{ ns, "0", "1000", where, query }));
        const n = try r.int(u32);
        _ = try r.int(u32);
        var out: std.ArrayList(u8) = .empty;
        var last: f32 = std.math.inf(f32);
        for (0..n) |i| {
            if (i > 0) try out.append(a, ',');
            try out.appendSlice(a, try r.blob());
            const score: f32 = @bitCast(try r.int(u32));
            try testing.expect(score > 0 and score <= last);
            last = score;
        }
        try testing.expect(r.done());
        return out.items;
    }

    /// Ids of an mp_get reply, joined with commas.
    fn getIds(self: *Harness, args: []const []const u8) ![]const u8 {
        var r = codec.Reader.init(try self.value(mpGet, args));
        const n = try r.int(u32);
        _ = try r.int(u8);
        _ = try r.int(u64);
        _ = try r.int(u32);
        var out: std.ArrayList(u8) = .empty;
        for (0..n) |i| {
            if (i > 0) try out.append(self.arena.allocator(), ',');
            try out.appendSlice(self.arena.allocator(), try r.blob());
        }
        try testing.expect(r.done());
        return out.items;
    }
};

const sample = [_]Harness.Drawer{
    .{ .id = "d1", .meta = "{\"wing\":\"code\",\"room\":\"auth\",\"n\":1}", .doc = "the quick brown fox", .vec = &.{ 1, 0, 0 } },
    .{ .id = "d2", .meta = "{\"wing\":\"code\",\"room\":\"db\",\"n\":2}", .doc = "jumps over\nthe lazy dog", .vec = &.{ 0, 1, 0 } },
    .{ .id = "d3", .meta = "{\"wing\":\"notes\",\"room\":\"auth\",\"n\":3}", .doc = "héllo wörld \x00 raw", .vec = &.{ 0.9, 0.1, 0 } },
};

test "open, write, read back verbatim" {
    const h = try Harness.create();
    defer h.destroy();

    try testing.expectEqualStrings("not_found", try h.failure(mpOpen, &.{ "p.drawers", "0" }));
    _ = try h.value(mpOpen, &.{ "p.drawers", "1" });
    const written = try h.value(mpUpsert, &.{ "p.drawers", "add", try h.batch(&sample) });
    try testing.expectEqual(@as(u32, 3), std.mem.readInt(u32, written[0..4], .little));
    try testing.expectEqual(@as(u64, 3), std.mem.readInt(u64, written[4..12], .little));

    const opened = try h.value(mpOpen, &.{ "p.drawers", "0" });
    try testing.expectEqual(@as(u32, 3), std.mem.readInt(u32, opened[0..4], .little));

    // Everything, with every part included.
    var r = codec.Reader.init(try h.value(mpGet, &.{ "p.drawers", "7" }));
    try testing.expectEqual(@as(u32, 3), try r.int(u32));
    try testing.expectEqual(@as(u8, 0), try r.int(u8));
    _ = try r.int(u64);
    try testing.expectEqual(@as(u32, 3), try r.int(u32));
    for (sample) |d| {
        try testing.expectEqualStrings(d.id, try r.blob());
        try testing.expectEqualStrings(d.meta, try r.blob());
        try testing.expectEqualStrings(d.doc, try r.blob());
        const v = try r.floats(3);
        try testing.expectEqual(d.vec[0], v[0]);
        try testing.expectEqual(d.vec[1], v[1]);
    }
    try testing.expect(r.done());

    // Filters, ids, paging.
    try testing.expectEqualStrings("d1,d2", try h.getIds(&.{ "p.drawers", "0", "", "", "", "{\"wing\":\"code\"}" }));
    try testing.expectEqualStrings("d3", try h.getIds(&.{ "p.drawers", "0", "", "", "", "{\"n\":{\"$gte\":3}}" }));
    try testing.expectEqualStrings("d2", try h.getIds(&.{ "p.drawers", "0", "", "", "", "", "{\"$contains\":\"lazy\"}" }));
    try testing.expectEqualStrings("d3,d1", try h.getIds(&.{ "p.drawers", "0", "", "", "", "", "", try h.idList(&.{ "d3", "nope", "d1" }) }));
    try testing.expectEqualStrings("d2", try h.getIds(&.{ "p.drawers", "0", "1", "1" }));
    try testing.expectEqualStrings("d2,d3", try h.getIds(&.{ "p.drawers", "0", "", "", "1" }));
    try testing.expectEqualStrings("", try h.getIds(&.{ "p.drawers", "0", "0" }));

    const refused = try h.failure(mpGet, &.{ "p.drawers", "0", "", "", "", "{\"wing\":{\"$regex\":\"c\"}}" });
    try testing.expect(std.mem.startsWith(u8, refused, "unsupported_filter"));
}

test "query ranks by cosine distance and filters first" {
    const h = try Harness.create();
    defer h.destroy();
    _ = try h.value(mpOpen, &.{ "q", "1" });
    _ = try h.value(mpUpsert, &.{ "q", "upsert", try h.batch(&sample) });

    const q = try h.queries(3, &.{ &.{ 1, 0, 0 }, &.{ 0, 2, 0 } });
    var r = codec.Reader.init(try h.value(mpQuery, &.{ "q", "1", "2", "", "", q }));
    try testing.expectEqual(@as(u32, 2), try r.int(u32));
    try testing.expectEqual(@as(u32, 3), try r.int(u32));

    try testing.expectEqual(@as(u32, 2), try r.int(u32));
    try testing.expectEqualStrings("d1", try r.blob());
    try testing.expectApproxEqAbs(@as(f32, 0), @as(f32, @bitCast(try r.int(u32))), 1e-6);
    try testing.expectEqualStrings("the quick brown fox", try r.blob());
    try testing.expectEqualStrings("d3", try r.blob());
    const d3: f32 = @bitCast(try r.int(u32));
    try testing.expectApproxEqAbs(@as(f32, 1.0 - 0.9 / @sqrt(0.82)), d3, 1e-5);
    _ = try r.blob();

    try testing.expectEqual(@as(u32, 2), try r.int(u32));
    try testing.expectEqualStrings("d2", try r.blob());
    try testing.expectApproxEqAbs(@as(f32, 0), @as(f32, @bitCast(try r.int(u32))), 1e-6);
    _ = try r.blob();
    try testing.expectEqualStrings("d3", try r.blob());
    _ = try r.int(u32);
    _ = try r.blob();
    try testing.expect(r.done());

    // The filter decides who is scored at all.
    var f = codec.Reader.init(try h.value(mpQuery, &.{ "q", "0", "5", "{\"wing\":\"notes\"}", "", try h.queries(3, &.{&.{ 0, 1, 0 }}) }));
    _ = try f.int(u32);
    _ = try f.int(u32);
    try testing.expectEqual(@as(u32, 1), try f.int(u32));
    try testing.expectEqualStrings("d3", try f.blob());

    const mismatch = try h.failure(mpQuery, &.{ "q", "0", "5", "", "", try h.queries(2, &.{&.{ 0, 1 }}) });
    try testing.expect(std.mem.startsWith(u8, mismatch, "dimension_mismatch"));
}

test "a refused batch writes nothing" {
    const h = try Harness.create();
    defer h.destroy();
    _ = try h.value(mpOpen, &.{ "a", "1" });
    _ = try h.value(mpUpsert, &.{ "a", "add", try h.batch(&sample) });

    const dup = [_]Harness.Drawer{
        .{ .id = "new", .meta = "{}", .doc = "x", .vec = &.{ 1, 1, 1 } },
        .{ .id = "d2", .meta = "{}", .doc = "y", .vec = &.{ 1, 1, 1 } },
    };
    try testing.expect(std.mem.startsWith(u8, try h.failure(mpUpsert, &.{ "a", "add", try h.batch(&dup) }), "duplicate_id"));

    const bad_meta = [_]Harness.Drawer{
        .{ .id = "new", .meta = "{}", .doc = "x", .vec = &.{ 1, 1, 1 } },
        .{ .id = "worse", .meta = "[1,2]", .doc = "y", .vec = &.{ 1, 1, 1 } },
    };
    try testing.expect(std.mem.startsWith(u8, try h.failure(mpUpsert, &.{ "a", "upsert", try h.batch(&bad_meta) }), "bad_metadata"));

    const wrong_dim = [_]Harness.Drawer{.{ .id = "new", .meta = "{}", .doc = "x", .vec = &.{ 1, 1 } }};
    try testing.expect(std.mem.startsWith(u8, try h.failure(mpUpsert, &.{ "a", "upsert", try h.batch(&wrong_dim) }), "dimension_mismatch"));

    try testing.expectEqualStrings("d1,d2,d3", try h.getIds(&.{ "a", "0" }));
    try testing.expectEqual(@as(usize, 3), h.store.countPrefix("mp/a/r/"));
}

test "upsert keeps a row's place; the index rebuilds from the store in order" {
    const h = try Harness.create();
    defer h.destroy();
    _ = try h.value(mpOpen, &.{ "o", "1" });
    _ = try h.value(mpUpsert, &.{ "o", "add", try h.batch(&sample) });

    const again = [_]Harness.Drawer{
        .{ .id = "d1", .meta = "{\"wing\":\"moved\"}", .doc = "rewritten", .vec = &.{ 0, 0, 1 } },
        .{ .id = "d4", .meta = "{\"wing\":\"code\"}", .doc = "fourth", .vec = &.{ 0, 0, 1 } },
    };
    _ = try h.value(mpUpsert, &.{ "o", "upsert", try h.batch(&again) });
    try testing.expectEqualStrings("d1,d2,d3,d4", try h.getIds(&.{ "o", "0" }));
    try testing.expectEqualStrings("d1", try h.getIds(&.{ "o", "0", "", "", "", "{\"wing\":\"moved\"}" }));

    // Forget the index, as a restart would, and read again from the store.
    index.resetAll();
    try testing.expectEqualStrings("d1,d2,d3,d4", try h.getIds(&.{ "o", "0" }));
    var r = codec.Reader.init(try h.value(mpGet, &.{ "o", "1", "", "", "", "", "", try h.idList(&.{"d1"}) }));
    _ = try r.int(u32);
    _ = try r.int(u8);
    _ = try r.int(u64);
    _ = try r.int(u32);
    try testing.expectEqualStrings("d1", try r.blob());
    try testing.expectEqualStrings("rewritten", try r.blob());

    // New rows continue the sequence after a rebuild.
    const more = [_]Harness.Drawer{.{ .id = "d0", .meta = "{}", .doc = "last", .vec = &.{ 1, 0, 0 } }};
    _ = try h.value(mpUpsert, &.{ "o", "add", try h.batch(&more) });
    try testing.expectEqualStrings("d1,d2,d3,d4,d0", try h.getIds(&.{ "o", "0" }));
}

test "an acknowledged write is on disk; a checkpoint empties the log" {
    // Needs the engine changes: upstream answers before its WAL writer has
    // run and never truncates the log in sync_writes mode.
    if (!durable_ack or !can_checkpoint) return error.SkipZigTest;

    const compat = wormdb.core.compat;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try compat.Dir.realPathAlloc(tmp.dir, testing.allocator, ".");
    defer testing.allocator.free(dir);
    const wal_path = try std.fmt.allocPrint(testing.allocator, "{s}/wormdb.wal", .{dir});
    defer testing.allocator.free(wal_path);
    const snapshot_path = try std.fmt.allocPrint(testing.allocator, "{s}/wormdb.snapshot", .{dir});
    defer testing.allocator.free(snapshot_path);
    const config = wormdb.core.config.Config{ .wal_path = wal_path, .snapshot_path = snapshot_path, .sync_writes = true };

    {
        const h = try Harness.open(config);
        defer h.destroy();
        try h.store.startBackgroundTasks();

        _ = try h.value(mpOpen, &.{ "x", "1" });
        _ = try h.value(mpUpsert, &.{ "x", "add", try h.batch(&sample) });
        // The reply is behind the barrier: nothing of it is still queued.
        const on_disk = try h.store.walSize();
        try testing.expect(on_disk > 0);
        try testing.expectEqual(on_disk, try h.store.walSize());

        // Below the floor nothing happens; at or above it the log is emptied.
        var skipped = codec.Reader.init(try h.value(mpCheckpoint, &.{"1000000000"}));
        try testing.expectEqual(@as(u8, 0), try skipped.int(u8));
        try testing.expectEqual(@as(u64, on_disk), try skipped.int(u64));
        var done = codec.Reader.init(try h.value(mpCheckpoint, &.{"1"}));
        try testing.expectEqual(@as(u8, 1), try done.int(u8));
        try testing.expectEqual(@as(usize, 0), try h.store.walSize());

        const gone = try h.value(mpDelete, &.{ "x", "", try h.idList(&.{"d2"}) });
        try testing.expectEqual(@as(u32, 1), std.mem.readInt(u32, gone[0..4], .little));
        try testing.expect(try h.store.walSize() > 0);
    }
    {
        // Snapshot plus the short log written after it.
        const h = try Harness.open(config);
        defer h.destroy();
        try testing.expectEqualStrings("d1,d3", try h.getIds(&.{ "x", "0" }));
    }
}

/// Rows of `ns` that have a vector of the index's own, by the index's count,
/// which must also be every copy the index holds.
fn ownVectors(h: *Harness, ns: []const u8) !u64 {
    const count = try statOf(h, ns, "own_vectors");
    // One collection at a time here: what the rows say is what is held.
    try testing.expectEqual(count, @as(u64, index.vectors_held.load(.monotonic)));
    return count;
}

/// One number out of `mp_stats`.
fn statOf(h: *Harness, ns: []const u8, comptime name: []const u8) !u64 {
    const stats = try h.value(mpStats, &.{ns});
    const label = "\"" ++ name ++ "\":";
    const at = (std.mem.indexOf(u8, stats, label) orelse return error.TestUnexpectedResult) + label.len;
    const end = std.mem.indexOfAnyPos(u8, stats, at, ",}") orelse return error.TestUnexpectedResult;
    return std.fmt.parseInt(u64, stats[at..end], 10);
}

test "a restarted index reads vectors where the store keeps them, whatever is written after" {
    // Needs the engine changes: a snapshot to restart from, and the engine's
    // word on which of its bytes stay put.
    if (!can_checkpoint or !index.borrows) return error.SkipZigTest;

    const compat = wormdb.core.compat;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try compat.Dir.realPathAlloc(tmp.dir, testing.allocator, ".");
    defer testing.allocator.free(dir);
    const wal_path = try std.fmt.allocPrint(testing.allocator, "{s}/wormdb.wal", .{dir});
    defer testing.allocator.free(wal_path);
    const snapshot_path = try std.fmt.allocPrint(testing.allocator, "{s}/wormdb.snapshot", .{dir});
    defer testing.allocator.free(snapshot_path);
    const config = wormdb.core.config.Config{ .wal_path = wal_path, .snapshot_path = snapshot_path, .sync_writes = true };

    const dim = 8;
    const n = 600;
    const T = struct {
        /// Row `i`'s vector: never zero, and no two rows alike.
        fn vector(i: usize) [dim]f32 {
            var prng = std.Random.DefaultPrng.init(1000 + i);
            const random = prng.random();
            var v: [dim]f32 = undefined;
            for (&v) |*x| x.* = random.floatNorm(f32);
            v[i % dim] += 4;
            return v;
        }

        /// Rows `first` up to `last`, as an mp_upsert batch.
        fn rows(h: *Harness, first: usize, last: usize) ![]const u8 {
            var w = codec.Writer.init(h.arena.allocator());
            try w.int(u32, @intCast(last - first));
            try w.int(u32, dim);
            for (first..last) |i| {
                var buf: [32]u8 = undefined;
                try w.blob(try std.fmt.bufPrint(&buf, "r{d}", .{i}));
                try w.blob(if (i % 3 == 0) "{\"g\":1}" else "{\"g\":2}");
                try w.blob(try std.fmt.bufPrint(&buf, "document {d}", .{i}));
                try w.floats(&vector(i));
            }
            return w.slice();
        }

        /// The ids of rows `first` up to `last`.
        fn ids(h: *Harness, first: usize, last: usize) ![]const u8 {
            var w = codec.Writer.init(h.arena.allocator());
            try w.int(u32, @intCast(last - first));
            for (first..last) |i| {
                var buf: [32]u8 = undefined;
                try w.blob(try std.fmt.bufPrint(&buf, "r{d}", .{i}));
            }
            return w.slice();
        }

        /// Three rows asked for exactly, and three vectors that are no row's.
        fn queries(h: *Harness) ![]const u8 {
            var w = codec.Writer.init(h.arena.allocator());
            try w.int(u32, 6);
            try w.int(u32, dim);
            for ([_]usize{ 3, 77, 599, 7001, 7002, 7003 }) |i| try w.floats(&vector(i));
            return w.slice();
        }

        /// The one row nearest to `vec`, which must be `id`, at no distance.
        fn expectAt(h: *Harness, vec: []const f32, id: []const u8) !void {
            var r = codec.Reader.init(try h.value(mpQuery, &.{ "b", "0", "1", "", "", try h.queries(dim, &.{vec}) }));
            _ = try r.int(u32);
            _ = try r.int(u32);
            try testing.expectEqual(@as(u32, 1), try r.int(u32));
            try testing.expectEqualStrings(id, try r.blob());
            const distance: f32 = @bitCast(try r.int(u32));
            try testing.expect(distance < 1e-6);
        }

        /// With the first pass and without it: one answer, which is returned.
        fn bothWays(h: *Harness, include: []const u8) ![]const u8 {
            coarse.min_rows = std.math.maxInt(usize);
            const full = try h.value(mpQuery, &.{ "b", include, "25", "", "", try queries(h) });
            coarse.min_rows = 0;
            try testing.expectEqualSlices(u8, full, try h.value(mpQuery, &.{ "b", include, "25", "", "", try queries(h) }));
            return full;
        }
    };
    const min_rows = coarse.min_rows;
    defer coarse.min_rows = min_rows;

    // The process that writes the rows: 600 go into the snapshot, two more
    // stay in the log. All of them are its own writes, so it holds a copy of
    // every vector.
    var first_answer: []u8 = &.{};
    defer testing.allocator.free(first_answer);
    {
        const h = try Harness.open(config);
        defer h.destroy();
        try h.store.startBackgroundTasks();
        _ = try h.value(mpOpen, &.{ "b", "1" });
        _ = try h.value(mpUpsert, &.{ "b", "add", try T.rows(h, 0, n) });
        var done = codec.Reader.init(try h.value(mpCheckpoint, &.{"1"}));
        try testing.expectEqual(@as(u8, 1), try done.int(u8));
        _ = try h.value(mpUpsert, &.{ "b", "add", try T.rows(h, n, n + 2) });
        try testing.expectEqual(@as(u64, if (index.stable_writes) 0 else n + 2), try ownVectors(h, "b"));
        first_answer = try testing.allocator.dupe(u8, try T.bothWays(h, "7"));
    }

    // The process that finds them: the same answers to the byte, embeddings
    // included, out of the store's own bytes. With `stable_writes`, WAL-replayed
    // records also live in immutable slabs so 0 vectors are copied; otherwise only
    // the two rows that were still in the log were copied.
    var second_answer: []u8 = &.{};
    defer testing.allocator.free(second_answer);
    {
        const h = try Harness.open(config);
        defer h.destroy();
        try h.store.startBackgroundTasks();
        try testing.expectEqualSlices(u8, first_answer, try T.bothWays(h, "7"));
        try testing.expectEqual(@as(u64, if (index.stable_writes) 0 else 2), try ownVectors(h, "b"));

        // New metadata leaves a row's vector where it is.
        try testing.expectEqual(@as(u32, 1), try h.updated("b", "2", try h.patches(INC_META, dim, &.{.{ .id = "r5", .meta = "{\"g\":9}" }})));
        try testing.expectEqual(@as(u64, if (index.stable_writes) 0 else 2), try ownVectors(h, "b"));
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&T.vector(5)), std.mem.sliceAsBytes((try h.whole("b", "r5")).vec));
        try T.expectAt(h, &T.vector(5), "r5");

        // A new vector is borrowed from the store's live slab (or copied without
        // `stable_writes`), by either door, and a second one takes the place of the first.
        const turned = [dim]f32{ -3, 1, 4, 1, -5, 9, 2, -6 };
        const again = [dim]f32{ 2, 7, -1, 8, 2, -8, 1, 8 };
        const other = [_]Harness.Drawer{.{ .id = "r7", .meta = "{\"g\":2}", .doc = "rewritten", .vec = &turned }};
        _ = try h.value(mpUpsert, &.{ "b", "upsert", try h.batch(&other) });
        try testing.expectEqual(@as(u64, if (index.stable_writes) 0 else 3), try ownVectors(h, "b"));
        try testing.expectEqual(@as(u32, 1), try h.updated("b", "4", try h.patches(INC_EMB, dim, &.{.{ .id = "r9", .vec = &turned }})));
        try testing.expectEqual(@as(u32, 1), try h.updated("b", "4", try h.patches(INC_EMB, dim, &.{.{ .id = "r9", .vec = &again }})));
        try testing.expectEqual(@as(u64, if (index.stable_writes) 0 else 4), try ownVectors(h, "b"));
        try T.expectAt(h, &turned, "r7");
        try T.expectAt(h, &again, "r9");
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&again), std.mem.sliceAsBytes((try h.whole("b", "r9")).vec));

        // Behind the index's back, the store's own keys overwritten and
        // removed. The index is out of date about them, as it would have been
        // before, but what it reads is still there and still what it was.
        try h.store.set("mp/b/r/r13", "not a record", false);
        try h.store.delete("mp/b/r/r14");
        try T.expectAt(h, &T.vector(13), "r13");
        try T.expectAt(h, &T.vector(14), "r14");
        _ = try T.bothWays(h, "4");

        // A deleted row keeps its place and its vector until the rows are
        // squeezed together; then every row that stays takes its own along.
        _ = try h.value(mpDelete, &.{ "b", "", try h.idList(&.{ "r11", "r13", "r14", "r600" }) });
        try testing.expectEqual(@as(u64, if (index.stable_writes) 0 else 4), try ownVectors(h, "b"));
        _ = try h.value(mpDelete, &.{ "b", "", try T.ids(h, 100, 420) });
        const count = try h.value(mpCount, &.{"b"});
        try testing.expectEqual(@as(u64, n + 2 - 4 - 320), std.mem.readInt(u64, count[0..8], .little));
        try testing.expectEqual(@as(u64, if (index.stable_writes) 0 else 3), try ownVectors(h, "b")); // r7, r9, r601
        try T.expectAt(h, &T.vector(3), "r3");
        try T.expectAt(h, &T.vector(420), "r420");
        try T.expectAt(h, &T.vector(599), "r599");
        try T.expectAt(h, &T.vector(601), "r601");
        try T.expectAt(h, &turned, "r7");
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&T.vector(420)), std.mem.sliceAsBytes((try h.whole("b", "r420")).vec));

        // A record the next start cannot use: its metadata is not an object.
        const broken = try index.encodeRecord(h.arena.allocator(), 5000, &turned, "[1,2]", "");
        try h.store.set("mp/b/r/broken", broken, false);
        second_answer = try testing.allocator.dupe(u8, try T.bothWays(h, "7"));
    }

    // Once more, without a snapshot in between: everything the second process
    // wrote comes out of the log (in immutable slabs with `stable_writes`, or
    // copied otherwise), and the rest is still read where the store keeps it.
    {
        const h = try Harness.open(config);
        defer h.destroy();
        try h.store.startBackgroundTasks();
        try testing.expectEqualSlices(u8, second_answer, try T.bothWays(h, "7"));
        try testing.expectEqual(@as(u64, if (index.stable_writes) 0 else 5), try ownVectors(h, "b"));
        _ = try h.value(mpDrop, &.{"b"});
        try testing.expectEqual(@as(u64, 0), try ownVectors(h, "b"));
    }
}

/// Stands in for what a real server does when it is told to stop: taking its
/// address down, and ending the process.
const Leaving = struct {
    var withdrawn: std.atomic.Value(u32) = .init(0);
    var left: std.atomic.Value(u32) = .init(0);

    fn withdraw() void {
        _ = withdrawn.fetchAdd(1, .seq_cst);
    }

    fn end() void {
        left.store(1, .seq_cst);
    }

    /// Waits for the thread that does the leaving, then makes the next
    /// mp_retire a first one again.
    fn settle() !void {
        const compat = wormdb.core.compat;
        const deadline = compat.nowNs() + 30 * std.time.ns_per_s;
        while (left.load(.seq_cst) == 0) {
            if (compat.nowNs() > deadline) return error.StillLeaving;
            compat.Futex.timedWait(&left, 0, 1_000_000);
        }
        left.store(0, .seq_cst);
        retiring.store(false, .seq_cst);
    }
};

test "told to stop, the server folds a long log by itself and then leaves" {
    if (!durable_ack or !can_checkpoint) return error.SkipZigTest;

    const compat = wormdb.core.compat;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try compat.Dir.realPathAlloc(tmp.dir, testing.allocator, ".");
    defer testing.allocator.free(dir);
    const wal_path = try std.fmt.allocPrint(testing.allocator, "{s}/wormdb.wal", .{dir});
    defer testing.allocator.free(wal_path);
    const snapshot_path = try std.fmt.allocPrint(testing.allocator, "{s}/wormdb.snapshot", .{dir});
    defer testing.allocator.free(snapshot_path);
    const config = wormdb.core.config.Config{ .wal_path = wal_path, .snapshot_path = snapshot_path, .sync_writes = true };

    on_retire = Leaving.withdraw;
    leave_process = Leaving.end;
    defer {
        on_retire = null;
        leave_process = exitNow;
    }
    Leaving.withdrawn.store(0, .seq_cst);

    {
        const h = try Harness.open(config);
        defer h.destroy();
        try h.store.startBackgroundTasks();
        _ = try h.value(mpOpen, &.{ "r", "1" });
        _ = try h.value(mpUpsert, &.{ "r", "add", try h.batch(&sample) });
        const on_disk = try h.store.walSize();
        try testing.expect(on_disk > 0);

        // A request it cannot read does not send the server away.
        try testing.expect(std.mem.startsWith(u8, try h.failure(mpRetire, &.{"soon"}), "bad_request"));
        try testing.expectEqual(@as(u32, 0), Leaving.withdrawn.load(.seq_cst));

        // A short log is left as it is: the next start replays it.
        _ = try h.value(mpPing, &.{});
        try testing.expectEqualSlices(u8, &.{1}, try h.value(mpRetire, &.{"1000000000"}));
        // Nobody new attaches to a server that is leaving; who is attached is
        // still answered.
        try testing.expectEqualStrings("retiring", try h.failure(mpPing, &.{}));
        try testing.expectEqualStrings("d1,d2,d3", try h.getIds(&.{ "r", "0" }));
        try Leaving.settle();
        try testing.expectEqual(@as(u32, 1), Leaving.withdrawn.load(.seq_cst));
        try testing.expectEqual(on_disk, try h.store.walSize());

        // A long one is folded into the snapshot, after the answer. Told
        // twice, the server still leaves once.
        try testing.expectEqualSlices(u8, &.{1}, try h.value(mpRetire, &.{"1"}));
        try testing.expectEqualSlices(u8, &.{1}, try h.value(mpRetire, &.{"1"}));
        try Leaving.settle();
        try testing.expectEqual(@as(u32, 2), Leaving.withdrawn.load(.seq_cst));
        try testing.expectEqual(@as(usize, 0), try h.store.walSize());
    }
    {
        const h = try Harness.open(config);
        defer h.destroy();
        try testing.expectEqualStrings("d1,d2,d3", try h.getIds(&.{ "r", "0" }));
    }
}

/// A batch of `count` drawers named from `first` on, each with a document of
/// `doc_bytes`.
fn filler(h: *Harness, first: usize, count: usize, doc_bytes: usize) ![]const u8 {
    const a = h.arena.allocator();
    const doc = try a.alloc(u8, doc_bytes);
    @memset(doc, 'x');
    const drawers = try a.alloc(Harness.Drawer, count);
    for (drawers, first..) |*d, i| d.* = .{
        .id = try std.fmt.allocPrint(a, "k{d}", .{i}),
        .meta = "{}",
        .doc = doc,
        .vec = &.{ 1, 0.5, 0.25 },
    };
    return h.batch(drawers);
}

fn fileSize(path: []const u8) !u64 {
    const compat = wormdb.core.compat;
    const file = try compat.Dir.openFile(compat.cwd(), path, .{});
    defer compat.File.close(file);
    return (try compat.File.stat(file)).size;
}

test "told to stop, the server folds a log that is long against its snapshot" {
    if (!durable_ack or !can_checkpoint) return error.SkipZigTest;

    const compat = wormdb.core.compat;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try compat.Dir.realPathAlloc(tmp.dir, testing.allocator, ".");
    defer testing.allocator.free(dir);
    const wal_path = try std.fmt.allocPrint(testing.allocator, "{s}/wormdb.wal", .{dir});
    defer testing.allocator.free(wal_path);
    const snapshot_path = try std.fmt.allocPrint(testing.allocator, "{s}/wormdb.snapshot", .{dir});
    defer testing.allocator.free(snapshot_path);
    const config = wormdb.core.config.Config{ .wal_path = wal_path, .snapshot_path = snapshot_path, .sync_writes = true };

    on_retire = Leaving.withdraw;
    leave_process = Leaving.end;
    defer {
        on_retire = null;
        leave_process = exitNow;
    }

    {
        const h = try Harness.open(config);
        defer h.destroy();
        try h.store.startBackgroundTasks();
        // The rule at a size a test can write: 4 KiB of log at least, and a
        // quarter of the snapshot.
        fold_when_leaving = .{ .least = 4096, .share = 4 };
        _ = try h.value(mpOpen, &.{ "r", "1" });

        // No snapshot yet, so the least there is to fold decides; less is
        // left for the next start to replay.
        try testing.expectEqual(@as(u64, 4096), try statOf(h, "r", "fold_leaving_bytes"));
        _ = try h.value(mpUpsert, &.{ "r", "add", try filler(h, 0, 2, 1024) });
        const short = try h.store.walSize();
        try testing.expect(short > 0 and short < 4096);
        try testing.expectEqualSlices(u8, &.{1}, try h.value(mpRetire, &.{}));
        try Leaving.settle();
        try testing.expectEqual(short, try h.store.walSize());
        try testing.expectError(error.FileNotFound, fileSize(snapshot_path));

        // 40 KiB more: folded.
        _ = try h.value(mpUpsert, &.{ "r", "add", try filler(h, 2, 40, 1024) });
        _ = try h.value(mpRetire, &.{});
        try Leaving.settle();
        try testing.expectEqual(@as(usize, 0), try h.store.walSize());
        const snapshot = try fileSize(snapshot_path);
        try testing.expect(snapshot > 40 * 1024);
        try testing.expectEqual(snapshot / 4, try statOf(h, "r", "fold_leaving_bytes"));

        // Now the same 4 KiB and more are short against what a fold would
        // rewrite, and stay in the log.
        _ = try h.value(mpUpsert, &.{ "r", "add", try filler(h, 42, 6, 1024) });
        const some = try h.store.walSize();
        try testing.expect(some > 4096 and some < snapshot / 4);
        _ = try h.value(mpRetire, &.{});
        try Leaving.settle();
        try testing.expectEqual(some, try h.store.walSize());
        try testing.expectEqual(snapshot, try fileSize(snapshot_path));

        // Past a quarter of it they are folded, and the next log is measured
        // against the snapshot that made.
        _ = try h.value(mpUpsert, &.{ "r", "add", try filler(h, 48, 8, 1024) });
        try testing.expect(try h.store.walSize() >= snapshot / 4);
        _ = try h.value(mpRetire, &.{});
        try Leaving.settle();
        try testing.expectEqual(@as(usize, 0), try h.store.walSize());
        const grown = try fileSize(snapshot_path);
        try testing.expect(grown > snapshot);
        try testing.expectEqual(grown / 4, try statOf(h, "r", "fold_leaving_bytes"));

        // A size the caller names still decides alone.
        _ = try h.value(mpUpsert, &.{ "r", "add", try filler(h, 56, 1, 16) });
        _ = try h.value(mpRetire, &.{"1"});
        try Leaving.settle();
        try testing.expectEqual(@as(usize, 0), try h.store.walSize());
    }
    {
        const h = try Harness.open(config);
        defer h.destroy();
        try testing.expectEqual(@as(u64, 57), try statOf(h, "r", "count"));
    }
}

test "a server that runs on folds a long log by itself, while it is written to" {
    if (!durable_ack or !can_checkpoint) return error.SkipZigTest;

    const compat = wormdb.core.compat;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try compat.Dir.realPathAlloc(tmp.dir, testing.allocator, ".");
    defer testing.allocator.free(dir);
    const wal_path = try std.fmt.allocPrint(testing.allocator, "{s}/wormdb.wal", .{dir});
    defer testing.allocator.free(wal_path);
    const snapshot_path = try std.fmt.allocPrint(testing.allocator, "{s}/wormdb.snapshot", .{dir});
    defer testing.allocator.free(snapshot_path);
    const config = wormdb.core.config.Config{ .wal_path = wal_path, .snapshot_path = snapshot_path, .sync_writes = true };

    var written: usize = 0;
    {
        const h = try Harness.open(config);
        defer h.destroy();
        try h.store.startBackgroundTasks();
        // The rule at a size a test can write: 16 KiB of log at least, and
        // half of the snapshot.
        fold_while_running = .{ .least = 16 * 1024, .share = 2 };
        _ = try h.value(mpOpen, &.{ "r", "1" });
        try testing.expectEqual(@as(u64, 16 * 1024), try statOf(h, "r", "fold_running_bytes"));

        // Under the least the log only grows.
        _ = try h.value(mpUpsert, &.{ "r", "add", try filler(h, 0, 8, 1024) });
        waitForFold();
        const short = try h.store.walSize();
        try testing.expect(short > 8 * 1024 and short < 16 * 1024);
        try testing.expectError(error.FileNotFound, fileSize(snapshot_path));

        // The write that takes it past the least has it folded.
        _ = try h.value(mpUpsert, &.{ "r", "add", try filler(h, 8, 16, 1024) });
        waitForFold();
        try testing.expectEqual(@as(usize, 0), try h.store.walSize());
        const snapshot = try fileSize(snapshot_path);
        try testing.expect(snapshot > 24 * 1024);
        try testing.expectEqual(@max(16 * 1024, snapshot / 2), try statOf(h, "r", "fold_running_bytes"));
        written = 24;

        // Nobody waits for a fold: writes go on while one is written, and
        // what they add stays in the log behind it.
        for (0..100) |_| {
            _ = try h.value(mpUpsert, &.{ "r", "add", try filler(h, written, 4, 1024) });
            written += 4;
        }
        // A write that returned while a fold was being written did not start
        // another; the next write does, if the log is long again by then.
        waitForFold();
        _ = try h.value(mpUpsert, &.{ "r", "add", try filler(h, written, 1, 16) });
        written += 1;
        waitForFold();
        try testing.expectEqual(@as(u64, written), try statOf(h, "r", "count"));
        // More than one fold got it there, each when the log was half of the
        // snapshot before it, and what is left is short against the last.
        const end = try fileSize(snapshot_path);
        try testing.expect(end > 4 * snapshot);
        try testing.expect(try h.store.walSize() < @max(16 * 1024, end / 2));

        // Against a snapshot of everything, the 24 KiB that were folded at
        // the start are short, and stay in the log.
        _ = try h.value(mpCheckpoint, &.{"0"});
        const whole = try fileSize(snapshot_path);
        _ = try h.value(mpUpsert, &.{ "r", "add", try filler(h, written, 24, 1024) });
        written += 24;
        waitForFold();
        const some = try h.store.walSize();
        try testing.expect(some > 16 * 1024 and some < whole / 2);
        try testing.expectEqual(whole, try fileSize(snapshot_path));
    }
    {
        // Snapshot and log together are everything that was answered.
        const h = try Harness.open(config);
        defer h.destroy();
        try testing.expectEqual(@as(u64, written), try statOf(h, "r", "count"));
        try testing.expectEqualStrings("k0,k423", try h.getIds(&.{ "r", "0", "", "", "", "", "", try h.idList(&.{ "k0", "k423" }) }));
    }
}

test "delete, facets, identity, drop" {
    const h = try Harness.create();
    defer h.destroy();
    _ = try h.value(mpOpen, &.{ "x", "1" });
    _ = try h.value(mpUpsert, &.{ "x", "add", try h.batch(&sample) });

    var f = codec.Reader.init(try h.value(mpFacets, &.{ "x", "wing" }));
    try testing.expectEqual(@as(u32, 2), try f.int(u32));
    try testing.expectEqualStrings("code", try f.blob());
    try testing.expectEqual(@as(u64, 2), try f.int(u64));
    try testing.expectEqualStrings("notes", try f.blob());
    try testing.expectEqual(@as(u64, 1), try f.int(u64));

    var g = codec.Reader.init(try h.value(mpFacets, &.{ "x", "room", "{\"wing\":\"code\"}", "1" }));
    try testing.expectEqual(@as(u32, 1), try g.int(u32));
    try testing.expectEqualStrings("auth", try g.blob());

    const res = try h.call(mpIdentity, &.{"x"});
    try testing.expect(res == .value and res.value == null);
    try testing.expect(try h.call(mpIdentity, &.{ "x", "{\"model\":\"m\"}" }) == .ok);
    try testing.expectEqualStrings("{\"model\":\"m\"}", try h.value(mpIdentity, &.{"x"}));

    const gone = try h.value(mpDelete, &.{ "x", "{\"wing\":\"code\"}", try h.idList(&.{ "d1", "d3", "d1" }) });
    try testing.expectEqual(@as(u32, 1), std.mem.readInt(u32, gone[0..4], .little));
    try testing.expectEqualStrings("d2,d3", try h.getIds(&.{ "x", "0" }));
    const by_where = try h.value(mpDelete, &.{ "x", "{\"n\":{\"$gt\":2}}" });
    try testing.expectEqual(@as(u32, 1), std.mem.readInt(u32, by_where[0..4], .little));
    const none = try h.value(mpDelete, &.{"x"});
    try testing.expectEqual(@as(u32, 0), std.mem.readInt(u32, none[0..4], .little));
    try testing.expectEqualStrings("d2", try h.getIds(&.{ "x", "0" }));

    _ = try h.value(mpDrop, &.{"x"});
    try testing.expectEqual(@as(usize, 0), h.store.countPrefix("mp/x/"));
    try testing.expectEqualStrings("not_found", try h.failure(mpCount, &.{"x"}));

    try testing.expect(std.mem.startsWith(u8, try h.failure(mpCount, &.{"bad/ns"}), "bad_request"));
}

test "a scan split across threads returns exactly what the serial scan returns" {
    const h = try Harness.create();
    defer h.destroy();
    _ = try h.value(mpOpen, &.{ "p", "1" });

    // Few distinct vectors over many rows: plenty of exact ties, which must
    // break the same way whichever thread scored them.
    const dim = 8;
    const n = 3000;
    var prng = std.Random.DefaultPrng.init(11);
    const random = prng.random();
    var w = codec.Writer.init(h.arena.allocator());
    try w.int(u32, n);
    try w.int(u32, dim);
    for (0..n) |i| {
        var id_buf: [16]u8 = undefined;
        try w.blob(try std.fmt.bufPrint(&id_buf, "r{d}", .{i}));
        try w.blob(if (i % 3 == 0) "{\"g\":1}" else "{\"g\":2}");
        try w.blob("");
        var vec: [dim]f32 = undefined;
        for (&vec) |*x| x.* = @floatFromInt(random.intRangeAtMost(i8, -2, 2));
        vec[0] += 0.5; // never the zero vector
        try w.floats(&vec);
    }
    _ = try h.value(mpUpsert, &.{ "p", "add", w.slice() });

    const q = try h.queries(dim, &.{ &.{ 1, 0.5, -1, 0, 2, 0, 0, 1 }, &.{ 0, 0, 1, 1, 0, -1, 0, 0 } });
    const saved = .{ parallel_min_floats, scan_chunk_floats };
    defer parallel_min_floats = saved[0];
    defer scan_chunk_floats = saved[1];
    pool.configure(4);
    scan_chunk_floats = 64 * dim; // 47 parts over the 3000 rows
    for ([_][]const u8{ "", "{\"g\":1}" }) |where| {
        parallel_min_floats = std.math.maxInt(usize);
        const serial = try h.value(mpQuery, &.{ "p", "0", "700", where, "", q });
        parallel_min_floats = 0;
        const parallel = try h.value(mpQuery, &.{ "p", "0", "700", where, "", q });
        try testing.expect(serial.len > 700 * 8);
        try testing.expectEqualSlices(u8, serial, parallel);
    }
}

test "the first pass never changes what a query returns" {
    const h = try Harness.create();
    defer h.destroy();
    _ = try h.value(mpOpen, &.{ "c", "1" });
    const a = h.arena.allocator();

    // Clusters at every scale, exact copies of one another (ties), zero rows.
    const dim = 40;
    const n = 6000;
    const clusters = 12;
    var prng = std.Random.DefaultPrng.init(23);
    const random = prng.random();
    const centres = try a.alloc(f32, clusters * dim);
    for (centres) |*x| x.* = random.floatNorm(f32);
    var vec: [dim]f32 = undefined;
    var w = codec.Writer.init(a);
    try w.int(u32, n);
    try w.int(u32, dim);
    for (0..n) |i| {
        var id_buf: [16]u8 = undefined;
        try w.blob(try std.fmt.bufPrint(&id_buf, "r{d}", .{i}));
        try w.blob(if (i % 3 == 0) "{\"g\":1}" else "{\"g\":2}");
        try w.blob("");
        const centre = centres[(i % clusters) * dim ..][0..dim];
        const scale: f32 = switch (i % 5) {
            0 => 1,
            1 => 1e-4,
            2 => 300,
            else => 0.02,
        };
        for (&vec, centre) |*x, c| x.* = scale * (c + 0.3 * random.floatNorm(f32));
        if (i % 50 == 7) @memcpy(&vec, centre);
        if (i % 400 == 13) @memset(&vec, 0);
        try w.floats(&vec);
    }
    _ = try h.value(mpUpsert, &.{ "c", "add", w.slice() });

    // More queries than one pass takes: near the clusters, on one of them
    // exactly, far from everything, very long and very short.
    const queries = 40;
    var qw = codec.Writer.init(a);
    try qw.int(u32, queries);
    try qw.int(u32, dim);
    for (0..queries) |i| {
        const centre = centres[(i % clusters) * dim ..][0..dim];
        for (&vec, centre) |*x, c| x.* = switch (i % 4) {
            0 => c + 0.2 * random.floatNorm(f32),
            1 => c,
            2 => random.floatNorm(f32),
            else => 1e-3 * (c + random.floatNorm(f32)),
        };
        if (i == 5) {
            for (&vec) |*x| x.* *= 1e6;
        }
        try qw.floats(&vec);
    }
    const q = qw.slice();

    const saved = .{ coarse.min_rows, coarse.parallel_min_bytes, coarse.part_bytes };
    defer coarse.min_rows = saved[0];
    defer coarse.parallel_min_bytes = saved[1];
    defer coarse.part_bytes = saved[2];
    pool.configure(4);
    coarse.part_bytes = 100 * dim;

    const Check = struct {
        /// Both ways of answering, byte for byte; returns the rows the first
        /// pass left to score, per query, on average.
        fn same(hh: *Harness, k: []const u8, where: []const u8, batch: []const u8) !u64 {
            const col = try index.acquire(&hh.store, "c");
            coarse.min_rows = std.math.maxInt(usize);
            const full = try hh.value(mpQuery, &.{ "c", "0", k, where, "", batch });
            try testing.expect(full.len > 8 + queries * 4);
            coarse.min_rows = 0;
            const before = .{ col.narrowed.load(.monotonic), col.narrowed_rows.load(.monotonic) };
            for ([_]usize{ std.math.maxInt(usize), 0 }) |threshold| {
                coarse.parallel_min_bytes = threshold;
                try testing.expectEqualSlices(u8, full, try hh.value(mpQuery, &.{ "c", "0", k, where, "", batch }));
            }
            const narrowed = col.narrowed.load(.monotonic) - before[0];
            return if (narrowed == 0) std.math.maxInt(u64) else (col.narrowed_rows.load(.monotonic) - before[1]) / narrowed;
        }
    };

    // Every query went through the first pass, and it left a fraction of the
    // rows: all of them, or the third that the filter kept.
    for ([_][]const u8{ "1", "10", "300" }) |k| try testing.expect(try Check.same(h, k, "", q) < n / 10);
    for ([_][]const u8{ "1", "10", "200" }) |k| try testing.expect(try Check.same(h, k, "{\"g\":1}", q) < n / 10);
    // Too many results for the rows there are: the full scan, as before.
    try testing.expectEqual(@as(u64, std.math.maxInt(u64)), try Check.same(h, "300", "{\"g\":1}", q));

    // Deleted rows, too few for the index to squeeze them out.
    var doomed = codec.Writer.init(a);
    try doomed.int(u32, 100);
    for (0..100) |i| {
        var id_buf: [16]u8 = undefined;
        try doomed.blob(try std.fmt.bufPrint(&id_buf, "r{d}", .{i * 31}));
    }
    const gone = try h.value(mpDelete, &.{ "c", "", doomed.slice() });
    try testing.expectEqual(@as(u32, 100), std.mem.readInt(u32, gone[0..4], .little));
    try testing.expect(try Check.same(h, "10", "", q) < n / 10);
    try testing.expect(try Check.same(h, "10", "{\"g\":2}", q) < n / 10);

    // A query that is not a number at one position: the full scan answers
    // that one, the first pass the others.
    const odd = try a.dupe(u8, q);
    @memcpy(odd[8 + 3 * dim * 4 ..][0..4], std.mem.asBytes(&std.math.nan(f32)));
    try testing.expect(try Check.same(h, "10", "", odd) < n / 10);

    // A row that is not a number: nothing is narrowed down, nothing changes.
    var bad = codec.Writer.init(a);
    try bad.int(u32, 1);
    try bad.int(u32, dim);
    try bad.blob("nan");
    try bad.blob("{\"g\":1}");
    try bad.blob("");
    @memset(&vec, 1);
    vec[2] = std.math.nan(f32);
    try bad.floats(&vec);
    _ = try h.value(mpUpsert, &.{ "c", "add", bad.slice() });
    try testing.expectEqual(@as(u64, std.math.maxInt(u64)), try Check.same(h, "10", "", q));
    try testing.expect(try Check.same(h, "10", "{\"g\":2}", q) < n / 10);

    // After a restart the copies are rebuilt from the store: the same again.
    index.resetAll();
    try testing.expect(try Check.same(h, "10", "{\"g\":2}", q) < n / 10);
}

test "update merges metadata, replaces what it carries, and never creates a row" {
    const h = try Harness.create();
    defer h.destroy();
    _ = try h.value(mpOpen, &.{ "u", "1" });
    _ = try h.value(mpUpsert, &.{ "u", "add", try h.batch(&sample) });

    // Metadata only: merged key by key, the rest of the record untouched.
    try testing.expectEqual(@as(u32, 1), try h.updated("u", "2", try h.patches(2, 0, &.{
        .{ .id = "ghost", .meta = "{\"room\":\"x\"}" },
        .{ .id = "d1", .meta = "{\"room\":\"moved\",\"extra\":true}" },
    })));
    const d1 = try h.whole("u", "d1");
    try testing.expectEqualStrings("{\"wing\":\"code\",\"room\":\"moved\",\"n\":1,\"extra\":true}", d1.meta);
    try testing.expectEqualStrings("the quick brown fox", d1.doc);
    try testing.expectEqual(@as(f32, 1), d1.vec[0]);
    try testing.expectEqualStrings("d1", try h.getIds(&.{ "u", "0", "", "", "", "{\"room\":\"moved\"}" }));
    try testing.expectEqualStrings("d3", try h.getIds(&.{ "u", "0", "", "", "", "{\"room\":\"auth\"}" }));
    try testing.expectEqualStrings("", try h.getIds(&.{ "u", "0", "", "", "", "", "", try h.idList(&.{"ghost"}) }));

    // Document and embedding: the metadata stays, the search follows.
    try testing.expectEqual(@as(u32, 1), try h.updated("u", "5", try h.patches(5, 3, &.{
        .{ .id = "d2", .doc = "rewritten", .vec = &.{ 0, 0, 1 } },
        .{ .id = "ghost", .doc = "never", .vec = &.{ 1, 1, 1 } },
    })));
    const d2 = try h.whole("u", "d2");
    try testing.expectEqualStrings(sample[1].meta, d2.meta);
    try testing.expectEqualStrings("rewritten", d2.doc);
    var q = codec.Reader.init(try h.value(mpQuery, &.{ "u", "0", "1", "", "", try h.queries(3, &.{&.{ 0, 0, 2 }}) }));
    _ = try q.int(u32);
    _ = try q.int(u32);
    try testing.expectEqual(@as(u32, 1), try q.int(u32));
    try testing.expectEqualStrings("d2", try q.blob());
    try testing.expectApproxEqAbs(@as(f32, 0), @as(f32, @bitCast(try q.int(u32))), 1e-6);

    // An id named twice gets its last entry, read against the stored record.
    try testing.expectEqual(@as(u32, 1), try h.updated("u", "2", try h.patches(2, 0, &.{
        .{ .id = "d3", .meta = "{\"a\":1}" },
        .{ .id = "d3", .meta = "{\"b\":2}" },
    })));
    try testing.expectEqualStrings("{\"wing\":\"notes\",\"room\":\"auth\",\"n\":3,\"b\":2}", (try h.whole("u", "d3")).meta);

    // A batch that cannot be applied in full changes nothing.
    const bad = try h.failure(mpUpdate, &.{ "u", "2", try h.patches(2, 0, &.{
        .{ .id = "d1", .meta = "{\"room\":\"lost\"}" },
        .{ .id = "d2", .meta = "[1]" },
    }) });
    try testing.expect(std.mem.startsWith(u8, bad, "bad_metadata"));
    const mismatch = try h.failure(mpUpdate, &.{ "u", "4", try h.patches(4, 2, &.{.{ .id = "d1", .vec = &.{ 1, 1 } }}) });
    try testing.expect(std.mem.startsWith(u8, mismatch, "dimension_mismatch"));
    try testing.expectEqualStrings(d1.meta, (try h.whole("u", "d1")).meta);
    // Nothing exists to mismatch with: skipped like any other missing id.
    try testing.expectEqual(@as(u32, 0), try h.updated("u", "4", try h.patches(4, 2, &.{.{ .id = "ghost", .vec = &.{ 1, 1 } }})));
    try testing.expect(std.mem.startsWith(u8, try h.failure(mpUpdate, &.{ "u", "0", "" }), "bad_request"));

    // Rows kept their place, and the store holds what the index says.
    try testing.expectEqualStrings("d1,d2,d3", try h.getIds(&.{ "u", "0" }));
    try testing.expectEqual(@as(usize, 3), h.store.countPrefix("mp/u/r/"));
    index.resetAll();
    try testing.expectEqualStrings("d1,d2,d3", try h.getIds(&.{ "u", "0" }));
    try testing.expectEqualStrings(d1.meta, (try h.whole("u", "d1")).meta);
    try testing.expectEqualStrings("rewritten", (try h.whole("u", "d2")).doc);
}

fn stamped(h: *Harness, id: []const u8, fields: []const u8) !Harness.Drawer {
    const meta = try std.fmt.allocPrint(h.arena.allocator(), "{{{s}}}", .{fields});
    return .{ .id = id, .meta = meta, .doc = id, .vec = &.{1} };
}

test "recent: rows with exact instants come back ranked" {
    const h = try Harness.create();
    defer h.destroy();
    _ = try h.value(mpOpen, &.{ "r", "1" });
    _ = try h.value(mpUpsert, &.{
        "r", "add",
        try h.batch(&.{
            try stamped(h, "a", "\"filed_at\":\"2026-01-01T00:00:00+00:00\",\"k\":\"x\""),
            try stamped(h, "b", "\"filed_at\":\"2026-03-01T12:00:00Z\",\"k\":\"x\""),
            // The same instant as b, written in another zone: the text decides.
            try stamped(h, "c", "\"filed_at\":\"2026-03-01T14:00:00+02:00\""),
            try stamped(h, "d", "\"k\":\"x\""),
            try stamped(h, "e", "\"filed_at\":\"\""),
            try stamped(h, "f", "\"filed_at\":7"),
            try stamped(h, "g", "\"filed_at\":\"2026-02-01T00:00:00+00:00\",\"k\":\"x\""),
            // The same text as b: storage order decides.
            try stamped(h, "h", "\"filed_at\":\"2026-03-01T12:00:00Z\""),
        }),
    });

    const top = try h.recent(&.{ "r", "0", "3", "", "filed_at" });
    try testing.expect(top.ranked and !top.more);
    try testing.expectEqualStrings("c,b,h", top.ids);
    try testing.expectEqual(@as(u32, 3), top.whole);
    try testing.expectEqualStrings("c,b,h,g,a", (try h.recent(&.{ "r", "0", "5", "", "filed_at" })).ids);
    // Rows without a timestamp fill what is left, in storage order.
    try testing.expectEqualStrings("c,b,h,g,a,d,e", (try h.recent(&.{ "r", "0", "7", "", "filed_at" })).ids);
    try testing.expectEqualStrings("c,b,h,g,a,d,e,f", (try h.recent(&.{ "r", "0", "100", "", "filed_at" })).ids);
    try testing.expectEqualStrings("b,g", (try h.recent(&.{ "r", "0", "2", "{\"k\":\"x\"}", "filed_at" })).ids);
    try testing.expectEqualStrings("b,g,a,d", (try h.recent(&.{ "r", "0", "9", "{\"k\":\"x\"}", "filed_at" })).ids);
    try testing.expectEqualStrings("", (try h.recent(&.{ "r", "0", "0", "", "filed_at" })).ids);
    // A field nobody has: everything is blank, storage order.
    try testing.expectEqualStrings("a,b,c", (try h.recent(&.{ "r", "0", "3", "", "nope" })).ids);

    // The included parts ride along, in the order of the ranking.
    var r = codec.Reader.init(try h.value(mpRecent, &.{ "r", "3", "2", "", "filed_at" }));
    try testing.expectEqual(@as(u32, 2), try r.int(u32));
    try testing.expectEqual(@as(u8, 1), try r.int(u8));
    _ = try r.int(u8);
    _ = try r.int(u64);
    _ = try r.int(u32);
    try testing.expectEqual(@as(u32, 2), try r.int(u32));
    try testing.expectEqualStrings("c", try r.blob());
    try testing.expectEqualStrings("{\"filed_at\":\"2026-03-01T14:00:00+02:00\"}", try r.blob());
    try testing.expectEqualStrings("c", try r.blob());
    try testing.expectEqualStrings("b", try r.blob());

    // Past the size budget a row is only named; none is dropped.
    const saved = response_budget;
    defer response_budget = saved;
    response_budget = 30;
    const tight = try h.recent(&.{ "r", "0", "5", "", "filed_at" });
    try testing.expectEqualStrings("c,b,h,g,a", tight.ids);
    try testing.expect(tight.ranked);
    try testing.expectEqual(@as(u32, 2), tight.whole);
}

test "recent: what only the reader can place is handed over, and only what could matter" {
    const h = try Harness.create();
    defer h.destroy();
    _ = try h.value(mpOpen, &.{ "r", "1" });
    _ = try h.value(mpUpsert, &.{
        "r", "add",
        try h.batch(&.{
            try stamped(h, "old", "\"filed_at\":\"2020-01-01T00:00:00Z\",\"k\":\"x\""),
            // No offset: local time in the reader's zone, within a day of this as UTC.
            try stamped(h, "n1", "\"filed_at\":\"2026-06-10T12:00:00\""),
            try stamped(h, "blank", "\"k\":\"x\""),
            try stamped(h, "i1", "\"filed_at\":\"2026-06-10T00:00:00Z\",\"k\":\"x\""),
            try stamped(h, "oldn", "\"filed_at\":\"2020-01-01T00:00:00\",\"k\":\"x\""),
            try stamped(h, "odd", "\"filed_at\":\"June 10th\""),
            try stamped(h, "i2", "\"filed_at\":\"2026-06-12T00:00:00Z\",\"k\":\"x\""),
        }),
    });

    // Two rows are certainly no older than i1, so the two from 2020 are out
    // whatever the reader's zone; n1 and the unreadable string could be in.
    const two = try h.recent(&.{ "r", "0", "2", "", "filed_at" });
    try testing.expect(!two.ranked and !two.more);
    try testing.expectEqualStrings("n1,i1,odd,i2", two.ids);
    // With room for everything, everything is a candidate, blank row included.
    try testing.expectEqualStrings("old,n1,blank,i1,oldn,odd,i2", (try h.recent(&.{ "r", "0", "7", "", "filed_at" })).ids);
    try testing.expectEqualStrings("old,n1,i1,oldn,odd,i2", (try h.recent(&.{ "r", "0", "6", "", "filed_at" })).ids);

    // The text travels with the id, for the reader to parse.
    var r = codec.Reader.init(try h.value(mpRecent, &.{ "r", "0", "2", "", "filed_at" }));
    try testing.expectEqual(@as(u32, 4), try r.int(u32));
    try testing.expectEqual(@as(u8, 0), try r.int(u8));
    _ = try r.int(u8);
    _ = try r.int(u64);
    _ = try r.int(u32);
    _ = try r.int(u32);
    try testing.expectEqualStrings("n1", try r.blob());
    try testing.expectEqualStrings("2026-06-10T12:00:00", try r.blob());

    // A row without an offset that is certainly too old does not cost the ranking.
    const exact = try h.recent(&.{ "r", "0", "2", "{\"k\":\"x\"}", "filed_at" });
    try testing.expect(exact.ranked);
    try testing.expectEqualStrings("i2,i1", exact.ids);

    // Candidates page in storage order when they outgrow one reply.
    const saved = response_budget;
    defer response_budget = saved;
    response_budget = 40;
    var seen: std.ArrayList(u8) = .empty;
    var cursor: []const u8 = "0";
    var pages: usize = 0;
    while (true) : (pages += 1) {
        const page = try h.recent(&.{ "r", "0", "2", "", "filed_at", cursor });
        if (seen.items.len > 0 and page.ids.len > 0) try seen.append(h.arena.allocator(), ',');
        try seen.appendSlice(h.arena.allocator(), page.ids);
        if (!page.more) break;
        cursor = page.next;
    }
    try testing.expectEqualStrings("n1,i1,odd,i2", seen.items);
    try testing.expect(pages >= 2);
}

test "lexical: BM25 over the documents, kept in step with every kind of write" {
    const h = try Harness.create();
    defer h.destroy();
    _ = try h.value(mpOpen, &.{ "l", "1" });
    _ = try h.value(mpUpsert, &.{ "l", "add", try h.batch(&sample) });

    try testing.expect(std.mem.indexOf(u8, try h.value(mpStats, &.{"l"}), "\"lexical_ready\":false") != null);
    try testing.expectEqualStrings("d1", try h.lexIds("l", "Quick", ""));
    try testing.expectEqualStrings("d2,d1", try h.lexIds("l", "the lazy", ""));
    try testing.expectEqualStrings("d3", try h.lexIds("l", "HÉLLO, raw!", ""));
    try testing.expectEqualStrings("", try h.lexIds("l", "zebra", ""));
    try testing.expectEqualStrings("", try h.lexIds("l", "a !", ""));
    try testing.expectEqualStrings("d1", try h.lexIds("l", "the", "{\"room\":\"auth\"}"));
    try testing.expect(std.mem.indexOf(u8, try h.value(mpStats, &.{"l"}), "\"lexical_ready\":true") != null);

    // The parts asked for follow the score, as in mp_query.
    var r = codec.Reader.init(try h.value(mpLexical, &.{ "l", "3", "1", "", "lazy" }));
    try testing.expectEqual(@as(u32, 1), try r.int(u32));
    _ = try r.int(u32);
    try testing.expectEqualStrings("d2", try r.blob());
    try testing.expect(@as(f32, @bitCast(try r.int(u32))) > 0);
    try testing.expectEqualStrings(sample[1].meta, try r.blob());
    try testing.expectEqualStrings(sample[1].doc, try r.blob());
    try testing.expect(r.done());

    // Upsert, update and delete each move the index with them.
    _ = try h.value(mpUpsert, &.{ "l", "upsert", try h.batch(&.{
        .{ .id = "d1", .meta = "{\"wing\":\"code\"}", .doc = "slow turtle", .vec = &.{ 1, 0, 0 } },
    }) });
    try testing.expectEqualStrings("", try h.lexIds("l", "quick", ""));
    try testing.expectEqualStrings("d1", try h.lexIds("l", "turtle", ""));
    _ = try h.updated("l", "1", try h.patches(1, 0, &.{.{ .id = "d2", .doc = "quick again" }}));
    try testing.expectEqualStrings("d2", try h.lexIds("l", "quick", ""));
    try testing.expectEqualStrings("", try h.lexIds("l", "lazy", ""));
    _ = try h.updated("l", "2", try h.patches(2, 0, &.{.{ .id = "d2", .meta = "{\"room\":\"moved\"}" }}));
    try testing.expectEqualStrings("d2", try h.lexIds("l", "quick", "{\"room\":\"moved\"}"));
    _ = try h.value(mpDelete, &.{ "l", "", try h.idList(&.{"d2"}) });
    try testing.expectEqualStrings("", try h.lexIds("l", "quick", ""));

    // Enough deletions to make the collection renumber its rows.
    const n = 600;
    var w = codec.Writer.init(h.arena.allocator());
    try w.int(u32, n);
    try w.int(u32, 3);
    for (0..n) |i| {
        var buf: [32]u8 = undefined;
        try w.blob(try std.fmt.bufPrint(&buf, "f{d}", .{i}));
        try w.blob("{}");
        try w.blob(try std.fmt.bufPrint(&buf, "filler{d} common words", .{i}));
        try w.floats(&[_]f32{ 0, 1, 0 });
    }
    _ = try h.value(mpUpsert, &.{ "l", "add", w.slice() });
    var doomed = codec.Writer.init(h.arena.allocator());
    try doomed.int(u32, 400);
    for (0..400) |i| {
        var buf: [32]u8 = undefined;
        try doomed.blob(try std.fmt.bufPrint(&buf, "f{d}", .{i}));
    }
    _ = try h.value(mpDelete, &.{ "l", "", doomed.slice() });
    try testing.expectEqualStrings("f599", try h.lexIds("l", "filler599", ""));
    try testing.expectEqualStrings("", try h.lexIds("l", "filler7", ""));
    try testing.expectEqualStrings("d1", try h.lexIds("l", "turtle", ""));
    const kept = try h.value(mpLexical, &.{ "l", "0", "1000", "", "common filler450 raw" });
    try testing.expectEqual(@as(u32, 201), std.mem.readInt(u32, kept[0..4], .little));

    // Rebuilt from the store after a restart, the index answers the same.
    index.resetAll();
    try testing.expectEqualSlices(u8, kept, try h.value(mpLexical, &.{ "l", "0", "1000", "", "common filler450 raw" }));

    try testing.expectEqualStrings("the\nquick\n日本\n本語\n日本語\n", try h.value(mpTokens, &.{"The Quick 日本語"}));
}

test "subspace Tier 1 query parity matches full exact scan byte-for-byte" {
    const h = try Harness.create();
    defer h.destroy();
    _ = try h.value(mpOpen, &.{ "s", "1" });
    const a = h.arena.allocator();

    const dim = 128;
    const n = 4500;
    const rank_k = 20;
    var prng = std.Random.DefaultPrng.init(777);
    const rng = prng.random();
    const basis_true = try a.alloc(f32, rank_k * dim);
    for (basis_true) |*x| x.* = rng.floatNorm(f32);

    var vec: [dim]f32 = undefined;
    var w = codec.Writer.init(a);
    try w.int(u32, n);
    try w.int(u32, dim);
    for (0..n) |i| {
        var id_buf: [16]u8 = undefined;
        try w.blob(try std.fmt.bufPrint(&id_buf, "r{d}", .{i}));
        try w.blob(if (i % 4 == 0) "{\"g\":1}" else "{\"g\":2}");
        try w.blob("");
        @memset(&vec, 0);
        for (0..rank_k) |c| {
            const cw = rng.floatNorm(f32) / @as(f32, @floatFromInt(c + 1));
            for (0..dim) |d| vec[d] += cw * basis_true[c * dim + d];
        }
        for (&vec) |*x| x.* += 0.04 * rng.floatNorm(f32);
        try w.floats(&vec);
    }
    _ = try h.value(mpUpsert, &.{ "s", "add", w.slice() });

    // Mix of in-subspace queries, out-of-subspace random queries, and outlier queries.
    const nq = 12;
    var qw = codec.Writer.init(a);
    try qw.int(u32, nq);
    try qw.int(u32, dim);
    for (0..nq) |i| {
        if (i % 4 == 3) {
            // Pure out-of-subspace query -> forces Tier 1 miss -> Tier 2 fallback!
            for (&vec) |*x| x.* = rng.floatNorm(f32);
        } else {
            @memset(&vec, 0);
            for (0..rank_k) |c| {
                const cw = rng.floatNorm(f32) / @as(f32, @floatFromInt(c + 1));
                for (0..dim) |d| vec[d] += cw * basis_true[c * dim + d];
            }
            for (&vec) |*x| x.* += 0.04 * rng.floatNorm(f32);
            if (i == 5) vec[0] += 8.0; // spike query
        }
        try qw.floats(&vec);
    }
    const q = qw.slice();

    // Trigger background subspace build and wait for it to finish.
    const col = try index.acquire(&h.store, "s");
    _ = try h.value(mpQuery, &.{ "s", "0", "10", "", "", q });
    while (col.sub_pending.load(.acquire) != 0) {
        wormdb.core.compat.Futex.timedWait(&col.sub_pending, 1, 10_000_000);
    }
    try testing.expect(col.sub.ready);

    // Live write & delete after subspace is built must keep exact parity.
    var extra = codec.Writer.init(a);
    try extra.int(u32, 1);
    try extra.int(u32, dim);
    try extra.blob("live_new");
    try extra.blob("{\"g\":1}");
    try extra.blob("");
    for (&vec, 0..) |*x, d| x.* = basis_true[d];
    try extra.floats(&vec);
    _ = try h.value(mpUpsert, &.{ "s", "add", extra.slice() });
    _ = try h.value(mpDelete, &.{ "s", "", try h.idList(&.{ "r0", "r4", "r8" }) });

    const saved_min = coarse.min_rows;
    defer coarse.min_rows = saved_min;
    for ([_][]const u8{ "", "{\"g\":1}" }) |where| {
        for ([_][]const u8{ "1", "10", "75" }) |k| {
            coarse.min_rows = std.math.maxInt(usize);
            const full = try h.value(mpQuery, &.{ "s", "0", k, where, "", q });
            coarse.min_rows = 0;
            const sub_ans = try h.value(mpQuery, &.{ "s", "0", k, where, "", q });
            try testing.expectEqualSlices(u8, full, sub_ans);
        }
    }
}

test {
    _ = coarse;
    _ = codec;
    _ = filter;
    _ = index;
    _ = jsonmerge;
    _ = kernel;
    _ = lexicon;
    _ = pool;
    _ = stamp;
    _ = subspace;
}

test "rows written over and over give back the memory of their old records" {
    if (!can_reclaim or !index.stable_writes) return error.SkipZigTest;
    const h = try Harness.create();
    defer h.destroy();

    const dim = 384;
    const n = 200;
    const T = struct {
        /// Row `i`'s vector in round `round`: never zero, and no two alike.
        fn vector(i: usize, round: usize) [dim]f32 {
            var prng = std.Random.DefaultPrng.init(i * 1000 + round);
            const random = prng.random();
            var v: [dim]f32 = undefined;
            for (&v) |*x| x.* = random.floatNorm(f32);
            v[i % dim] += 8;
            return v;
        }

        fn rows(hh: *Harness, first: usize, last: usize, round: usize) ![]const u8 {
            var w = codec.Writer.init(hh.arena.allocator());
            try w.int(u32, @intCast(last - first));
            try w.int(u32, dim);
            var doc: [1024]u8 = @splat('d');
            for (first..last) |i| {
                var buf: [32]u8 = undefined;
                try w.blob(try std.fmt.bufPrint(&buf, "r{d}", .{i}));
                try w.blob(try std.fmt.bufPrint(&buf, "{{\"round\":{d}}}", .{round}));
                doc[0] = @intCast('a' + round % 26);
                try w.blob(&doc);
                try w.floats(&vector(i, round));
            }
            return w.slice();
        }

        /// The one row nearest to `vec`, which must be `id`, at no distance.
        fn expectAt(hh: *Harness, vec: []const f32, id: []const u8) !void {
            var r = codec.Reader.init(try hh.value(mpQuery, &.{ "b", "0", "1", "", "", try hh.queries(dim, &.{vec}) }));
            _ = try r.int(u32);
            _ = try r.int(u32);
            try testing.expectEqual(@as(u32, 1), try r.int(u32));
            try testing.expectEqualStrings(id, try r.blob());
            const distance: f32 = @bitCast(try r.int(u32));
            try testing.expect(distance < 1e-5);
        }
    };
    const min_rows = coarse.min_rows;
    defer coarse.min_rows = min_rows;
    // Every query reads every row's place, deleted ones included.
    coarse.min_rows = std.math.maxInt(usize);

    _ = try h.value(mpOpen, &.{ "b", "1" });
    // A round is n records of about 2.6 KB, half a megabyte: thirty of them
    // would be 16 MB of slabs if nothing were given back.
    const rounds = 30;
    for (0..rounds) |round| {
        _ = try h.value(mpUpsert, &.{ "b", "upsert", try T.rows(h, 0, n, round) });
        _ = h.arena.reset(.retain_capacity);
    }
    const slabs = h.store.slabStats();
    try testing.expect(slabs.reclaimed_bytes > 8 << 20);
    try testing.expect(slabs.bytes < 8 << 20);
    try testing.expectEqual(@as(usize, 0), slabs.drained);

    // Every row reads its last record.
    for ([_]usize{ 0, 1, 77, 199 }) |i| {
        var buf: [32]u8 = undefined;
        const id = try std.fmt.bufPrint(&buf, "r{d}", .{i});
        try T.expectAt(h, &T.vector(i, rounds - 1), id);
        const got = try h.whole("b", id);
        try testing.expectEqual(@as(u8, 'a' + (rounds - 1) % 26), got.doc[0]);
        try testing.expectEqualStrings("{\"round\":29}", got.meta);
        _ = h.arena.reset(.retain_capacity);
    }

    // Half of the rows go; the other half is written over until no slab holds
    // a record of the first half any more, and those slabs are freed.
    var w = codec.Writer.init(h.arena.allocator());
    try w.int(u32, n / 2);
    for (0..n / 2) |i| {
        var buf: [32]u8 = undefined;
        try w.blob(try std.fmt.bufPrint(&buf, "r{d}", .{i * 2}));
    }
    var del = codec.Reader.init(try h.value(mpDelete, &.{ "b", "", w.slice() }));
    try testing.expectEqual(@as(u32, n / 2), try del.int(u32));
    const reclaimed_before = h.store.slabStats().reclaimed_bytes;
    for (rounds..rounds + 10) |round| {
        var batch: codec.Writer = codec.Writer.init(h.arena.allocator());
        try batch.int(u32, n / 2);
        try batch.int(u32, dim);
        var doc: [1024]u8 = @splat('e');
        for (0..n / 2) |k| {
            const i = k * 2 + 1;
            var buf: [32]u8 = undefined;
            try batch.blob(try std.fmt.bufPrint(&buf, "r{d}", .{i}));
            try batch.blob("{\"round\":1}");
            try batch.blob(&doc);
            try batch.floats(&T.vector(i, round));
        }
        _ = try h.value(mpUpsert, &.{ "b", "upsert", batch.slice() });
        _ = h.arena.reset(.retain_capacity);
    }
    try testing.expect(h.store.slabStats().reclaimed_bytes > reclaimed_before);

    // A full scan reads the places of the deleted rows, whose records are freed
    // by now: each place is the index's own copy, zeros, or the store's bytes.
    {
        const col = try index.acquire(&h.store, "b");
        try col.lockShared(&h.store);
        defer col.lock.unlockShared();
        const zeros = try index.zerosFor(dim);
        try testing.expectEqual(@as(usize, n / 2), col.dead);
        for (col.rows.items, 0..) |row, i| {
            if (row.own_vec) continue;
            const place = col.vecs.items[i];
            if (row.alive) {
                try testing.expect(h.store.isStable(std.mem.sliceAsBytes(col.vector(i))));
            } else {
                try testing.expect(place == zeros);
            }
        }
    }
    try T.expectAt(h, &T.vector(51, rounds + 9), "r51");
    var r = codec.Reader.init(try h.value(mpQuery, &.{ "b", "0", "1000", "", "", try h.queries(dim, &.{&T.vector(3, rounds + 9)}) }));
    _ = try r.int(u32);
    _ = try r.int(u32);
    try testing.expectEqual(@as(u32, n / 2), try r.int(u32));
    for (0..n / 2) |_| {
        const id = try r.blob();
        const at = try std.fmt.parseInt(usize, id[1..], 10);
        try testing.expect(at % 2 == 1);
        _ = try r.int(u32);
    }
}

test "rows that stay among rows written over are moved, and the slabs they kept freed" {
    if (!can_evacuate or !index.stable_writes) return error.SkipZigTest;
    const h = try Harness.create();
    defer h.destroy();
    evacuate_at = 1 << 20;

    const dim = 384;
    const n = 200;
    const T = struct {
        fn vector(id: []const u8) [dim]f32 {
            var prng = std.Random.DefaultPrng.init(std.hash.Wyhash.hash(0, id));
            const random = prng.random();
            var v: [dim]f32 = undefined;
            for (&v) |*x| x.* = random.floatNorm(f32);
            return v;
        }

        /// Every row once more, and in each batch of 50 a row that is never written again.
        fn round(hh: *Harness, r: usize) ![]const u8 {
            var w = codec.Writer.init(hh.arena.allocator());
            try w.int(u32, n + n / 50);
            try w.int(u32, dim);
            const doc: [1024]u8 = @splat('d');
            for (0..n) |i| {
                var buf: [32]u8 = undefined;
                const id = if (i % 50 == 0 and r > 0)
                    try std.fmt.bufPrint(&buf, "kept{d}_{d}", .{ r, i })
                else
                    try std.fmt.bufPrint(&buf, "r{d}", .{i});
                try w.blob(id);
                try w.blob("{}");
                try w.blob(&doc);
                const v = vector(id);
                try w.floats(&v);
                if (i % 50 == 0) {
                    const again = try std.fmt.bufPrint(&buf, "r{d}", .{i});
                    try w.blob(again);
                    try w.blob("{}");
                    try w.blob(&doc);
                    try w.floats(&vector(again));
                }
            }
            return w.slice();
        }
    };

    _ = try h.value(mpOpen, &.{ "b", "1" });
    const rounds = 30;
    for (0..rounds) |r| {
        _ = try h.value(mpUpsert, &.{ "b", "upsert", try T.round(h, r) });
        _ = h.arena.reset(.retain_capacity);
    }
    waitForEvacuation();
    _ = try evacuate(&h.store);

    // About 16 MB written, a twentieth of it rows that stay: what is held is
    // about what is in the store, not what was written.
    const slabs = h.store.slabStats();
    try testing.expect(slabs.bytes < 8 << 20);
    try testing.expect(slabs.sparse_bytes < 1 << 20);
    try testing.expect(slabs.reclaimed_bytes > 8 << 20);

    // Every row the index reads in place is in the store's bytes, and found where it is.
    const col = try index.acquire(&h.store, "b");
    {
        try col.lockShared(&h.store);
        defer col.lock.unlockShared();
        for (col.rows.items, 0..) |row, i| {
            if (!row.alive or row.own_vec) continue;
            try testing.expect(h.store.isStable(std.mem.sliceAsBytes(col.vector(i))));
            if (!row.own_blob) try testing.expect(h.store.isStable(row.id()));
            try testing.expectEqual(@as(u32, @intCast(i)), col.by_id.get(row.id()).?);
        }
    }
    for ([_][]const u8{ "kept1_0", "kept7_150", "kept29_100", "r3", "r199" }) |id| {
        const vec = T.vector(id);
        var r = codec.Reader.init(try h.value(mpQuery, &.{ "b", "3", "1", "", "", try h.queries(dim, &.{&vec}) }));
        _ = try r.int(u32);
        _ = try r.int(u32);
        try testing.expectEqual(@as(u32, 1), try r.int(u32));
        try testing.expectEqualStrings(id, try r.blob());
        try testing.expect(@as(f32, @bitCast(try r.int(u32))) < 1e-5);
        try testing.expectEqualStrings("{}", try r.blob());
        try testing.expectEqual(@as(usize, 1024), (try r.blob()).len);
        _ = h.arena.reset(.retain_capacity);
    }
}
