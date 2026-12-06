//! A first pass over one-byte copies of the vectors that never changes the
//! answer.
//!
//! The exact scan reads every float of every row. At 100,000 rows of 384
//! dimensions that is 154 MB per query, and the memory bus sets the time, not
//! the cores. This file keeps each row a second time at one byte per
//! dimension, scores that copy first, and leaves the exact scan only the rows
//! that could still be among the best.
//!
//! "Could still be" is arithmetic, not a guess. A row's one-byte score comes
//! with a bound on how far the exact score can be from it:
//!
//!   row    v = s*c + e     c the bytes, s the row's step, e what rounding lost
//!   query  q = t*d + f     d sixteen-bit, t its step, f what rounding lost
//!
//!   q.v = t*s*(d.c) + (t*d).e + f.v
//!
//!   | q.v/|v| - t*s*(d.c)/|v| |  <=  |t*d| * |e|/|v|  +  |f|
//!
//! by Cauchy-Schwarz. |e|/|v| is kept per row (`Factor.slack`); |t*d| and |f|
//! belong to the query (`Query.reach`, `Query.margin`). So every row has a
//! lowest and a highest possible score. With k results wanted, take the k-th
//! best of the lowest scores: a row whose highest score is below it has k rows
//! certainly ahead of it and cannot be in the answer. Every other row is
//! scored exactly, by the same code as before, so the ids, their order and
//! their distances are the ones the full scan returns.
//!
//! The rounding of the exact scan's own float arithmetic is inside the bound
//! too (`prepare`). A row or a query the bytes cannot stand for (not finite,
//! absurdly long or short) sends the query to the full scan (`Factor.unfit`).

const std = @import("std");
const pool = @import("pool.zig");

/// Largest magnitude of a row's byte.
const ROW_TOP = 127;
/// Largest magnitude of a query's code, when the dimension leaves room for it.
const QUERY_TOP = 32767;
/// Lengths outside these are left to the full scan: inside them no product of
/// the exact scan overflows, and what underflows is far below the margin.
const LONGEST = 1e10;
const SHORTEST_ROW = 1e-15;
const SHORTEST_QUERY = 1e-10;
/// |v| times the stored 1/|v| is 1 but for rounding; a row further off than
/// this is left to the full scan.
const UNIT_SLACK = 1.0001;
/// Rounding a bound to f32 moves it by less than this factor.
const UP = 1.000001;

/// A collection smaller than this is scanned exactly: nothing to save.
pub var min_rows: usize = 2048;
/// A pass over at least this many bytes is split across the helper pool.
pub var parallel_min_bytes: usize = 2 << 20;
/// Bytes of rows per claimed part: every query of a call scores a part while
/// it is still in the core's own cache.
pub var part_bytes: usize = 192 << 10;
/// Most queries scored in one pass over the rows, and the memory their
/// bounds may take.
const GROUP_MAX = 32;
const GROUP_BYTES = 16 << 20;

/// What a row carries besides its bytes.
pub const Factor = extern struct {
    /// The row's step times 1/|row|: turns the integer dot product into the
    /// similarity, up to the query's step.
    gain: f32 = 0,
    /// |e|/|v|: how far the exact similarity can be from that, per unit of
    /// query length. Infinite for a row the bytes cannot stand for; not a
    /// number where there is no row.
    slack: f32 = 0,

    /// A deleted row: never a candidate, never a guarantee.
    pub const gone: Factor = .{ .gain = 0, .slack = std.math.nan(f32) };
    /// A row only the full scan can score.
    pub const unfit: Factor = .{ .gain = 0, .slack = std.math.inf(f32) };
};

const LANES = 8;
const F = @Vector(LANES, f32);
const D = @Vector(LANES, f64);

const Size = struct { top: f32, norm: f64 };

/// Largest magnitude and length of `v`; null unless every value is finite.
fn measure(v: []align(1) const f32) ?Size {
    const zero: F = @splat(0);
    var top: F = zero;
    var bad: F = zero;
    var squares: D = @splat(0);
    var i: usize = 0;
    while (i + LANES <= v.len) : (i += LANES) {
        const x: F = v[i..][0..LANES].*;
        top = @max(top, @abs(x));
        // Zero for a finite value, not a number for anything else.
        bad += x * zero;
        const wide: D = @floatCast(x);
        squares += wide * wide;
    }
    var top_1 = @reduce(.Max, top);
    var bad_1 = @reduce(.Add, bad);
    var squares_1 = @reduce(.Add, squares);
    while (i < v.len) : (i += 1) {
        const x = v[i];
        top_1 = @max(top_1, @abs(x));
        bad_1 += x * 0;
        squares_1 += @as(f64, x) * @as(f64, x);
    }
    if (!(bad_1 == 0)) return null;
    return .{ .top = top_1, .norm = @sqrt(squares_1) };
}

/// Lengths of the rounded copy and of what rounding lost.
const Rounded = struct { kept: f64, lost: f64 };

/// Write `v / step`, rounded, into `out`; `to_code` is 1/step as a float.
fn round(comptime Code: type, v: []align(1) const f32, step: f32, to_code: f32, limit: f32, out: []Code) Rounded {
    const half: F = @splat(0.5);
    const scale: F = @splat(to_code);
    const hi: F = @splat(limit);
    const lo: F = @splat(-limit);
    const step_wide: D = @splat(@as(f64, step));
    var kept: D = @splat(0);
    var lost: D = @splat(0);
    var i: usize = 0;
    while (i + LANES <= v.len) : (i += LANES) {
        const x: F = v[i..][0..LANES].*;
        const code = @min(hi, @max(lo, @floor(x * scale + half)));
        const as_int: @Vector(LANES, i32) = @intFromFloat(code);
        out[i..][0..LANES].* = @as(@Vector(LANES, Code), @intCast(as_int));
        // Exact in doubles: a float times an integer below 2^15.
        const back = step_wide * @as(D, @floatCast(code));
        const e = @as(D, @floatCast(x)) - back;
        kept += back * back;
        lost += e * e;
    }
    var kept_1 = @reduce(.Add, kept);
    var lost_1 = @reduce(.Add, lost);
    while (i < v.len) : (i += 1) {
        const x = v[i];
        const code = @min(limit, @max(-limit, @floor(x * to_code + 0.5)));
        out[i] = @intFromFloat(code);
        const back = @as(f64, step) * @as(f64, code);
        const e = @as(f64, x) - back;
        kept_1 += back * back;
        lost_1 += e * e;
    }
    return .{ .kept = @sqrt(kept_1), .lost = @sqrt(lost_1) };
}

/// The one-byte copy of row `v`, whose stored 1/|v| is `inv_norm`.
pub fn encode(v: []align(1) const f32, inv_norm: f32, out: []i8) Factor {
    std.debug.assert(out.len == v.len);
    if (!(inv_norm >= 0 and inv_norm < std.math.inf(f32))) return unfitRow(out);
    const size = measure(v) orelse return unfitRow(out);
    if (!(size.norm <= LONGEST)) return unfitRow(out);
    if (inv_norm == 0 or size.top == 0) {
        // The exact scan multiplies by the stored 1/|v|: this row scores 0.
        @memset(out, 0);
        return .{};
    }
    const unit = size.norm * @as(f64, inv_norm);
    if (size.norm < SHORTEST_ROW or !(unit <= UNIT_SLACK)) return unfitRow(out);
    const step = size.top / ROW_TOP;
    const rounded = round(i8, v, step, ROW_TOP / size.top, ROW_TOP, out);
    return .{
        .gain = step * inv_norm,
        .slack = @floatCast(rounded.lost * @as(f64, inv_norm) * UP),
    };
}

fn unfitRow(out: []i8) Factor {
    @memset(out, 0);
    return .unfit;
}

pub const Query = struct {
    codes: []const i16,
    /// The query's step: a row scores (d.c) * step * row.gain.
    step: f32,
    /// |t*d|, rounded up: what a row's slack is multiplied by.
    reach: f32,
    /// What every row's bound carries besides: the query's own rounding, and
    /// the rounding of the exact scan's float arithmetic.
    margin: f32,
};

/// The sixteen-bit copy of query `q`, written into `codes`; null when the
/// query has to be answered by the full scan.
pub fn prepare(q: []align(1) const f32, codes: []i16) ?Query {
    std.debug.assert(codes.len == q.len);
    if (q.len == 0) return null;
    // A row's dot product with the codes must fit an i32, whatever the row.
    const room = @as(usize, std.math.maxInt(i32)) / (ROW_TOP * q.len);
    if (room < 1024) return null;
    const most: f32 = @floatFromInt(@min(QUERY_TOP, room));
    const size = measure(q) orelse return null;
    if (!(size.norm >= SHORTEST_QUERY and size.norm <= LONGEST)) return null;
    const step = size.top / most;
    const rounded = round(i16, q, step, most / size.top, most, codes);
    // Any order of summing n float products is within n * 2^-24 of the true
    // dot product, relative to |q||v|; four times that, and room to spare for
    // the float arithmetic of the bounds themselves.
    const float_noise = size.norm * @as(f64, @floatFromInt(q.len + 64)) / (1 << 22);
    return .{
        .codes = codes,
        .step = step,
        .reach = @floatCast(rounded.kept * UP),
        .margin = @floatCast((rounded.lost * UNIT_SLACK + float_noise) * UP),
    };
}

const WIDE = 16;
const PAIRS = WIDE / 2;

fn everyOther(comptime first: i32) [PAIRS]i32 {
    var picks: [PAIRS]i32 = undefined;
    for (&picks, 0..) |*pick, i| pick.* = first + 2 * @as(i32, @intCast(i));
    return picks;
}

/// Sixteen products, added in neighbouring pairs: one multiply-add
/// instruction on x86-64 and on arm64.
inline fn pairSums(row: @Vector(WIDE, i8), q: @Vector(WIDE, i16)) @Vector(PAIRS, i32) {
    const products = @as(@Vector(WIDE, i32), row) * @as(@Vector(WIDE, i32), q);
    return @shuffle(i32, products, undefined, everyOther(0)) +
        @shuffle(i32, products, undefined, everyOther(1));
}

/// Integer dot product of a row's bytes and a query's codes.
pub fn dot(row: [*]const i8, q: [*]const i16, dim: usize) i32 {
    const CHAINS = 4;
    var acc: [CHAINS]@Vector(PAIRS, i32) = @splat(@splat(0));
    var i: usize = 0;
    while (i + WIDE * CHAINS <= dim) : (i += WIDE * CHAINS) {
        inline for (0..CHAINS) |c| {
            acc[c] += pairSums(row[i + c * WIDE ..][0..WIDE].*, q[i + c * WIDE ..][0..WIDE].*);
        }
    }
    while (i + WIDE <= dim) : (i += WIDE) {
        acc[0] += pairSums(row[i..][0..WIDE].*, q[i..][0..WIDE].*);
    }
    var sum = @reduce(.Add, (acc[0] + acc[1]) + (acc[2] + acc[3]));
    while (i < dim) : (i += 1) sum += @as(i32, row[i]) * @as(i32, q[i]);
    return sum;
}

/// The lowest and the highest the exact scan can score a row.
inline fn bounds(q: *const Query, product: i32, f: Factor) [2]f32 {
    const mid = @as(f32, @floatFromInt(product)) * (q.step * f.gain);
    const off = q.reach * f.slack + q.margin;
    return .{ mid - off, mid + off };
}

/// The largest values offered, as many as `items` holds: a heap whose root is
/// the smallest of them.
const Kept = struct {
    items: []f32,
    len: usize = 0,

    inline fn offer(self: *Kept, v: f32) void {
        const heap = self.items;
        if (self.len == heap.len) {
            if (!(v > heap[0])) return;
            heap[0] = v;
            var i: usize = 0;
            while (true) {
                var m = i;
                const l = 2 * i + 1;
                const r = l + 1;
                if (l < heap.len and heap[l] < heap[m]) m = l;
                if (r < heap.len and heap[r] < heap[m]) m = r;
                if (m == i) return;
                std.mem.swap(f32, &heap[i], &heap[m]);
                i = m;
            }
        }
        // A row that is gone or unfit guarantees nothing.
        if (!(v > -std.math.inf(f32))) return;
        var i = self.len;
        self.len += 1;
        heap[i] = v;
        while (i > 0) {
            const parent = (i - 1) / 2;
            if (heap[parent] <= heap[i]) break;
            std.mem.swap(f32, &heap[i], &heap[parent]);
            i = parent;
        }
    }

    /// What as many rows as `items` holds are certain to reach.
    fn floor(self: *const Kept) f32 {
        return if (self.len == self.items.len) self.items[0] else -std.math.inf(f32);
    }
};

const PREFETCH_AHEAD = 4;

inline fn prefetchRow(row: [*]const i8, dim: usize) void {
    var off: usize = 0;
    while (off < dim) : (off += 64) @prefetch(row + off, .{});
}

/// The first pass for the queries of one call, over every row or over the
/// rows a filter left.
pub const Search = struct {
    codes: []const i8,
    factors: []const Factor,
    dim: usize,
    /// The rows to score, or null for every row.
    rows: ?[]const u32,
    total: usize,
    keep: usize,
    /// Queries scored per pass over the rows.
    group: usize,
    slots: usize,
    chunk: usize,
    /// Highest possible score, per query and position.
    upper: []f32,
    kept: []Kept,
    kept_items: []f32,
    queries: []const Query = &.{},

    /// Whether a first pass can pay for itself: `keep` results out of `total`
    /// rows.
    pub fn worthIt(total: usize, keep: usize) bool {
        return total >= min_rows and keep > 0 and keep <= total / 8;
    }

    pub fn init(
        a: std.mem.Allocator,
        codes: []const i8,
        factors: []const Factor,
        dim: usize,
        rows: ?[]const u32,
        total: usize,
        keep: usize,
        queries: usize,
    ) !Search {
        const slots = if (total * dim >= parallel_min_bytes) pool.slots() else 1;
        const per_query = @max(1, (total + slots * keep) * @sizeOf(f32));
        const group = std.math.clamp(GROUP_BYTES / per_query, 1, @min(GROUP_MAX, @max(queries, 1)));
        return .{
            .codes = codes,
            .factors = factors,
            .dim = dim,
            .rows = rows,
            .total = total,
            .keep = keep,
            .group = group,
            .slots = slots,
            .chunk = @max(64, part_bytes / dim),
            .upper = try a.alloc(f32, group * total),
            .kept = try a.alloc(Kept, group * slots),
            .kept_items = try a.alloc(f32, group * slots * keep),
        };
    }

    /// Score every row against `queries` (at most `group` of them).
    pub fn run(self: *Search, queries: []const Query) void {
        std.debug.assert(queries.len <= self.group);
        self.queries = queries;
        if (queries.len == 0) return;
        for (self.kept[0 .. queries.len * self.slots], 0..) |*kept, i| {
            kept.* = .{ .items = self.kept_items[i * self.keep ..][0..self.keep] };
        }
        const parts = (self.total + self.chunk - 1) / self.chunk;
        if (self.slots > 1) pool.run(self, part, parts) else for (0..parts) |p| part(self, p, 0);
    }

    fn part(raw: *anyopaque, p: usize, slot: usize) void {
        const self: *Search = @ptrCast(@alignCast(raw));
        const lo = p * self.chunk;
        const hi = @min(lo + self.chunk, self.total);
        for (self.queries, 0..) |*q, qi| {
            // A copy of the heap's header: the slots' headers sit side by
            // side and would otherwise share cache lines across cores.
            const mine = &self.kept[slot * self.queries.len + qi];
            var kept = mine.*;
            self.range(q, self.upper[qi * self.total ..][0..self.total], &kept, lo, hi);
            mine.* = kept;
        }
    }

    fn range(self: *const Search, q: *const Query, upper: []f32, kept: *Kept, lo: usize, hi: usize) void {
        const dim = self.dim;
        const codes = self.codes.ptr;
        const d = q.codes.ptr;
        if (self.rows) |rows| {
            // Scattered rows defeat the hardware prefetcher: ask ahead.
            for (rows[lo..hi], lo..) |idx, j| {
                if (j + PREFETCH_AHEAD < rows.len) prefetchRow(codes + @as(usize, rows[j + PREFETCH_AHEAD]) * dim, dim);
                const b = bounds(q, dot(codes + @as(usize, idx) * dim, d, dim), self.factors[idx]);
                upper[j] = b[1];
                kept.offer(b[0]);
            }
        } else {
            for (lo..hi) |idx| {
                const b = bounds(q, dot(codes + idx * dim, d, dim), self.factors[idx]);
                upper[idx] = b[1];
                kept.offer(b[0]);
            }
        }
    }

    /// The rows that can be among the best `keep` for query `qi` of the last
    /// `run`, in ascending order; null when one of them is unfit and the
    /// query needs the full scan.
    pub fn shortlist(self: *Search, a: std.mem.Allocator, qi: usize) !?[]const u32 {
        const n = self.queries.len;
        const first = &self.kept[qi];
        for (1..self.slots) |slot| {
            const other = &self.kept[slot * n + qi];
            for (other.items[0..other.len]) |v| first.offer(v);
        }
        const floor = first.floor();
        const upper = self.upper[qi * self.total ..][0..self.total];

        const BLOCK = 16;
        const Mask = u16;
        const level: @Vector(BLOCK, f32) = @splat(floor);
        var list: std.ArrayListUnmanaged(u32) = .empty;
        try list.ensureTotalCapacity(a, @max(64, self.keep * 4));
        var i: usize = 0;
        while (i + BLOCK <= upper.len) : (i += BLOCK) {
            const block: @Vector(BLOCK, f32) = upper[i..][0..BLOCK].*;
            var hits: Mask = @bitCast(block >= level);
            if (hits == 0) continue;
            try list.ensureUnusedCapacity(a, BLOCK);
            while (hits != 0) : (hits &= hits - 1) {
                list.appendAssumeCapacity(@intCast(i + @ctz(hits)));
            }
        }
        while (i < upper.len) : (i += 1) {
            if (upper[i] >= floor) try list.append(a, @intCast(i));
        }

        const inf = std.math.inf(f32);
        if (self.rows) |rows| {
            for (list.items) |*at| at.* = rows[at.*];
        }
        for (list.items) |idx| {
            if (self.factors[idx].slack == inf) return null;
        }
        return list.items;
    }
};

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

const testing = std.testing;
const kernel = @import("kernel.zig");
const index = @import("index.zig");

test "dot matches a scalar loop at every length" {
    var prng = std.Random.DefaultPrng.init(3);
    const random = prng.random();
    var row: [1000]i8 = undefined;
    var q: [1000]i16 = undefined;
    for (&row, &q) |*r, *x| {
        r.* = random.intRangeAtMost(i8, -127, 127);
        x.* = random.intRangeAtMost(i16, -QUERY_TOP, QUERY_TOP);
    }
    for ([_]usize{ 0, 1, 15, 16, 17, 63, 64, 65, 384, 1000 }) |dim| {
        var want: i64 = 0;
        for (row[0..dim], q[0..dim]) |r, x| want += @as(i64, r) * @as(i64, x);
        try testing.expectEqual(want, @as(i64, dot(&row, &q, dim)));
    }
    // The extremes fit: 384 dimensions of the largest codes.
    @memset(&row, -127);
    @memset(&q, QUERY_TOP);
    try testing.expectEqual(@as(i32, -127 * QUERY_TOP * 384), dot(&row, &q, 384));
}

/// Fill `v` with the vector shape `kind` at length scale `scale`.
fn shape(random: std.Random, kind: usize, scale: f32, v: []f32) void {
    for (v, 0..) |*x, i| x.* = switch (kind % 6) {
        // Gaussian, as embeddings are.
        0 => random.floatNorm(f32) * scale,
        // One large value among small ones: a coarse step for the rest.
        1 => if (i == 3) scale else random.floatNorm(f32) * scale * 0.01,
        // Exact multiples of the step: nothing lost.
        2 => @as(f32, @floatFromInt(random.intRangeAtMost(i8, -127, 127))) * scale,
        // Mostly zeros.
        3 => if (random.uintLessThan(u8, 10) == 0) (random.float(f32) - 0.5) * scale else 0,
        // All alike.
        4 => scale,
        else => (random.float(f32) - 0.5) * scale,
    };
}

test "the exact score always lies inside the bounds" {
    var prng = std.Random.DefaultPrng.init(5);
    const random = prng.random();
    for ([_]usize{ 1, 7, 8, 33, 384, 1536 }) |dim| {
        const v = try testing.allocator.alloc(f32, dim);
        defer testing.allocator.free(v);
        const q = try testing.allocator.alloc(f32, dim);
        defer testing.allocator.free(q);
        const row = try testing.allocator.alloc(i8, dim);
        defer testing.allocator.free(row);
        const codes = try testing.allocator.alloc(i16, dim);
        defer testing.allocator.free(codes);
        const scales = [_]f32{ 1, 1e-6, 1e6, 1e-12, 1e7, 0.05, 30 };
        var checked: usize = 0;
        for (0..2100) |round_no| {
            shape(random, round_no, scales[round_no % scales.len], v);
            shape(random, round_no / 6, scales[(round_no / 42) % scales.len], q);
            const inv_norm = index.invNorm(v);
            const f = encode(v, inv_norm, row);
            const query = prepare(q, codes) orelse continue;
            // Too long or too short for the bytes: the full scan's business.
            if (f.slack == std.math.inf(f32)) continue;
            checked += 1;
            const exact = kernel.dot(q, v) * inv_norm;
            const b = bounds(&query, dot(row.ptr, codes.ptr, dim), f);
            try testing.expect(b[0] <= exact and exact <= b[1]);
            // And they are worth having: tight next to the query's length.
            const q_norm = 1 / index.invNorm(q);
            if (dim >= 33 and round_no % 6 == 0) try testing.expect(b[1] - b[0] < 0.1 * q_norm);
        }
        try testing.expect(checked > 1000);
    }
}

test "what the bytes cannot stand for is left to the full scan" {
    const inf = std.math.inf(f32);
    var row: [4]i8 = undefined;
    var codes: [4]i16 = undefined;
    for ([_][4]f32{
        .{ 1, std.math.nan(f32), 0, 0 },
        .{ 1, inf, 0, 0 },
        .{ -inf, 1, 0, 0 },
        .{ 3e12, 0, 0, 0 },
    }) |v| {
        try testing.expectEqual(inf, encode(&v, 1, &row).slack);
        try testing.expectEqual([4]i8{ 0, 0, 0, 0 }, row);
        try testing.expect(prepare(&v, &codes) == null);
    }
    // A stored 1/|v| that is not the row's: the bound would not hold.
    try testing.expectEqual(inf, encode(&.{ 1, 0, 0, 0 }, 7, &row).slack);
    try testing.expectEqual(inf, encode(&.{ 1e-20, 0, 0, 0 }, 1e20, &row).slack);
    // Rows that score 0 against any query are exact as they are.
    try testing.expectEqual(@as(f32, 0), encode(&.{ 0, 0, 0, 0 }, 0, &row).slack);
    try testing.expectEqual(@as(f32, 0), encode(&.{ 1e-30, 0, 0, 0 }, 0, &row).slack);
    // A query of no length, or too short to trust the margin.
    try testing.expect(prepare(&.{ 0, 0, 0, 0 }, &codes) == null);
    try testing.expect(prepare(&.{ 1e-12, 0, 0, 0 }, &codes) == null);
    try testing.expect(prepare(&.{}, codes[0..0]) == null);
    try testing.expect(prepare(&.{ 0.5, -0.25, 0, 1 }, &codes) != null);
    try testing.expectEqual([4]i16{ 16384, -8192, 0, QUERY_TOP }, codes);
}

test "the heap keeps the largest and ignores rows that guarantee nothing" {
    var items: [3]f32 = undefined;
    var kept = Kept{ .items = &items };
    try testing.expectEqual(-std.math.inf(f32), kept.floor());
    for ([_]f32{ 0.5, std.math.nan(f32), -std.math.inf(f32), 0.1 }) |v| kept.offer(v);
    try testing.expectEqual(@as(usize, 2), kept.len);
    try testing.expectEqual(-std.math.inf(f32), kept.floor());
    for ([_]f32{ 0.3, 0.2, std.math.nan(f32), 0.9, 0.05, 0.4 }) |v| kept.offer(v);
    try testing.expectEqual(@as(f32, 0.4), kept.floor());
}

test "the shortlist holds every row of the exact answer" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const saved = .{ min_rows, parallel_min_bytes, part_bytes };
    defer min_rows = saved[0];
    defer parallel_min_bytes = saved[1];
    defer part_bytes = saved[2];
    pool.configure(4);

    const dim = 24;
    const n = 5000;
    var prng = std.Random.DefaultPrng.init(9);
    const random = prng.random();
    const vectors = try a.alloc(f32, n * dim);
    const inv_norms = try a.alloc(f32, n);
    const codes = try a.alloc(i8, n * dim);
    const factors = try a.alloc(Factor, n);
    for (0..n) |r| {
        const v = vectors[r * dim ..][0..dim];
        // Clusters, so that near neighbours exist; some rows deleted.
        shape(random, 0, 1, v);
        if (r % 7 != 0) {
            for (v, vectors[(r % 7) * dim ..][0..dim]) |*x, centre| x.* = centre + 0.2 * x.*;
        }
        inv_norms[r] = index.invNorm(v);
        factors[r] = if (r % 11 == 5) Factor.gone else encode(v, inv_norms[r], codes[r * dim ..][0..dim]);
    }
    const every_third = try a.alloc(u32, n / 3);
    for (every_third, 0..) |*idx, i| idx.* = @intCast(i * 3);

    const queries = 5;
    const q = try a.alloc(f32, queries * dim);
    const q_codes = try a.alloc(i16, queries * dim);
    var prepared: [queries]Query = undefined;
    for (0..queries) |qi| {
        shape(random, 0, 3, q[qi * dim ..][0..dim]);
        prepared[qi] = prepare(q[qi * dim ..][0..dim], q_codes[qi * dim ..][0..dim]).?;
    }

    for ([_]usize{ std.math.maxInt(usize), 0 }) |threshold| {
        parallel_min_bytes = threshold;
        part_bytes = 100 * dim;
        for ([_]?[]const u32{ null, every_third }) |rows| {
            const total = if (rows) |r| r.len else n;
            for ([_]usize{ 1, 10, 200 }) |keep| {
                var search = try Search.init(a, codes, factors, dim, rows, total, keep, queries);
                search.run(&prepared);
                for (0..queries) |qi| {
                    const list = (try search.shortlist(a, qi)).?;
                    // The exact ranking, the slow way.
                    const Scored = struct { sim: f32, idx: u32 };
                    var all: std.ArrayListUnmanaged(Scored) = .empty;
                    for (0..total) |j| {
                        const idx: u32 = if (rows) |r| r[j] else @intCast(j);
                        if (std.math.isNan(factors[idx].slack)) continue;
                        const sim = kernel.dot(q[qi * dim ..][0..dim], vectors[idx * dim ..][0..dim]) * inv_norms[idx];
                        try all.append(a, .{ .sim = sim, .idx = idx });
                    }
                    std.sort.pdq(Scored, all.items, {}, struct {
                        fn first(_: void, x: Scored, y: Scored) bool {
                            return x.sim > y.sim or (x.sim == y.sim and x.idx < y.idx);
                        }
                    }.first);
                    for (all.items[0..keep]) |want| {
                        try testing.expect(std.mem.indexOfScalar(u32, list, want.idx) != null);
                    }
                    try testing.expect(std.sort.isSorted(u32, list, {}, std.sort.asc(u32)));
                    // Worth having: far fewer rows than it was given.
                    try testing.expect(list.len < total / 2);
                }
            }
        }
    }

    // One unfit row among the candidates sends the query to the full scan.
    factors[40] = Factor.unfit;
    var search = try Search.init(a, codes, factors, dim, null, n, 10, 1);
    search.run(prepared[0..1]);
    try testing.expect(try search.shortlist(a, 0) == null);
}
