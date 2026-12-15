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
//!   query  q = t*d + f     d integer codes, t its step, f what rounding lost
//!
//!   q.v = t*s*(d.c) + (t*d).e + f.v
//!
//!   | q.v/|v| - t*s*(d.c)/|v| |  <=  |t*d| * |e|/|v|  +  |f|
//!
//! by Cauchy-Schwarz. |e|/|v| is kept per row (`Factor.slack`); |t*d| and |f|
//! belong to the query (`Query.reach`, `Query.margin`).
//!
//! Hardware-level execution:
//! - On x86_64 with AVX-VNNI: rows are stored biased as `u8` (`c + 128`) and
//!   queries as `i8` (`[-127, 127]`), unlocking `{vex} vpdpbusd` (32 MACs per
//!   single instruction, subtracting `128 * sum(d)` once per query).
//! - On non-VNNI CPUs (AVX2/SSE2/ARM64): rows are `i8` and queries `i16`
//!   (`vpmaddwd` / NEON).
//! - Streaming pruning with a shared atomic floor completely eliminates the
//!   O(N * nq) `upper[]` array (zero DRAM write traffic, zero VirtualAlloc
//!   faults, and 4-row / 3x3 multi-query register blocking in L2).

const std = @import("std");
const builtin = @import("builtin");
const pool = @import("pool.zig");

pub const use_vnni = builtin.cpu.arch == .x86_64 and
    std.Target.x86.featureSetHas(builtin.cpu.features, .avxvnni);

pub const RowCode = if (use_vnni) u8 else i8;
pub const QueryCode = if (use_vnni) i8 else i16;
pub const ZERO_CODE: RowCode = if (use_vnni) 128 else 0;

/// Largest magnitude of a row's byte.
const ROW_TOP = 127;
/// Largest magnitude of a query's code.
const QUERY_TOP = if (use_vnni) 127 else 32767;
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
/// Bytes of rows per claimed part: 512 KiB fits inside a P-core L2 cache
/// while minimizing per-part atomic overhead (~126 GB/s on 8 P-cores).
pub var part_bytes: usize = 512 << 10;
/// Most queries scored in one pass over the rows (with zero `upper[]`, all
/// 30 queries of a batch always fit in a single pass at any collection size!).
const GROUP_MAX = 32;

const INF_F32 = std.math.inf(f32);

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

/// Lengths of the rounded copy and of what rounding lost, plus code sum.
const Rounded = struct { kept: f64, lost: f64, sum: i32 };

/// Write `v / step`, rounded, into `out`; `to_code` is 1/step as a float.
/// When `bias_u8` is true (`RowCode == u8`), stores `code + 128` as `u8`.
fn round(
    comptime Code: type,
    comptime bias_u8: bool,
    v: []align(1) const f32,
    step: f32,
    to_code: f32,
    limit: f32,
    out: []Code,
) Rounded {
    const half: F = @splat(0.5);
    const scale: F = @splat(to_code);
    const hi: F = @splat(limit);
    const lo: F = @splat(-limit);
    const step_wide: D = @splat(@as(f64, step));
    const bias_v: @Vector(LANES, i32) = @splat(128);
    var kept: D = @splat(0);
    var lost: D = @splat(0);
    var code_sum_v: @Vector(LANES, i32) = @splat(0);
    var i: usize = 0;
    while (i + LANES <= v.len) : (i += LANES) {
        const x: F = v[i..][0..LANES].*;
        const code = @min(hi, @max(lo, @floor(x * scale + half)));
        const as_int: @Vector(LANES, i32) = @intFromFloat(code);
        code_sum_v += as_int;
        if (comptime bias_u8) {
            out[i..][0..LANES].* = @as(@Vector(LANES, u8), @intCast(as_int + bias_v));
        } else {
            out[i..][0..LANES].* = @as(@Vector(LANES, Code), @intCast(as_int));
        }
        const back = step_wide * @as(D, @floatCast(code));
        const e = @as(D, @floatCast(x)) - back;
        kept += back * back;
        lost += e * e;
    }
    var kept_1 = @reduce(.Add, kept);
    var lost_1 = @reduce(.Add, lost);
    var sum_1 = @reduce(.Add, code_sum_v);
    while (i < v.len) : (i += 1) {
        const x = v[i];
        const code = @min(limit, @max(-limit, @floor(x * to_code + 0.5)));
        const as_int: i32 = @intFromFloat(code);
        sum_1 += as_int;
        if (comptime bias_u8) {
            out[i] = @intCast(as_int + 128);
        } else {
            out[i] = @intCast(as_int);
        }
        const back = @as(f64, step) * @as(f64, code);
        const e = @as(f64, x) - back;
        kept_1 += back * back;
        lost_1 += e * e;
    }
    return .{ .kept = @sqrt(kept_1), .lost = @sqrt(lost_1), .sum = sum_1 };
}

/// The one-byte copy of row `v`, whose stored 1/|v| is `inv_norm`.
pub fn encode(v: []align(1) const f32, inv_norm: f32, out: []RowCode) Factor {
    std.debug.assert(out.len == v.len);
    if (!(inv_norm >= 0 and inv_norm < std.math.inf(f32))) return unfitRow(out);
    const size = measure(v) orelse return unfitRow(out);
    if (!(size.norm <= LONGEST)) return unfitRow(out);
    if (inv_norm == 0 or size.top == 0) {
        @memset(out, ZERO_CODE);
        return .{};
    }
    const unit = size.norm * @as(f64, inv_norm);
    if (size.norm < SHORTEST_ROW or !(unit <= UNIT_SLACK)) return unfitRow(out);
    const step = size.top / ROW_TOP;
    const rounded = round(RowCode, use_vnni, v, step, ROW_TOP / size.top, ROW_TOP, out);
    return .{
        .gain = step * inv_norm,
        .slack = @floatCast(rounded.lost * @as(f64, inv_norm) * UP),
    };
}

fn unfitRow(out: []RowCode) Factor {
    @memset(out, ZERO_CODE);
    return .unfit;
}

pub const Query = struct {
    codes: []const QueryCode,
    /// Optional low-byte `i8` codes when an outlier-spike query upgrades to
    /// 15-bit split `i16` (`q = codes * 128 + lo_codes`, `use_vnni` only).
    lo_codes: ?[]const i8 = null,
    /// `128 * sum(d_i)` for `u8 x i8` VNNI bias correction; 0 otherwise.
    bias: i64 = 0,
    /// The query's step: a row scores (d.c) * step * row.gain.
    step: f32,
    /// |t*d|, rounded up: what a row's slack is multiplied by.
    reach: f32,
    /// What every row's bound carries besides: the query's own rounding, and
    /// the rounding of the exact scan's float arithmetic.
    margin: f32,
};

/// Buffer length required per query in `prepare` (2*dim on VNNI to support
/// split-i16 outlier queries without extra allocation; dim otherwise).
pub const QUERY_CODE_STRIDE: usize = if (use_vnni) 2 else 1;

/// Quantize query `q` into `codes_buf` (len >= `q.len` or `2 * q.len` for split-i16);
/// returns null when the query must run the full scan.
pub fn prepare(q: []align(1) const f32, codes_buf: []QueryCode) ?Query {
    std.debug.assert(codes_buf.len >= q.len);
    if (q.len == 0) return null;
    const dim = q.len;
    const codes = codes_buf[0..dim];
    const max_row_elem: usize = if (use_vnni) 255 else ROW_TOP;
    const room = @as(usize, std.math.maxInt(i32)) / (max_row_elem * dim);
    const min_room: usize = if (use_vnni) 127 else 1024;
    if (room < min_room) return null;
    const size = measure(q) orelse return null;
    if (!(size.norm >= SHORTEST_QUERY and size.norm <= LONGEST)) return null;

    const most: f32 = @floatFromInt(@min(QUERY_TOP, room));
    const step = size.top / most;
    const rounded = round(QueryCode, false, q, step, most / size.top, most, codes);
    const float_noise = size.norm * @as(f64, @floatFromInt(dim + 64)) / (1 << 22);

    // On VNNI, if an outlier-spike query loses > 2% of its norm in 8-bit quantization
    // and caller supplied 2*dim scratch space, upgrade automatically to 15-bit split-i16
    // (`q = hi * 128 + lo`, both `i8` -> still uses `vpdpbusd` on the exact same `u8` rows!).
    if (comptime use_vnni) {
        if (rounded.lost > 0.02 * size.norm and codes_buf.len >= 2 * dim) {
            const SPLIT_TOP: f32 = 16256.0; // 127 * 128
            const s_step = size.top / SPLIT_TOP;
            const to_code = SPLIT_TOP / size.top;
            const hi_out = codes_buf[0..dim];
            const lo_out = codes_buf[dim .. 2 * dim];
            var kept_sq: f64 = 0;
            var lost_sq: f64 = 0;
            var sum_d: i64 = 0;
            for (0..dim) |i| {
                const x = q[i];
                const d_f = @min(SPLIT_TOP, @max(-SPLIT_TOP, @floor(x * to_code + 0.5)));
                const d: i32 = @intFromFloat(d_f);
                const hi: i32 = @divTrunc(d + (if (d >= 0) @as(i32, 64) else @as(i32, -64)), 128);
                const lo: i32 = d - hi * 128;
                hi_out[i] = @intCast(hi);
                lo_out[i] = @intCast(lo);
                sum_d += d;
                const back = @as(f64, s_step) * @as(f64, d_f);
                const e = @as(f64, x) - back;
                kept_sq += back * back;
                lost_sq += e * e;
            }
            return .{
                .codes = hi_out,
                .lo_codes = lo_out,
                .bias = sum_d * 128,
                .step = s_step,
                .reach = @floatCast(@sqrt(kept_sq) * UP),
                .margin = @floatCast((@sqrt(lost_sq) * UNIT_SLACK + float_noise) * UP),
            };
        }
    }

    return .{
        .codes = codes,
        .lo_codes = null,
        .bias = if (use_vnni) @as(i64, rounded.sum) * 128 else 0,
        .step = step,
        .reach = @floatCast(rounded.kept * UP),
        .margin = @floatCast((rounded.lost * UNIT_SLACK + float_noise) * UP),
    };
}

// ---------------------------------------------------------------------------
// SIMD Integer Dot-Product Kernels
// ---------------------------------------------------------------------------

inline fn vpdpbusd(acc: @Vector(8, i32), a_u8: @Vector(32, u8), b_i8: @Vector(32, i8)) @Vector(8, i32) {
    return asm ("{vex} vpdpbusd %[b], %[a], %[acc]"
        : [ret] "=&x" (-> @Vector(8, i32)),
        : [acc] "0" (acc),
          [a] "x" (a_u8),
          [b] "x" (b_i8),
    );
}

inline fn hsumI32x8(v: @Vector(8, i32)) i32 {
    const lo: @Vector(4, i32) = @shuffle(i32, v, undefined, [4]i32{ 0, 1, 2, 3 });
    const hi: @Vector(4, i32) = @shuffle(i32, v, undefined, [4]i32{ 4, 5, 6, 7 });
    const s4 = lo + hi;
    const s2 = @shuffle(i32, s4, undefined, [2]i32{ 0, 1 }) + @shuffle(i32, s4, undefined, [2]i32{ 2, 3 });
    return s2[0] + s2[1];
}

const WIDE = 16;
const PAIRS = WIDE / 2;

fn everyOther(comptime first: i32) [PAIRS]i32 {
    var picks: [PAIRS]i32 = undefined;
    for (&picks, 0..) |*pick, i| pick.* = first + 2 * @as(i32, @intCast(i));
    return picks;
}

inline fn pairSums(row: @Vector(WIDE, i8), q: @Vector(WIDE, i16)) @Vector(PAIRS, i32) {
    const products = @as(@Vector(WIDE, i32), row) * @as(@Vector(WIDE, i32), q);
    return @shuffle(i32, products, undefined, everyOther(0)) +
        @shuffle(i32, products, undefined, everyOther(1));
}

/// Raw integer dot product (before bias subtraction when `use_vnni`).
pub fn dotRaw(row: [*]const RowCode, q: [*]const QueryCode, dim: usize) i32 {
    if (comptime use_vnni) {
        var acc0: @Vector(8, i32) = @splat(0);
        var acc1: @Vector(8, i32) = @splat(0);
        var acc2: @Vector(8, i32) = @splat(0);
        var acc3: @Vector(8, i32) = @splat(0);
        var i: usize = 0;
        while (i + 128 <= dim) : (i += 128) {
            acc0 = vpdpbusd(acc0, row[i..][0..32].*, q[i..][0..32].*);
            acc1 = vpdpbusd(acc1, row[i + 32 ..][0..32].*, q[i + 32 ..][0..32].*);
            acc2 = vpdpbusd(acc2, row[i + 64 ..][0..32].*, q[i + 64 ..][0..32].*);
            acc3 = vpdpbusd(acc3, row[i + 96 ..][0..32].*, q[i + 96 ..][0..32].*);
        }
        while (i + 32 <= dim) : (i += 32) {
            acc0 = vpdpbusd(acc0, row[i..][0..32].*, q[i..][0..32].*);
        }
        var sum = hsumI32x8((acc0 + acc1) + (acc2 + acc3));
        while (i < dim) : (i += 1) sum += @as(i32, row[i]) * @as(i32, q[i]);
        return sum;
    } else {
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
        var sum = hsumI32x8((acc[0] + acc[1]) + (acc[2] + acc[3]));
        while (i < dim) : (i += 1) sum += @as(i32, row[i]) * @as(i32, q[i]);
        return sum;
    }
}

/// Signed integer dot product of a row's stored codes and a query's codes (with bias removed).
pub fn dot(row: [*]const RowCode, q: [*]const QueryCode, dim: usize) i32 {
    if (comptime use_vnni) {
        var q_sum: i32 = 0;
        for (0..dim) |i| q_sum += q[i];
        return dotRaw(row, q, dim) - q_sum * 128;
    }
    return dotRaw(row, q, dim);
}

/// 4-row batched raw dot product against one query (8 independent chains -> full port saturation).
inline fn dot4Raw(r: [4][*]const RowCode, q: [*]const QueryCode, dim: usize) [4]i32 {
    const r0 = r[0];
    const r1 = r[1];
    const r2 = r[2];
    const r3 = r[3];
    if (comptime use_vnni) {
        var a0: @Vector(8, i32) = @splat(0);
        var a1: @Vector(8, i32) = @splat(0);
        var a2: @Vector(8, i32) = @splat(0);
        var a3: @Vector(8, i32) = @splat(0);
        var b0: @Vector(8, i32) = @splat(0);
        var b1: @Vector(8, i32) = @splat(0);
        var b2: @Vector(8, i32) = @splat(0);
        var b3: @Vector(8, i32) = @splat(0);
        var i: usize = 0;
        while (i + 64 <= dim) : (i += 64) {
            const q0: @Vector(32, i8) = q[i..][0..32].*;
            a0 = vpdpbusd(a0, r0[i..][0..32].*, q0);
            a1 = vpdpbusd(a1, r1[i..][0..32].*, q0);
            a2 = vpdpbusd(a2, r2[i..][0..32].*, q0);
            a3 = vpdpbusd(a3, r3[i..][0..32].*, q0);
            const q1: @Vector(32, i8) = q[i + 32 ..][0..32].*;
            b0 = vpdpbusd(b0, r0[i + 32 ..][0..32].*, q1);
            b1 = vpdpbusd(b1, r1[i + 32 ..][0..32].*, q1);
            b2 = vpdpbusd(b2, r2[i + 32 ..][0..32].*, q1);
            b3 = vpdpbusd(b3, r3[i + 32 ..][0..32].*, q1);
        }
        while (i + 32 <= dim) : (i += 32) {
            const q0: @Vector(32, i8) = q[i..][0..32].*;
            a0 = vpdpbusd(a0, r0[i..][0..32].*, q0);
            a1 = vpdpbusd(a1, r1[i..][0..32].*, q0);
            a2 = vpdpbusd(a2, r2[i..][0..32].*, q0);
            a3 = vpdpbusd(a3, r3[i..][0..32].*, q0);
        }
        var out = [4]i32{
            hsumI32x8(a0 + b0),
            hsumI32x8(a1 + b1),
            hsumI32x8(a2 + b2),
            hsumI32x8(a3 + b3),
        };
        while (i < dim) : (i += 1) {
            const qv: i32 = q[i];
            out[0] += @as(i32, r0[i]) * qv;
            out[1] += @as(i32, r1[i]) * qv;
            out[2] += @as(i32, r2[i]) * qv;
            out[3] += @as(i32, r3[i]) * qv;
        }
        return out;
    } else {
        var a0: @Vector(PAIRS, i32) = @splat(0);
        var a1: @Vector(PAIRS, i32) = @splat(0);
        var a2: @Vector(PAIRS, i32) = @splat(0);
        var a3: @Vector(PAIRS, i32) = @splat(0);
        var i: usize = 0;
        while (i + WIDE <= dim) : (i += WIDE) {
            const q0: @Vector(WIDE, i16) = q[i..][0..WIDE].*;
            a0 += pairSums(r0[i..][0..WIDE].*, q0);
            a1 += pairSums(r1[i..][0..WIDE].*, q0);
            a2 += pairSums(r2[i..][0..WIDE].*, q0);
            a3 += pairSums(r3[i..][0..WIDE].*, q0);
        }
        var out = [4]i32{ hsumI32x8(a0), hsumI32x8(a1), hsumI32x8(a2), hsumI32x8(a3) };
        while (i < dim) : (i += 1) {
            const qv: i32 = q[i];
            out[0] += @as(i32, r0[i]) * qv;
            out[1] += @as(i32, r1[i]) * qv;
            out[2] += @as(i32, r2[i]) * qv;
            out[3] += @as(i32, r3[i]) * qv;
        }
        return out;
    }
}

/// 3-query x 3-row register-blocked raw dot product (9 accumulators + 6 loads = 15 YMM, zero spills).
inline fn dot3x3Raw(r: [3][*]const RowCode, qs: [3][*]const QueryCode, dim: usize) [3][3]i32 {
    const r0 = r[0];
    const r1 = r[1];
    const r2 = r[2];
    const q0 = qs[0];
    const q1 = qs[1];
    const q2 = qs[2];
    if (comptime use_vnni) {
        var acc: [3][3]@Vector(8, i32) = @splat(@splat(@splat(0)));
        var i: usize = 0;
        while (i + 32 <= dim) : (i += 32) {
            const vr0: @Vector(32, u8) = r0[i..][0..32].*;
            const vr1: @Vector(32, u8) = r1[i..][0..32].*;
            const vr2: @Vector(32, u8) = r2[i..][0..32].*;
            const vq0: @Vector(32, i8) = q0[i..][0..32].*;
            acc[0][0] = vpdpbusd(acc[0][0], vr0, vq0);
            acc[0][1] = vpdpbusd(acc[0][1], vr1, vq0);
            acc[0][2] = vpdpbusd(acc[0][2], vr2, vq0);
            const vq1: @Vector(32, i8) = q1[i..][0..32].*;
            acc[1][0] = vpdpbusd(acc[1][0], vr0, vq1);
            acc[1][1] = vpdpbusd(acc[1][1], vr1, vq1);
            acc[1][2] = vpdpbusd(acc[1][2], vr2, vq1);
            const vq2: @Vector(32, i8) = q2[i..][0..32].*;
            acc[2][0] = vpdpbusd(acc[2][0], vr0, vq2);
            acc[2][1] = vpdpbusd(acc[2][1], vr1, vq2);
            acc[2][2] = vpdpbusd(acc[2][2], vr2, vq2);
        }
        var out: [3][3]i32 = undefined;
        inline for (0..3) |qi| {
            inline for (0..3) |ri| out[qi][ri] = hsumI32x8(acc[qi][ri]);
        }
        while (i < dim) : (i += 1) {
            const xr0: i32 = r0[i];
            const xr1: i32 = r1[i];
            const xr2: i32 = r2[i];
            inline for (0..3) |qi| {
                const xq: i32 = qs[qi][i];
                out[qi][0] += xr0 * xq;
                out[qi][1] += xr1 * xq;
                out[qi][2] += xr2 * xq;
            }
        }
        return out;
    } else {
        var acc: [3][3]@Vector(PAIRS, i32) = @splat(@splat(@splat(0)));
        var i: usize = 0;
        while (i + WIDE <= dim) : (i += WIDE) {
            const vr0: @Vector(WIDE, i8) = r0[i..][0..WIDE].*;
            const vr1: @Vector(WIDE, i8) = r1[i..][0..WIDE].*;
            const vr2: @Vector(WIDE, i8) = r2[i..][0..WIDE].*;
            inline for (0..3) |qi| {
                const vq: @Vector(WIDE, i16) = qs[qi][i..][0..WIDE].*;
                acc[qi][0] += pairSums(vr0, vq);
                acc[qi][1] += pairSums(vr1, vq);
                acc[qi][2] += pairSums(vr2, vq);
            }
        }
        var out: [3][3]i32 = undefined;
        inline for (0..3) |qi| {
            inline for (0..3) |ri| out[qi][ri] = hsumI32x8(acc[qi][ri]);
        }
        while (i < dim) : (i += 1) {
            const xr0: i32 = r0[i];
            const xr1: i32 = r1[i];
            const xr2: i32 = r2[i];
            inline for (0..3) |qi| {
                const xq: i32 = qs[qi][i];
                out[qi][0] += xr0 * xq;
                out[qi][1] += xr1 * xq;
                out[qi][2] += xr2 * xq;
            }
        }
        return out;
    }
}

/// The lowest and the highest the exact scan can score a row.
inline fn bounds(q: *const Query, product: i64, f: Factor) [2]f32 {
    const mid = @as(f32, @floatFromInt(product)) * (q.step * f.gain);
    const off = q.reach * f.slack + q.margin;
    return .{ mid - off, mid + off };
}

/// Exact signed dot product of row with `q` (handling both 1-pass `i8` and split-`i16`).
inline fn queryDot(row: [*]const RowCode, q: *const Query, dim: usize) i64 {
    const hi: i64 = dotRaw(row, q.codes.ptr, dim);
    if (comptime use_vnni) {
        if (q.lo_codes) |lo| {
            const lo_dot: i64 = dotRaw(row, lo.ptr, dim);
            return hi * 128 + lo_dot - q.bias;
        }
        return hi - q.bias;
    }
    return hi;
}

/// The largest values offered, as many as `items` holds: a min-heap whose root is
/// the smallest of them. Uses hole-sifting (1 write per level).
const Kept = struct {
    items: []f32,
    len: usize = 0,

    inline fn offer(self: *Kept, v: f32) void {
        const heap = self.items;
        if (self.len == heap.len) {
            if (!(v > heap[0])) return;
            var i: usize = 0;
            while (true) {
                const l = 2 * i + 1;
                if (l >= heap.len) break;
                const r = l + 1;
                const child = if (r < heap.len and heap[r] < heap[l]) r else l;
                if (!(heap[child] < v)) break;
                heap[i] = heap[child];
                i = child;
            }
            heap[i] = v;
            return;
        }
        // A row that is gone or unfit guarantees nothing.
        if (!(v > -std.math.inf(f32))) return;
        var i = self.len;
        self.len += 1;
        while (i > 0) {
            const parent = (i - 1) / 2;
            if (heap[parent] <= v) break;
            heap[i] = heap[parent];
            i = parent;
        }
        heap[i] = v;
    }

    inline fn floor(self: *const Kept) f32 {
        return if (self.len == self.items.len) self.items[0] else -std.math.inf(f32);
    }
};

const PREFETCH_AHEAD = 8;

inline fn prefetchRow(row: [*]const RowCode, dim: usize) void {
    var off: usize = 0;
    while (off < dim) : (off += 64) @prefetch(row + off, .{});
}

inline fn loadAtomicFloor(a: *const std.atomic.Value(u32)) f32 {
    return @bitCast(a.load(.monotonic));
}

inline fn raiseAtomicFloor(a: *std.atomic.Value(u32), val: f32) void {
    if (!(val > -std.math.inf(f32))) return;
    var cur_bits = a.load(.monotonic);
    while (true) {
        const cur: f32 = @bitCast(cur_bits);
        if (!(val > cur)) return;
        if (a.cmpxchgWeak(cur_bits, @bitCast(val), .monotonic, .monotonic)) |actual| {
            cur_bits = actual;
        } else return;
    }
}

const Cand = struct { row: u32, upper: f32 };

const SlotState = struct {
    kept: Kept align(64) = .{ .items = &.{} },
    inline_buf: []Cand = &.{},
    inline_len: usize = 0,
    overflow: std.ArrayList(Cand) = .empty,
    oom: bool = false,

    inline fn reset(self: *SlotState) void {
        self.kept.len = 0;
        self.inline_len = 0;
        self.overflow.clearRetainingCapacity();
        self.oom = false;
    }

    fn pushCand(self: *SlotState, c: Cand) void {
        if (self.inline_len < self.inline_buf.len) {
            self.inline_buf[self.inline_len] = c;
            self.inline_len += 1;
            return;
        }
        self.overflow.append(std.heap.c_allocator, c) catch {
            self.oom = true;
        };
    }
};

/// The first pass for the queries of one call, over every row or over the
/// rows a filter left. Streams directly without allocating `upper[N]`.
pub const Search = struct {
    codes: []const RowCode,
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
    states: []SlotState,
    kept_items: []f32,
    cand_buf: []Cand,
    global_floor: [GROUP_MAX]std.atomic.Value(u32) = @splat(.init(@bitCast(-std.math.inf(f32)))),
    unfit: [GROUP_MAX]std.atomic.Value(u8) = @splat(.init(0)),
    queries: []const Query = &.{},

    /// Whether a first pass can pay for itself: `keep` results out of `total`
    /// rows.
    pub fn worthIt(total: usize, keep: usize) bool {
        return total >= min_rows and keep > 0 and keep <= total / 8;
    }

    pub fn init(
        a: std.mem.Allocator,
        codes: []const RowCode,
        factors: []const Factor,
        dim: usize,
        rows: ?[]const u32,
        total: usize,
        keep: usize,
        queries: usize,
    ) !Search {
        const slots = if (total * dim >= parallel_min_bytes) pool.slots() else 1;
        const group = @min(GROUP_MAX, @max(queries, 1));
        const count = group * slots;
        // Keep total inline cand buffer compact (~128 KiB max) so it stays inside ConnArena's warm slab.
        const inline_cap: usize = @max(16, @min(@max(64, keep * 2), (24 * 1024) / @max(count, 1)));
        const states = try a.alloc(SlotState, count);
        const kept_items = try a.alloc(f32, count * keep);
        const cand_buf = try a.alloc(Cand, count * inline_cap);
        for (states, 0..) |*st, i| {
            st.* = .{
                .kept = .{ .items = kept_items[i * keep ..][0..keep] },
                .inline_buf = cand_buf[i * inline_cap ..][0..inline_cap],
            };
        }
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
            .states = states,
            .kept_items = kept_items,
            .cand_buf = cand_buf,
        };
    }

    pub fn deinit(self: *Search) void {
        for (self.states) |*st| {
            st.overflow.deinit(std.heap.c_allocator);
        }
    }

    /// Score every row against `queries` (at most `group` of them).
    pub fn run(self: *Search, queries: []const Query) void {
        std.debug.assert(queries.len <= self.group);
        self.queries = queries;
        if (queries.len == 0) return;
        const neg_inf: u32 = @bitCast(-std.math.inf(f32));
        for (0..queries.len) |qi| {
            self.global_floor[qi].store(neg_inf, .monotonic);
            self.unfit[qi].store(0, .monotonic);
        }
        for (self.states[0 .. queries.len * self.slots]) |*st| st.reset();
        const parts = (self.total + self.chunk - 1) / self.chunk;
        if (self.slots > 1) pool.run(self, part, parts) else for (0..parts) |p| part(self, p, 0);
    }

    noinline fn admitCold(
        self: *Search,
        qi: usize,
        st: *SlotState,
        kept: *Kept,
        floor: *f32,
        idx: u32,
        mid: f32,
        off: f32,
        slack: f32,
    ) void {
        if (slack == INF_F32) {
            self.unfit[qi].store(1, .monotonic);
            return;
        }
        const hi_b = mid + off;
        const lo_b = mid - off;
        st.pushCand(.{ .row = idx, .upper = hi_b });
        if (lo_b > floor.*) {
            kept.offer(lo_b);
            const kf = kept.floor();
            if (kf > floor.*) floor.* = kf;
        }
    }

    fn part(raw: *anyopaque, p: usize, slot: usize) void {
        const self: *Search = @ptrCast(@alignCast(raw));
        const lo = p * self.chunk;
        const hi = @min(lo + self.chunk, self.total);
        const nq = self.queries.len;
        const base = slot * nq;

        // Multi-query 3x3 register-blocked pass when >= 3 single-pass queries in batch.
        var qi: usize = 0;
        while (qi < nq) {
            if (qi + 3 <= nq and
                self.queries[qi].lo_codes == null and
                self.queries[qi + 1].lo_codes == null and
                self.queries[qi + 2].lo_codes == null)
            {
                self.range3(qi, base + qi, lo, hi);
                qi += 3;
            } else {
                self.range1(qi, base + qi, lo, hi);
                qi += 1;
            }
        }
    }

    fn range1(self: *Search, qi: usize, state_idx: usize, lo: usize, hi: usize) void {
        const q = &self.queries[qi];
        const st = &self.states[state_idx];
        var kept = st.kept;
        var floor = @max(kept.floor(), loadAtomicFloor(&self.global_floor[qi]));

        const dim = self.dim;
        const codes = self.codes.ptr;
        const factors = self.factors.ptr;
        const q_ptr = q.codes.ptr;
        const q_bias = q.bias;
        const q_step = q.step;
        const q_reach = q.reach;
        const q_margin = q.margin;

        // Only `prepare` under AVX-VNNI splits a query, and only there are the low
        // codes what the kernels take (`i8`): elsewhere this block is not compiled.
        if (comptime use_vnni) split: {
            const lo_slice = q.lo_codes orelse break :split;
            // Split-i16 rare outlier-query path (still uses 4-row vpdpbusd!).
            const lo_ptr = lo_slice.ptr;
            if (self.rows) |rows| {
                var j = lo;
                while (j + 4 <= hi) : (j += 4) {
                    const r0 = rows[j];
                    const r1 = rows[j + 1];
                    const r2 = rows[j + 2];
                    const r3 = rows[j + 3];
                    const ptrs = [4][*]const RowCode{
                        codes + @as(usize, r0) * dim,
                        codes + @as(usize, r1) * dim,
                        codes + @as(usize, r2) * dim,
                        codes + @as(usize, r3) * dim,
                    };
                    const hi_d = dot4Raw(ptrs, q_ptr, dim);
                    const lo_d = dot4Raw(ptrs, lo_ptr, dim);
                    const idxs = [4]u32{ r0, r1, r2, r3 };
                    inline for (0..4) |k| {
                        const f = factors[idxs[k]];
                        const prod: i64 = @as(i64, hi_d[k]) * 128 + @as(i64, lo_d[k]) - q_bias;
                        const mid = @as(f32, @floatFromInt(prod)) * (q_step * f.gain);
                        const off = q_reach * f.slack + q_margin;
                        if (mid + off >= floor) {
                            @branchHint(.unlikely);
                            self.admitCold(qi, st, &kept, &floor, idxs[k], mid, off, f.slack);
                        }
                    }
                }
                while (j < hi) : (j += 1) {
                    const idx = rows[j];
                    const f = factors[idx];
                    const prod = queryDot(codes + @as(usize, idx) * dim, q, dim);
                    const mid = @as(f32, @floatFromInt(prod)) * (q_step * f.gain);
                    const off = q_reach * f.slack + q_margin;
                    if (mid + off >= floor) {
                        @branchHint(.unlikely);
                        self.admitCold(qi, st, &kept, &floor, idx, mid, off, f.slack);
                    }
                }
            } else {
                var idx = lo;
                while (idx + 4 <= hi) : (idx += 4) {
                    const base_ptr = codes + idx * dim;
                    const ptrs = [4][*]const RowCode{ base_ptr, base_ptr + dim, base_ptr + 2 * dim, base_ptr + 3 * dim };
                    const hi_d = dot4Raw(ptrs, q_ptr, dim);
                    const lo_d = dot4Raw(ptrs, lo_ptr, dim);
                    inline for (0..4) |k| {
                        const row_i = idx + k;
                        const f = factors[row_i];
                        const prod: i64 = @as(i64, hi_d[k]) * 128 + @as(i64, lo_d[k]) - q_bias;
                        const mid = @as(f32, @floatFromInt(prod)) * (q_step * f.gain);
                        const off = q_reach * f.slack + q_margin;
                        if (mid + off >= floor) {
                            @branchHint(.unlikely);
                            self.admitCold(qi, st, &kept, &floor, @intCast(row_i), mid, off, f.slack);
                        }
                    }
                }
                while (idx < hi) : (idx += 1) {
                    const f = factors[idx];
                    const prod = queryDot(codes + idx * dim, q, dim);
                    const mid = @as(f32, @floatFromInt(prod)) * (q_step * f.gain);
                    const off = q_reach * f.slack + q_margin;
                    if (mid + off >= floor) {
                        @branchHint(.unlikely);
                        self.admitCold(qi, st, &kept, &floor, @intCast(idx), mid, off, f.slack);
                    }
                }
            }
            st.kept = kept;
            raiseAtomicFloor(&self.global_floor[qi], floor);
            return;
        }

        const q_bias32: i32 = @intCast(q_bias);
        if (self.rows) |rows| {
            var j = lo;
            while (j + 4 <= hi) : (j += 4) {
                if (j + PREFETCH_AHEAD + 3 < rows.len) {
                    inline for (0..4) |k| {
                        prefetchRow(codes + @as(usize, rows[j + PREFETCH_AHEAD + k]) * dim, dim);
                    }
                }
                const r0 = rows[j];
                const r1 = rows[j + 1];
                const r2 = rows[j + 2];
                const r3 = rows[j + 3];
                const dots = dot4Raw(.{
                    codes + @as(usize, r0) * dim,
                    codes + @as(usize, r1) * dim,
                    codes + @as(usize, r2) * dim,
                    codes + @as(usize, r3) * dim,
                }, q_ptr, dim);
                const idxs = [4]u32{ r0, r1, r2, r3 };
                inline for (0..4) |k| {
                    const f = factors[idxs[k]];
                    const mid = @as(f32, @floatFromInt(dots[k] - q_bias32)) * (q_step * f.gain);
                    const off = q_reach * f.slack + q_margin;
                    if (mid + off >= floor) {
                        @branchHint(.unlikely);
                        self.admitCold(qi, st, &kept, &floor, idxs[k], mid, off, f.slack);
                    }
                }
            }
            while (j < hi) : (j += 1) {
                const idx = rows[j];
                const f = factors[idx];
                const prod = dotRaw(codes + @as(usize, idx) * dim, q_ptr, dim) - q_bias32;
                const mid = @as(f32, @floatFromInt(prod)) * (q_step * f.gain);
                const off = q_reach * f.slack + q_margin;
                if (mid + off >= floor) {
                    @branchHint(.unlikely);
                    self.admitCold(qi, st, &kept, &floor, idx, mid, off, f.slack);
                }
            }
        } else {
            var idx = lo;
            while (idx + 4 <= hi) : (idx += 4) {
                const base_ptr = codes + idx * dim;
                const dots = dot4Raw(.{
                    base_ptr,
                    base_ptr + dim,
                    base_ptr + 2 * dim,
                    base_ptr + 3 * dim,
                }, q_ptr, dim);
                inline for (0..4) |k| {
                    const row_i = idx + k;
                    const f = factors[row_i];
                    const mid = @as(f32, @floatFromInt(dots[k] - q_bias32)) * (q_step * f.gain);
                    const off = q_reach * f.slack + q_margin;
                    if (mid + off >= floor) {
                        @branchHint(.unlikely);
                        self.admitCold(qi, st, &kept, &floor, @intCast(row_i), mid, off, f.slack);
                    }
                }
            }
            while (idx < hi) : (idx += 1) {
                const f = factors[idx];
                const prod = dotRaw(codes + idx * dim, q_ptr, dim) - q_bias32;
                const mid = @as(f32, @floatFromInt(prod)) * (q_step * f.gain);
                const off = q_reach * f.slack + q_margin;
                if (mid + off >= floor) {
                    @branchHint(.unlikely);
                    self.admitCold(qi, st, &kept, &floor, @intCast(idx), mid, off, f.slack);
                }
            }
        }

        st.kept = kept;
        raiseAtomicFloor(&self.global_floor[qi], floor);
    }

    fn range3(self: *Search, q_base: usize, state_base: usize, lo: usize, hi: usize) void {
        const q0 = &self.queries[q_base];
        const q1 = &self.queries[q_base + 1];
        const q2 = &self.queries[q_base + 2];
        const q_ptrs = [3][*]const QueryCode{ q0.codes.ptr, q1.codes.ptr, q2.codes.ptr };
        const q_biases = [3]i32{ @intCast(q0.bias), @intCast(q1.bias), @intCast(q2.bias) };
        const q_steps = [3]f32{ q0.step, q1.step, q2.step };
        const q_reaches = [3]f32{ q0.reach, q1.reach, q2.reach };
        const q_margins = [3]f32{ q0.margin, q1.margin, q2.margin };

        var sts = [3]*SlotState{
            &self.states[state_base],
            &self.states[state_base + 1],
            &self.states[state_base + 2],
        };
        var kepts = [3]Kept{ sts[0].kept, sts[1].kept, sts[2].kept };
        var floors = [3]f32{
            @max(kepts[0].floor(), loadAtomicFloor(&self.global_floor[q_base])),
            @max(kepts[1].floor(), loadAtomicFloor(&self.global_floor[q_base + 1])),
            @max(kepts[2].floor(), loadAtomicFloor(&self.global_floor[q_base + 2])),
        };

        const dim = self.dim;
        const codes = self.codes.ptr;
        const factors = self.factors.ptr;

        if (self.rows) |rows| {
            var j = lo;
            while (j + 3 <= hi) : (j += 3) {
                if (j + PREFETCH_AHEAD + 2 < rows.len) {
                    inline for (0..3) |k| {
                        prefetchRow(codes + @as(usize, rows[j + PREFETCH_AHEAD + k]) * dim, dim);
                    }
                }
                const idxs = [3]u32{ rows[j], rows[j + 1], rows[j + 2] };
                const dots = dot3x3Raw(.{
                    codes + @as(usize, idxs[0]) * dim,
                    codes + @as(usize, idxs[1]) * dim,
                    codes + @as(usize, idxs[2]) * dim,
                }, q_ptrs, dim);
                const fs = [3]Factor{ factors[idxs[0]], factors[idxs[1]], factors[idxs[2]] };
                inline for (0..3) |k| {
                    inline for (0..3) |ri| {
                        const mid = @as(f32, @floatFromInt(dots[k][ri] - q_biases[k])) * (q_steps[k] * fs[ri].gain);
                        const off = q_reaches[k] * fs[ri].slack + q_margins[k];
                        if (mid + off >= floors[k]) {
                            @branchHint(.unlikely);
                            self.admitCold(q_base + k, sts[k], &kepts[k], &floors[k], idxs[ri], mid, off, fs[ri].slack);
                        }
                    }
                }
            }
            while (j < hi) : (j += 1) {
                const idx = rows[j];
                const f = factors[idx];
                const rptr = codes + @as(usize, idx) * dim;
                inline for (0..3) |k| {
                    const prod = dotRaw(rptr, q_ptrs[k], dim) - q_biases[k];
                    const mid = @as(f32, @floatFromInt(prod)) * (q_steps[k] * f.gain);
                    const off = q_reaches[k] * f.slack + q_margins[k];
                    if (mid + off >= floors[k]) {
                        @branchHint(.unlikely);
                        self.admitCold(q_base + k, sts[k], &kepts[k], &floors[k], idx, mid, off, f.slack);
                    }
                }
            }
        } else {
            var idx = lo;
            while (idx + 3 <= hi) : (idx += 3) {
                const base_ptr = codes + idx * dim;
                const dots = dot3x3Raw(.{ base_ptr, base_ptr + dim, base_ptr + 2 * dim }, q_ptrs, dim);
                const fs = [3]Factor{ factors[idx], factors[idx + 1], factors[idx + 2] };
                inline for (0..3) |k| {
                    inline for (0..3) |ri| {
                        const mid = @as(f32, @floatFromInt(dots[k][ri] - q_biases[k])) * (q_steps[k] * fs[ri].gain);
                        const off = q_reaches[k] * fs[ri].slack + q_margins[k];
                        if (mid + off >= floors[k]) {
                            @branchHint(.unlikely);
                            self.admitCold(q_base + k, sts[k], &kepts[k], &floors[k], @intCast(idx + ri), mid, off, fs[ri].slack);
                        }
                    }
                }
            }
            while (idx < hi) : (idx += 1) {
                const f = factors[idx];
                const rptr = codes + idx * dim;
                inline for (0..3) |k| {
                    const prod = dotRaw(rptr, q_ptrs[k], dim) - q_biases[k];
                    const mid = @as(f32, @floatFromInt(prod)) * (q_steps[k] * f.gain);
                    const off = q_reaches[k] * f.slack + q_margins[k];
                    if (mid + off >= floors[k]) {
                        @branchHint(.unlikely);
                        self.admitCold(q_base + k, sts[k], &kepts[k], &floors[k], @intCast(idx), mid, off, f.slack);
                    }
                }
            }
        }

        inline for (0..3) |k| {
            sts[k].kept = kepts[k];
            raiseAtomicFloor(&self.global_floor[q_base + k], floors[k]);
        }
    }

    /// The rows that can be among the best `keep` for query `qi` of the last
    /// `run`, in ascending order; null when any row is unfit (or OOM) and the
    /// query needs the full scan.
    pub fn shortlist(self: *Search, a: std.mem.Allocator, qi: usize) !?[]const u32 {
        if (self.unfit[qi].load(.monotonic) != 0) return null;
        const n = self.queries.len;
        const first = &self.states[qi].kept;
        var cap_est: usize = self.states[qi].inline_len + self.states[qi].overflow.items.len;
        if (self.states[qi].oom) return null;
        for (1..self.slots) |slot| {
            const st = &self.states[slot * n + qi];
            if (st.oom) return null;
            cap_est += st.inline_len + st.overflow.items.len;
            for (st.kept.items[0..st.kept.len]) |v| first.offer(v);
        }
        const floor = first.floor();

        var list: std.ArrayList(u32) = .empty;
        try list.ensureTotalCapacity(a, @max(32, cap_est));
        for (0..self.slots) |slot| {
            const st = &self.states[slot * n + qi];
            for (st.inline_buf[0..st.inline_len]) |c| {
                if (c.upper >= floor) list.appendAssumeCapacity(c.row);
            }
            for (st.overflow.items) |c| {
                if (c.upper >= floor) list.appendAssumeCapacity(c.row);
            }
        }
        std.sort.pdq(u32, list.items, {}, std.sort.asc(u32));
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
    var row: [1000]RowCode = undefined;
    var q: [1000]QueryCode = undefined;
    for (&row, &q) |*r, *x| {
        const c = random.intRangeAtMost(i8, -127, 127);
        r.* = if (use_vnni) @intCast(@as(i32, c) + 128) else c;
        x.* = random.intRangeAtMost(QueryCode, -QUERY_TOP, QUERY_TOP);
    }
    for ([_]usize{ 0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 128, 384, 1000 }) |dim| {
        var want: i64 = 0;
        for (row[0..dim], q[0..dim]) |r, x| {
            const c: i64 = if (use_vnni) @as(i64, r) - 128 else @as(i64, r);
            want += c * @as(i64, x);
        }
        try testing.expectEqual(want, @as(i64, dot(&row, &q, dim)));
    }
    // The extremes fit: 384 dimensions of the largest codes.
    @memset(&row, if (use_vnni) @as(u8, 1) else @as(i8, -127));
    @memset(&q, QUERY_TOP);
    try testing.expectEqual(@as(i32, -127 * @as(i32, QUERY_TOP) * 384), dot(&row, &q, 384));
}

/// Fill `v` with the vector shape `kind` at length scale `scale`.
fn shape(random: std.Random, kind: usize, scale: f32, v: []f32) void {
    for (v, 0..) |*x, i| x.* = switch (kind % 6) {
        0 => random.floatNorm(f32) * scale,
        1 => if (i == 3) scale else random.floatNorm(f32) * scale * 0.01,
        2 => @as(f32, @floatFromInt(random.intRangeAtMost(i8, -127, 127))) * scale,
        3 => if (random.uintLessThan(u8, 10) == 0) (random.float(f32) - 0.5) * scale else 0,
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
        const row = try testing.allocator.alloc(RowCode, dim);
        defer testing.allocator.free(row);
        const codes = try testing.allocator.alloc(QueryCode, dim * QUERY_CODE_STRIDE);
        defer testing.allocator.free(codes);
        const scales = [_]f32{ 1, 1e-6, 1e6, 1e-12, 1e7, 0.05, 30 };
        var checked: usize = 0;
        for (0..2100) |round_no| {
            shape(random, round_no, scales[round_no % scales.len], v);
            shape(random, round_no / 6, scales[(round_no / 42) % scales.len], q);
            const inv_norm = index.invNorm(v);
            const f = encode(v, inv_norm, row);
            const query = prepare(q, codes) orelse continue;
            if (f.slack == std.math.inf(f32)) continue;
            checked += 1;
            const exact = kernel.dot(q, v) * inv_norm;
            const b = bounds(&query, queryDot(row.ptr, &query, dim), f);
            try testing.expect(b[0] <= exact and exact <= b[1]);
            const q_norm = 1 / index.invNorm(q);
            if (dim >= 33 and round_no % 6 == 0) try testing.expect(b[1] - b[0] < 0.1 * q_norm);
        }
        try testing.expect(checked > 1000);
    }
}

test "what the bytes cannot stand for is left to the full scan" {
    const inf = std.math.inf(f32);
    var row: [4]RowCode = undefined;
    var codes: [4]QueryCode = undefined;
    for ([_][4]f32{
        .{ 1, std.math.nan(f32), 0, 0 },
        .{ 1, inf, 0, 0 },
        .{ -inf, 1, 0, 0 },
        .{ 3e12, 0, 0, 0 },
    }) |v| {
        try testing.expectEqual(inf, encode(&v, 1, &row).slack);
        try testing.expectEqual([4]RowCode{ ZERO_CODE, ZERO_CODE, ZERO_CODE, ZERO_CODE }, row);
        try testing.expect(prepare(&v, &codes) == null);
    }
    try testing.expectEqual(inf, encode(&.{ 1, 0, 0, 0 }, 7, &row).slack);
    try testing.expectEqual(inf, encode(&.{ 1e-20, 0, 0, 0 }, 1e20, &row).slack);
    try testing.expectEqual(@as(f32, 0), encode(&.{ 0, 0, 0, 0 }, 0, &row).slack);
    try testing.expectEqual(@as(f32, 0), encode(&.{ 1e-30, 0, 0, 0 }, 0, &row).slack);
    try testing.expect(prepare(&.{ 0, 0, 0, 0 }, &codes) == null);
    try testing.expect(prepare(&.{ 1e-12, 0, 0, 0 }, &codes) == null);
    try testing.expect(prepare(&.{}, codes[0..0]) == null);
    try testing.expect(prepare(&.{ 0.5, -0.25, 0, 1 }, &codes) != null);
    if (comptime use_vnni) {
        try testing.expectEqual([4]i8{ 64, -32, 0, QUERY_TOP }, codes);
    } else {
        try testing.expectEqual([4]i16{ 16384, -8192, 0, QUERY_TOP }, codes);
    }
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
    const codes = try a.alloc(RowCode, n * dim);
    const factors = try a.alloc(Factor, n);
    for (0..n) |r| {
        const v = vectors[r * dim ..][0..dim];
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
    const q_codes = try a.alloc(QueryCode, queries * dim * QUERY_CODE_STRIDE);
    var prepared: [queries]Query = undefined;
    for (0..queries) |qi| {
        shape(random, 0, 3, q[qi * dim ..][0..dim]);
        prepared[qi] = prepare(q[qi * dim ..][0..dim], q_codes[qi * dim * QUERY_CODE_STRIDE ..][0 .. dim * QUERY_CODE_STRIDE]).?;
    }

    for ([_]usize{ std.math.maxInt(usize), 0 }) |threshold| {
        parallel_min_bytes = threshold;
        part_bytes = 100 * dim;
        for ([_]?[]const u32{ null, every_third }) |rows| {
            const total = if (rows) |r| r.len else n;
            for ([_]usize{ 1, 10, 200 }) |keep| {
                var search = try Search.init(a, codes, factors, dim, rows, total, keep, queries);
                defer search.deinit();
                search.run(&prepared);
                for (0..queries) |qi| {
                    const list = (try search.shortlist(a, qi)).?;
                    const Scored = struct { sim: f32, idx: u32 };
                    var all: std.ArrayList(Scored) = .empty;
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
                    try testing.expect(list.len < total / 2);
                }
            }
        }
    }

    factors[40] = Factor.unfit;
    var search = try Search.init(a, codes, factors, dim, null, n, 10, 1);
    defer search.deinit();
    search.run(prepared[0..1]);
    try testing.expect(try search.shortlist(a, 0) == null);
}
