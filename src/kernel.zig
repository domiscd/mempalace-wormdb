//! The inner loop of the exact scan: one dot product per candidate row, plus
//! 4-way batched dot product with bit-identical reduction order.
//!
//! `-Dengine-kernel=true` builds the domain on the engine's own
//! `vector.distance.dot` instead, so the two can be measured against each
//! other on the same data.

const std = @import("std");
const builtin = @import("builtin");
const wormdb = @import("wormdb");
const build_options = @import("build_options");

const distance = wormdb.vector.distance;
const LANES = 8;
const V = @Vector(LANES, f32);

const has_fma = switch (builtin.cpu.arch) {
    .x86_64 => std.Target.x86.featureSetHas(builtin.cpu.features, .fma),
    .aarch64 => true,
    else => false,
};

inline fn step(acc: V, a: V, b: V) V {
    return if (has_fma) @mulAdd(V, a, b, acc) else acc + a * b;
}

/// Exact 2-chain FMA dot product with tree horizontal sum (`hsumVec`),
/// matching `dotWideBatch4` lane-for-lane to the last IEEE-754 bit so full
/// scans and coarse shortlists always produce bit-identical distances.
pub fn dotWide(a: []align(1) const f32, b: []align(1) const f32) f32 {
    const n = @min(a.len, b.len);
    var a0: V = @splat(0);
    var c0: V = @splat(0);
    var i: usize = 0;
    const step2 = LANES * 2;
    while (i + step2 <= n) : (i += step2) {
        a0 = step(a0, a[i..][0..LANES].*, b[i..][0..LANES].*);
        c0 = step(c0, a[i + LANES ..][0..LANES].*, b[i + LANES ..][0..LANES].*);
    }
    while (i + LANES <= n) : (i += LANES) {
        a0 = step(a0, a[i..][0..LANES].*, b[i..][0..LANES].*);
    }
    var sum = distance.hsumVec(LANES, a0 + c0);
    while (i < n) : (i += 1) sum += a[i] * b[i];
    return sum;
}

/// 4-way batched exact dot product: loads `q` once per 4 candidates and runs
/// 8 independent FMA chains (saturating dual FMA ports) with bit-identical
/// reduction order to `dotWide`.
pub fn dotWideBatch4(q: []align(1) const f32, b: [4][]align(1) const f32) [4]f32 {
    const n = q.len;
    const b0 = b[0];
    const b1 = b[1];
    const b2 = b[2];
    const b3 = b[3];
    var a0: V = @splat(0);
    var a1: V = @splat(0);
    var a2: V = @splat(0);
    var a3: V = @splat(0);
    var c0: V = @splat(0);
    var c1: V = @splat(0);
    var c2: V = @splat(0);
    var c3: V = @splat(0);
    var i: usize = 0;
    const step2 = LANES * 2;
    while (i + step2 <= n) : (i += step2) {
        const q0: V = q[i..][0..LANES].*;
        a0 = step(a0, q0, b0[i..][0..LANES].*);
        a1 = step(a1, q0, b1[i..][0..LANES].*);
        a2 = step(a2, q0, b2[i..][0..LANES].*);
        a3 = step(a3, q0, b3[i..][0..LANES].*);

        const q1: V = q[i + LANES ..][0..LANES].*;
        c0 = step(c0, q1, b0[i + LANES ..][0..LANES].*);
        c1 = step(c1, q1, b1[i + LANES ..][0..LANES].*);
        c2 = step(c2, q1, b2[i + LANES ..][0..LANES].*);
        c3 = step(c3, q1, b3[i + LANES ..][0..LANES].*);
    }
    while (i + LANES <= n) : (i += LANES) {
        const q0: V = q[i..][0..LANES].*;
        a0 = step(a0, q0, b0[i..][0..LANES].*);
        a1 = step(a1, q0, b1[i..][0..LANES].*);
        a2 = step(a2, q0, b2[i..][0..LANES].*);
        a3 = step(a3, q0, b3[i..][0..LANES].*);
    }
    var out = [4]f32{
        distance.hsumVec(LANES, a0 + c0),
        distance.hsumVec(LANES, a1 + c1),
        distance.hsumVec(LANES, a2 + c2),
        distance.hsumVec(LANES, a3 + c3),
    };
    while (i < n) : (i += 1) {
        const xq = q[i];
        out[0] += xq * b0[i];
        out[1] += xq * b1[i];
        out[2] += xq * b2[i];
        out[3] += xq * b3[i];
    }
    return out;
}

fn engineDotBatch4(q: []align(1) const f32, b: [4][]align(1) const f32) [4]f32 {
    return .{
        distance.dot(q, b[0]),
        distance.dot(q, b[1]),
        distance.dot(q, b[2]),
        distance.dot(q, b[3]),
    };
}

pub const dot = if (build_options.engine_kernel) distance.dot else dotWide;
pub const dotBatch4 = if (build_options.engine_kernel) engineDotBatch4 else dotWideBatch4;

pub const name = if (build_options.engine_kernel) "engine vector.distance.dot" else "domain dotWideBatch4 (8 chains)";

test "dotWide matches a scalar loop and agrees bit-for-bit with dotWideBatch4" {
    var a: [77]f32 = undefined;
    var b: [4][77]f32 = undefined;
    for (&a, 0..) |*x, i| x.* = @as(f32, @floatFromInt(i % 13)) - 6.0;
    for (0..4) |k| {
        var want: f64 = 0;
        for (&b[k], 0..) |*y, i| {
            y.* = @as(f32, @floatFromInt(((i + k) * 7) % 11)) * 0.25;
            want += @as(f64, a[i]) * @as(f64, y.*);
        }
        try std.testing.expectApproxEqAbs(@as(f32, @floatCast(want)), dotWide(&a, &b[k]), 1e-3);
    }
    const batched = dotWideBatch4(&a, .{ &b[0], &b[1], &b[2], &b[3] });
    for (0..4) |k| try std.testing.expectEqual(dotWide(&a, &b[k]), batched[k]);
    try std.testing.expectEqual(@as(f32, 0), dotWide(a[0..0], b[0][0..0]));
}
