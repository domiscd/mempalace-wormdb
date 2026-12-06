//! The inner loop of the exact scan: one dot product per candidate row.
//!
//! `-Dengine-kernel=true` builds the domain on the engine's own
//! `vector.distance.dot` instead, so the two can be measured against each
//! other on the same data.

const std = @import("std");
const builtin = @import("builtin");
const wormdb = @import("wormdb");
const build_options = @import("build_options");

const LANES = 8;
const CHAINS = 4;
const V = @Vector(LANES, f32);

const has_fma = switch (builtin.cpu.arch) {
    .x86_64 => std.Target.x86.featureSetHas(builtin.cpu.features, .fma),
    .aarch64 => true,
    else => false,
};

inline fn step(acc: V, a: V, b: V) V {
    // Without hardware FMA, @mulAdd becomes a libm call per lane.
    return if (has_fma) @mulAdd(V, a, b, acc) else acc + a * b;
}

/// Dot product with four independent accumulators.
///
/// A single accumulator makes every fused multiply-add wait for the previous
/// one (about four cycles each), so a 384-d dot product is latency-bound at
/// 48 dependent steps. Four chains let the core overlap them.
pub fn dotWide(a: []align(1) const f32, b: []align(1) const f32) f32 {
    const n = @min(a.len, b.len);
    var acc: [CHAINS]V = @splat(@splat(0));
    var i: usize = 0;
    while (i + LANES * CHAINS <= n) : (i += LANES * CHAINS) {
        inline for (0..CHAINS) |c| {
            const va: V = a[i + c * LANES ..][0..LANES].*;
            const vb: V = b[i + c * LANES ..][0..LANES].*;
            acc[c] = step(acc[c], va, vb);
        }
    }
    while (i + LANES <= n) : (i += LANES) {
        const va: V = a[i..][0..LANES].*;
        const vb: V = b[i..][0..LANES].*;
        acc[0] = step(acc[0], va, vb);
    }
    var sum = @reduce(.Add, (acc[0] + acc[1]) + (acc[2] + acc[3]));
    while (i < n) : (i += 1) sum += a[i] * b[i];
    return sum;
}

pub const dot = if (build_options.engine_kernel) wormdb.vector.distance.dot else dotWide;

pub const name = if (build_options.engine_kernel) "engine vector.distance.dot" else "domain dotWide (4 chains)";

test "dotWide matches a scalar loop" {
    var a: [77]f32 = undefined;
    var b: [77]f32 = undefined;
    var want: f64 = 0;
    for (&a, &b, 0..) |*x, *y, i| {
        x.* = @as(f32, @floatFromInt(i % 13)) - 6.0;
        y.* = @as(f32, @floatFromInt((i * 7) % 11)) * 0.25;
        want += @as(f64, x.*) * @as(f64, y.*);
    }
    try std.testing.expectApproxEqAbs(@as(f32, @floatCast(want)), dotWide(&a, &b), 1e-3);
    try std.testing.expectEqual(@as(f32, 0), dotWide(a[0..0], b[0..0]));
}
