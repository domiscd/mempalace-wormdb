//! Exact adaptive orthonormal subspace pre-filter (Tier 1 before `coarse.zig`).
//!
//! Real text/embedding manifolds (384-d to 1536-d) concentrate most of their
//! variance in a low-dimensional subspace. When the data exhibits such
//! structure (verified automatically via a sample tail-energy gate), this
//! index projects every unit row onto an exact `K = 32` orthonormal basis
//! rotated by the 32x32 Sylvester-Hadamard matrix (to equalize coordinate
//! magnitudes and minimize 8-bit quantization error).
//!
//! For any matrix `P` (rows in `f32`, `E = P P^T - I_K`, `orth_err = ||E||_F`),
//! any unit row `v_hat = v * inv_norm`, and any query `q`:
//!
//!   h   = P v_hat,    r_v = v_hat - P^T h
//!   q_h = P q,        r_q = q     - P^T q_h
//!
//! Exact algebraic identity:
//!
//!   q . v_hat = q_h . h - q_h^T E h + r_q . r_v
//!
//! Quantizing `h = s*c + e_h` and `q_h = t*d + f_h` yields a 100% exact
//! Cauchy-Schwarz interval around `(t*s)*(d.c)`:
//!
//!   |q . v_hat - (t*s)*(d.c)|
//!       <= |t*d| * |e_h| + |r_q| * |r_v|
//!          + |f_h| * |h| + orth_err * |q_h| * |h| + float_noise
//!
//! Hardware properties:
//! - `K = 32` fits in ONE single 32-byte YMM register -> ONE `{vex} vpdpbusd`
//!   instruction per row (`32 B` codes + `8 B` `SubFactor` = `40 B/row`!).
//! - At 100,000 rows that is only `4.0 MB` (100% L3-resident even at 500k rows!).
//! - On flat/isotropic embeddings (`mean_tail >= 0.45`), the gate declines to
//!   activate: 0 bytes allocated and 0 us overhead on every query.
//! - On out-of-subspace queries (`q_tail > 0.45 * |q|`), `prepare` returns
//!   null and the query immediately runs Tier 2 (`coarse.Search`).

const std = @import("std");
const builtin = @import("builtin");
const coarse = @import("coarse.zig");
const pool = @import("pool.zig");

pub const use_vnni = coarse.use_vnni;
pub const RowCode = coarse.RowCode;
pub const QueryCode = coarse.QueryCode;
pub const ZERO_CODE = coarse.ZERO_CODE;

/// Subspace dimensionality: exactly 32 bytes (1 YMM register = 1 `vpdpbusd` per row).
pub const K: usize = 32;
/// Minimum live rows before attempting to build the adaptive subspace index.
pub const MIN_ROWS: usize = 4096;
/// Minimum vector dimensionality where a 32-d projection provides meaningful reduction.
pub const MIN_DIM: usize = 128;
/// Minimum candidate rows in a query for Tier 1 subspace filtering to beat direct exact scan.
pub var min_query_rows: usize = 512;
/// Minimum `rows * nq` work before fanning out across the helper pool.
pub var parallel_min_work: usize = 32768;
/// Rows claimed per parallel chunk (`4096 * 40 B = 160 KiB`, L2-resident).
pub var part_rows: usize = 4096;

/// Sample size used for randomized subspace iteration + variance gate.
const SAMPLE_N: usize = 512;
/// Maximum mean orthogonal tail norm on sampled rows to activate the subspace index.
const GATE_MAX_TAIL: f64 = 0.45;
/// Maximum query orthogonal tail fraction (`|r_q| / |q|`) to use Tier 1 on a query.
const QUERY_MAX_TAIL_RATIO: f64 = 0.45;

const ROW_TOP: f32 = 127.0;
const QUERY_TOP: f32 = if (use_vnni) 127.0 else 32767.0;
const LONGEST: f64 = 1e10;
const SHORTEST_ROW: f64 = 1e-15;
const SHORTEST_QUERY: f64 = 1e-10;
const UNIT_SLACK: f64 = 1.0001;
const UP: f64 = 1.000001;
const INF_F32: f32 = std.math.inf(f32);
const GROUP_MAX: usize = 32;

/// Compact 8-byte per-row error metadata (`40 B/row` total with 32-byte codes).
pub const SubFactor = extern struct {
    /// Row head quantization step `s` (already applied to `v * inv_norm`).
    gain: f32 = 0,
    /// Upper-rounded `f16` bound on `|e_h| + proj_eps`.
    head_slack: f16 = 0,
    /// Upper-rounded `f16` bound on orthogonal residual norm `|r_v|`.
    tail_norm: f16 = 0,

    /// Deleted row: never a candidate, never raises floor.
    pub const gone: SubFactor = .{
        .gain = 0,
        .head_slack = std.math.nan(f16),
        .tail_norm = std.math.nan(f16),
    };
    /// Row that cannot be represented: always admitted as candidate, never raises floor.
    pub const unfit: SubFactor = .{
        .gain = 0,
        .head_slack = std.math.inf(f16),
        .tail_norm = std.math.inf(f16),
    };
};

comptime {
    std.debug.assert(@sizeOf(SubFactor) == 8);
}

/// Round a non-negative `f32` strictly UP to the next representable `f16`,
/// preserving `0`, `+inf`, and `NaN` so bounds are never underestimated.
pub inline fn ceilF16(x: f32) f16 {
    if (std.math.isNan(x)) return std.math.nan(f16);
    if (!(x > 0)) return 0;
    if (x > 65504.0) return std.math.inf(f16);
    const h: f16 = @floatCast(x);
    if (@as(f32, h) < x) {
        const bits: u16 = @bitCast(h);
        return @bitCast(bits + 1);
    }
    return h;
}

/// Adaptive orthonormal subspace index owned by a `Collection`.
pub const Index = struct {
    /// True once a build has been attempted (prevents re-probing isotropic data).
    attempted: bool = false,
    /// True when the subspace passed the variance gate and `codes`/`factors` are populated.
    ready: bool = false,
    dim: u32 = 0,
    /// Exact `||P P^T - I_K||_F` computed in `f64` at build time.
    orth_err: f64 = 0,
    /// `K * dim` row-major orthonormal basis (rotated by `H_32`).
    basis: []f32 = &.{},
    /// `rows * K` quantized head codes (32 bytes per row).
    codes: std.ArrayList(RowCode) = .empty,
    /// `rows` 8-byte `SubFactor`s.
    factors: std.ArrayList(SubFactor) = .empty,

    pub fn clear(self: *Index, a: std.mem.Allocator) void {
        if (self.basis.len > 0) a.free(self.basis);
        self.basis = &.{};
        self.codes.clearAndFree(a);
        self.factors.clearAndFree(a);
        self.dim = 0;
        self.orth_err = 0;
        self.ready = false;
        self.attempted = false;
    }

    pub fn memoryBytes(self: *const Index) usize {
        if (!self.ready) return 0;
        return self.basis.len * @sizeOf(f32) +
            self.codes.capacity * @sizeOf(RowCode) +
            self.factors.capacity * @sizeOf(SubFactor);
    }

    pub fn reserve(self: *Index, a: std.mem.Allocator, extra: usize) !void {
        if (!self.ready) return;
        try self.codes.ensureUnusedCapacity(a, extra * K);
        try self.factors.ensureUnusedCapacity(a, extra);
    }

    pub fn appendRowAssumeCapacity(self: *Index, v: []align(1) const f32, inv_norm: f32) void {
        if (!self.ready) return;
        const out = self.codes.addManyAsSliceAssumeCapacity(K);
        const f = self.encodeRow(v, inv_norm, out[0..K]);
        self.factors.appendAssumeCapacity(f);
    }

    pub fn updateRow(self: *Index, idx: usize, v: []align(1) const f32, inv_norm: f32) void {
        if (!self.ready) return;
        self.factors.items[idx] = self.encodeRow(v, inv_norm, self.codes.items[idx * K ..][0..K]);
    }

    pub fn markGone(self: *Index, idx: usize) void {
        if (!self.ready) return;
        self.factors.items[idx] = .gone;
    }

    pub fn moveRow(self: *Index, dst: usize, src: usize) void {
        if (!self.ready) return;
        @memcpy(self.codes.items[dst * K ..][0..K], self.codes.items[src * K ..][0..K]);
        self.factors.items[dst] = self.factors.items[src];
    }

    pub fn shrinkRetainingCapacity(self: *Index, len: usize) void {
        if (!self.ready) return;
        self.codes.shrinkRetainingCapacity(len * K);
        self.factors.shrinkRetainingCapacity(len);
    }

    /// Encode one row vector `v` (with precomputed `inv_norm`) into 32 head codes + `SubFactor`.
    pub fn encodeRow(self: *const Index, v: []align(1) const f32, inv_norm: f32, out: *[K]RowCode) SubFactor {
        std.debug.assert(v.len == self.dim);
        if (!(inv_norm >= 0 and inv_norm < INF_F32)) return unfitRow(out);
        const size = measureF32(v) orelse return unfitRow(out);
        if (!(size.norm <= LONGEST)) return unfitRow(out);
        if (inv_norm == 0 or size.top == 0) {
            @memset(out, ZERO_CODE);
            return .{};
        }
        const unit = size.norm * @as(f64, inv_norm);
        if (size.norm < SHORTEST_ROW or !(unit <= UNIT_SLACK)) return unfitRow(out);

        const dim: usize = self.dim;
        var h: [K]f32 = undefined;
        // 4-row-of-basis AVX2 FMA projection: loads `v` once per 4 basis rows.
        var k: usize = 0;
        while (k < K) : (k += 4) {
            const dots = dotBasis4(v, .{
                self.basis[(k + 0) * dim ..][0..dim],
                self.basis[(k + 1) * dim ..][0..dim],
                self.basis[(k + 2) * dim ..][0..dim],
                self.basis[(k + 3) * dim ..][0..dim],
            });
            h[k + 0] = dots[0] * inv_norm;
            h[k + 1] = dots[1] * inv_norm;
            h[k + 2] = dots[2] * inv_norm;
            h[k + 3] = dots[3] * inv_norm;
        }

        // Measure `h` in f64 (only 32 floats).
        var h_top: f32 = 0;
        var h_sq: f64 = 0;
        for (h) |x| {
            const ax = @abs(x);
            if (ax > h_top) h_top = ax;
            h_sq += @as(f64, x) * @as(f64, x);
        }
        const h_norm = @sqrt(h_sq);
        const proj_eps = @sqrt(@as(f64, K)) * (@as(f64, @floatFromInt(dim + 64)) / @as(f64, 1 << 22)) * (1.0 + self.orth_err) * UNIT_SLACK;
        const h_norm_lo = @max(0.0, h_norm - proj_eps);
        const h_norm_hi = h_norm + proj_eps;
        const tail_sq = @max(0.0, unit * unit - h_norm_lo * h_norm_lo + self.orth_err * h_norm_hi * h_norm_hi);
        const tail_f16 = ceilF16(@floatCast(@sqrt(tail_sq) * UP));

        if (h_top == 0) {
            @memset(out, ZERO_CODE);
            return .{
                .gain = 0,
                .head_slack = ceilF16(@floatCast(proj_eps * UP)),
                .tail_norm = tail_f16,
            };
        }

        const step = h_top / ROW_TOP;
        const to_code = ROW_TOP / h_top;
        var lost_sq: f64 = 0;
        for (0..K) |j| {
            const x = h[j];
            const code_f = @min(ROW_TOP, @max(-ROW_TOP, @floor(x * to_code + 0.5)));
            const ci: i32 = @intFromFloat(code_f);
            if (comptime use_vnni) {
                out[j] = @intCast(ci + 128);
            } else {
                out[j] = @intCast(ci);
            }
            const back = @as(f64, step) * @as(f64, code_f);
            const e = @as(f64, x) - back;
            lost_sq += e * e;
        }
        const head_slack = ceilF16(@floatCast((@sqrt(lost_sq) + proj_eps) * UP));
        return .{
            .gain = step,
            .head_slack = head_slack,
            .tail_norm = tail_f16,
        };
    }

    /// Build an adaptive subspace index over `vecs`/`inv_norms` (alive indicated by
    /// `alive_factors[i].slack` not NaN). Sets `out.attempted = true`; leaves
    /// `out.ready = false` with 0 retained bytes if the data fails the variance gate.
    pub fn build(
        a: std.mem.Allocator,
        vecs: []const [*]align(1) const f32,
        inv_norms: []const f32,
        alive_factors: []const coarse.Factor,
        dim: u32,
        room: usize,
        run: *const fn (*anyopaque, pool.Work, usize) void,
    ) !Index {
        var idx = Index{ .attempted = true, .ready = false };
        const n = vecs.len;
        if (n < MIN_ROWS or dim < MIN_DIM) return idx;

        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const ta = arena.allocator();
        const d: usize = dim;

        // 1. Sample up to SAMPLE_N evenly spaced finite normalized live rows.
        const step_rows = @max(@as(usize, 1), n / SAMPLE_N);
        var sample_vecs = try ta.alloc(f32, SAMPLE_N * d);
        var m: usize = 0;
        var r: usize = 0;
        while (r < n and m < SAMPLE_N) : (r += step_rows) {
            if (std.math.isNan(alive_factors[r].slack)) continue;
            const inv = inv_norms[r];
            if (!(inv > 0 and inv < INF_F32)) continue;
            const v = vecs[r][0..d];
            const sz = measureF32(v) orelse continue;
            if (sz.norm < SHORTEST_ROW or sz.norm > LONGEST or sz.norm * @as(f64, inv) > UNIT_SLACK) continue;
            const dst = sample_vecs[m * d ..][0..d];
            for (0..d) |j| dst[j] = v[j] * inv;
            m += 1;
        }
        if (m < K * 2) return idx;
        const X = sample_vecs[0 .. m * d];

        // 2. Deterministic 2-iteration randomized subspace power iteration in f64.
        const Q = try ta.alloc(f64, K * d);
        const Y = try ta.alloc(f64, K * m);
        var prng = std.Random.SplitMix64.init(0x5EED_50B5_AACE_0032);
        for (Q) |*q| {
            const u = @as(f64, @floatFromInt(prng.next() >> 11)) * (1.0 / @as(f64, 1 << 53));
            q.* = u * 2.0 - 1.0;
        }
        orthonormalizeMGS2(Q, d, &prng);

        for (0..2) |_| {
            // Y = Q * X^T  (K x m)
            for (0..K) |ki| {
                const qrow = Q[ki * d ..][0..d];
                const yrow = Y[ki * m ..][0..m];
                for (0..m) |mi| {
                    yrow[mi] = dotF64F32(qrow, X[mi * d ..][0..d]);
                }
            }
            // Q = Y * X  (K x d)
            @memset(Q, 0);
            for (0..K) |ki| {
                const qrow = Q[ki * d ..][0..d];
                const yrow = Y[ki * m ..][0..m];
                for (0..m) |mi| {
                    axpyF64F32(qrow, yrow[mi], X[mi * d ..][0..d]);
                }
            }
            orthonormalizeMGS2(Q, d, &prng);
        }

        // 3. Rotate orthonormal basis Q by 32x32 Sylvester-Hadamard matrix H_32
        //    to spread PC1 energy evenly across all 32 coordinates.
        const basis = try a.alloc(f32, K * d);
        errdefer a.free(basis);
        const inv_sqrt_k: f64 = 1.0 / @sqrt(@as(f64, K));
        for (0..K) |a_i| {
            const out_row = basis[a_i * d ..][0..d];
            for (0..d) |j| {
                var acc: f64 = 0;
                for (0..K) |b_i| {
                    const sign: f64 = if ((@popCount(a_i & b_i) & 1) == 0) 1.0 else -1.0;
                    acc += sign * Q[b_i * d + j];
                }
                out_row[j] = @floatCast(acc * inv_sqrt_k);
            }
        }

        // 4. Compute exact f64 orthogonality error ||P_f32 P_f32^T - I_K||_F.
        var orth_sq: f64 = 0;
        for (0..K) |a_i| {
            const ra = basis[a_i * d ..][0..d];
            for (0..K) |b_i| {
                const rb = basis[b_i * d ..][0..d];
                const g = dotF32AsF64(ra, rb) - (if (a_i == b_i) @as(f64, 1.0) else 0.0);
                orth_sq += g * g;
            }
        }
        const orth_err = @sqrt(orth_sq);
        if (!(orth_err < 1e-3)) {
            a.free(basis);
            return idx;
        }

        // 5. Adaptive variance gate on the sample: if mean orthogonal residual
        //    norm >= 0.45 (isotropic / flat heavy-tail), drop basis -> 0 bytes retained!
        var sum_tail: f64 = 0;
        for (0..m) |mi| {
            const xv = X[mi * d ..][0..d];
            var h_sq: f64 = 0;
            for (0..K) |ki| {
                const hj = dotF32AsF64(basis[ki * d ..][0..d], xv);
                h_sq += hj * hj;
            }
            const t_sq = @max(0.0, 1.0 - h_sq + orth_err * h_sq);
            sum_tail += @sqrt(t_sq);
        }
        if (sum_tail / @as(f64, @floatFromInt(m)) >= GATE_MAX_TAIL) {
            a.free(basis);
            return idx;
        }

        // 6. Gate passed! Allocate packed codes & factors and encode all rows in parallel.
        const cap = @max(room, n);
        var codes: std.ArrayList(RowCode) = .empty;
        errdefer codes.deinit(a);
        try codes.ensureTotalCapacityPrecise(a, cap * K);
        codes.items.len = n * K;

        var factors: std.ArrayList(SubFactor) = .empty;
        errdefer factors.deinit(a);
        try factors.ensureTotalCapacityPrecise(a, cap);
        factors.items.len = n;

        idx = .{
            .attempted = true,
            .ready = true,
            .dim = dim,
            .orth_err = orth_err,
            .basis = basis,
            .codes = codes,
            .factors = factors,
        };

        var enc = Encoder{
            .idx = &idx,
            .vecs = vecs,
            .inv_norms = inv_norms,
            .alive_factors = alive_factors,
            .n = n,
        };
        const ENC_PART: usize = 256;
        run(&enc, Encoder.part, (n + ENC_PART - 1) / ENC_PART);
        return idx;
    }

    const Encoder = struct {
        idx: *Index,
        vecs: []const [*]align(1) const f32,
        inv_norms: []const f32,
        alive_factors: []const coarse.Factor,
        n: usize,

        const PART: usize = 256;

        fn part(raw: *anyopaque, p: usize, _: usize) void {
            const self: *Encoder = @ptrCast(@alignCast(raw));
            const lo = p * PART;
            const hi = @min(lo + PART, self.n);
            const dim: usize = self.idx.dim;
            for (lo..hi) |r| {
                const out = self.idx.codes.items[r * K ..][0..K];
                if (std.math.isNan(self.alive_factors[r].slack)) {
                    @memset(out, ZERO_CODE);
                    self.idx.factors.items[r] = .gone;
                } else {
                    self.idx.factors.items[r] = self.idx.encodeRow(
                        self.vecs[r][0..dim],
                        self.inv_norms[r],
                        out,
                    );
                }
            }
        }
    };

    /// Project & quantize query `q` onto this subspace. Returns null if `q` is
    /// degenerate or has too much energy outside the subspace (`|r_q| > 0.45 |q|`),
    /// signaling the caller to run Tier 2 (`coarse.Search`) directly.
    pub fn prepare(self: *const Index, q: []align(1) const f32) ?Query {
        if (!self.ready or q.len != self.dim) return null;
        const size = measureF32(q) orelse return null;
        if (!(size.norm >= SHORTEST_QUERY and size.norm <= LONGEST)) return null;

        const dim: usize = self.dim;
        var qh: [K]f64 = undefined;
        var qh_sq: f64 = 0;
        var qh_top: f64 = 0;
        for (0..K) |ki| {
            const hj = dotF32AsF64(self.basis[ki * dim ..][0..dim], q);
            qh[ki] = hj;
            qh_sq += hj * hj;
            const ah = @abs(hj);
            if (ah > qh_top) qh_top = ah;
        }
        const qh_norm = @sqrt(qh_sq);
        const q_tail_sq = @max(0.0, size.norm * size.norm - qh_sq + self.orth_err * qh_sq);
        const q_tail = @sqrt(q_tail_sq);
        if (q_tail > QUERY_MAX_TAIL_RATIO * size.norm or qh_top == 0) return null;

        const h_max_norm = (1.0 + self.orth_err) * UNIT_SLACK;
        const float_noise = size.norm * @as(f64, @floatFromInt(dim + 64)) / @as(f64, 1 << 22);
        const orth_margin = self.orth_err * qh_norm * h_max_norm;

        var out: Query = undefined;
        out.has_lo = false;
        out.lo_codes = @splat(0);

        const step_f64 = qh_top / @as(f64, QUERY_TOP);
        const step: f32 = @floatCast(step_f64);
        const to_code = @as(f64, QUERY_TOP) / qh_top;
        var kept_sq: f64 = 0;
        var lost_sq: f64 = 0;
        var sum_d: i32 = 0;
        for (0..K) |j| {
            const x = qh[j];
            const d_f = @min(@as(f64, QUERY_TOP), @max(-@as(f64, QUERY_TOP), @floor(x * to_code + 0.5)));
            const di: i32 = @intFromFloat(d_f);
            out.codes[j] = @intCast(di);
            sum_d += di;
            const back = @as(f64, step) * d_f;
            const e = x - back;
            kept_sq += back * back;
            lost_sq += e * e;
        }
        const lost_norm = @sqrt(lost_sq);

        // On VNNI, if 8-bit query quantization loses > 0.5% of query norm (rare after H_32,
        // e.g. adversarial spikes), automatically upgrade to 15-bit split-i16!
        if (comptime use_vnni) {
            if (lost_norm > 0.005 * size.norm) {
                const SPLIT_TOP: f64 = 16256.0; // 127 * 128
                const s_step: f32 = @floatCast(qh_top / SPLIT_TOP);
                const s_to_code = SPLIT_TOP / qh_top;
                var s_kept_sq: f64 = 0;
                var s_lost_sq: f64 = 0;
                var s_sum: i32 = 0;
                for (0..K) |j| {
                    const x = qh[j];
                    const d_f = @min(SPLIT_TOP, @max(-SPLIT_TOP, @floor(x * s_to_code + 0.5)));
                    const d: i32 = @intFromFloat(d_f);
                    const hi: i32 = @divTrunc(d + (if (d >= 0) @as(i32, 64) else @as(i32, -64)), 128);
                    const lo: i32 = d - hi * 128;
                    out.codes[j] = @intCast(hi);
                    out.lo_codes[j] = @intCast(lo);
                    s_sum += d;
                    const back = @as(f64, s_step) * d_f;
                    const e = x - back;
                    s_kept_sq += back * back;
                    s_lost_sq += e * e;
                }
                out.has_lo = true;
                out.bias = s_sum * 128;
                out.step = s_step;
                out.reach = @floatCast(@sqrt(s_kept_sq) * UP);
                out.tail = @max(@as(f32, 1e-30), @as(f32, @floatCast(q_tail * UP)));
                out.margin = @floatCast((@sqrt(s_lost_sq) * h_max_norm + orth_margin + float_noise) * UP);
                return out;
            }
        }

        out.bias = if (use_vnni) sum_d * 128 else 0;
        out.step = step;
        out.reach = @floatCast(@sqrt(kept_sq) * UP);
        // Clamp `tail` strictly > 0 so `tail * (+inf)` for an unfit row is ALWAYS `+inf`, never NaN.
        out.tail = @max(@as(f32, 1e-30), @as(f32, @floatCast(q_tail * UP)));
        out.margin = @floatCast((lost_norm * h_max_norm + orth_margin + float_noise) * UP);
        return out;
    }
};

pub const Query = struct {
    codes: [K]QueryCode,
    lo_codes: [K]i8,
    has_lo: bool,
    bias: i32,
    step: f32,
    reach: f32,
    tail: f32,
    margin: f32,
};

fn unfitRow(out: *[K]RowCode) SubFactor {
    @memset(out, ZERO_CODE);
    return .unfit;
}

// ---------------------------------------------------------------------------
// Linear Algebra & SIMD Helpers
// ---------------------------------------------------------------------------

const Size = struct { top: f32, norm: f64 };

fn measureF32(v: []align(1) const f32) ?Size {
    const LANES = 8;
    const F = @Vector(LANES, f32);
    const D = @Vector(LANES, f64);
    const zero: F = @splat(0);
    var top: F = zero;
    var bad: F = zero;
    var sq: D = @splat(0);
    var i: usize = 0;
    while (i + LANES <= v.len) : (i += LANES) {
        const x: F = v[i..][0..LANES].*;
        top = @max(top, @abs(x));
        bad += x * zero;
        const w: D = @floatCast(x);
        sq += w * w;
    }
    var top_1 = @reduce(.Max, top);
    var bad_1 = @reduce(.Add, bad);
    var sq_1 = @reduce(.Add, sq);
    while (i < v.len) : (i += 1) {
        const x = v[i];
        top_1 = @max(top_1, @abs(x));
        bad_1 += x * 0;
        sq_1 += @as(f64, x) * @as(f64, x);
    }
    if (!(bad_1 == 0)) return null;
    return .{ .top = top_1, .norm = @sqrt(sq_1) };
}

/// 4-basis-row AVX2 FMA projection of `v`: loads `v` once per 4 rows of `P`.
inline fn dotBasis4(v: []align(1) const f32, b: [4][]const f32) [4]f32 {
    const W = 8;
    const V = @Vector(W, f32);
    const n = v.len;
    const b0 = b[0].ptr;
    const b1 = b[1].ptr;
    const b2 = b[2].ptr;
    const b3 = b[3].ptr;
    var a0: V = @splat(0);
    var a1: V = @splat(0);
    var a2: V = @splat(0);
    var a3: V = @splat(0);
    var i: usize = 0;
    while (i + W <= n) : (i += W) {
        const xv: V = v[i..][0..W].*;
        a0 = @mulAdd(V, xv, b0[i..][0..W].*, a0);
        a1 = @mulAdd(V, xv, b1[i..][0..W].*, a1);
        a2 = @mulAdd(V, xv, b2[i..][0..W].*, a2);
        a3 = @mulAdd(V, xv, b3[i..][0..W].*, a3);
    }
    var out = [4]f32{
        @reduce(.Add, a0),
        @reduce(.Add, a1),
        @reduce(.Add, a2),
        @reduce(.Add, a3),
    };
    while (i < n) : (i += 1) {
        const xv = v[i];
        out[0] += xv * b0[i];
        out[1] += xv * b1[i];
        out[2] += xv * b2[i];
        out[3] += xv * b3[i];
    }
    return out;
}

fn dotF32AsF64(a: []const f32, b: []align(1) const f32) f64 {
    const W = 4;
    const F = @Vector(W, f32);
    const D = @Vector(W, f64);
    var acc0: D = @splat(0);
    var acc1: D = @splat(0);
    var i: usize = 0;
    while (i + 2 * W <= a.len) : (i += 2 * W) {
        const a0: D = @floatCast(@as(F, a[i..][0..W].*));
        const b0: D = @floatCast(@as(F, b[i..][0..W].*));
        acc0 = @mulAdd(D, a0, b0, acc0);
        const a1: D = @floatCast(@as(F, a[i + W ..][0..W].*));
        const b1: D = @floatCast(@as(F, b[i + W ..][0..W].*));
        acc1 = @mulAdd(D, a1, b1, acc1);
    }
    var sum = @reduce(.Add, acc0 + acc1);
    while (i < a.len) : (i += 1) {
        sum += @as(f64, a[i]) * @as(f64, b[i]);
    }
    return sum;
}

fn dotF64F32(a: []const f64, b: []const f32) f64 {
    const W = 4;
    const F = @Vector(W, f32);
    const D = @Vector(W, f64);
    var acc0: D = @splat(0);
    var acc1: D = @splat(0);
    var i: usize = 0;
    while (i + 2 * W <= a.len) : (i += 2 * W) {
        const a0: D = a[i..][0..W].*;
        const b0: D = @floatCast(@as(F, b[i..][0..W].*));
        acc0 = @mulAdd(D, a0, b0, acc0);
        const a1: D = a[i + W ..][0..W].*;
        const b1: D = @floatCast(@as(F, b[i + W ..][0..W].*));
        acc1 = @mulAdd(D, a1, b1, acc1);
    }
    var sum = @reduce(.Add, acc0 + acc1);
    while (i < a.len) : (i += 1) sum += a[i] * @as(f64, b[i]);
    return sum;
}

fn axpyF64F32(dst: []f64, alpha: f64, src: []const f32) void {
    const W = 4;
    const F = @Vector(W, f32);
    const D = @Vector(W, f64);
    const av: D = @splat(alpha);
    var i: usize = 0;
    while (i + W <= dst.len) : (i += W) {
        const sv: D = @floatCast(@as(F, src[i..][0..W].*));
        dst[i..][0..W].* = @mulAdd(D, av, sv, dst[i..][0..W].*);
    }
    while (i < dst.len) : (i += 1) dst[i] += alpha * @as(f64, src[i]);
}

/// Two-pass Modified Gram-Schmidt in f64 on `K` rows of length `d`.
/// Replaces any rank-deficient direction with a deterministic orthogonal unit vector.
fn orthonormalizeMGS2(Q: []f64, d: usize, prng: *std.Random.SplitMix64) void {
    for (0..K) |k| {
        const qk = Q[k * d ..][0..d];
        var attempt: usize = 0;
        while (true) : (attempt += 1) {
            for (0..2) |_| {
                for (0..k) |j| {
                    const qj = Q[j * d ..][0..d];
                    var dot_v: f64 = 0;
                    for (0..d) |i| dot_v += qk[i] * qj[i];
                    for (0..d) |i| qk[i] -= dot_v * qj[i];
                }
            }
            var nrm_sq: f64 = 0;
            for (0..d) |i| nrm_sq += qk[i] * qk[i];
            const nrm = @sqrt(nrm_sq);
            if (nrm > 1e-12) {
                const inv = 1.0 / nrm;
                for (0..d) |i| qk[i] *= inv;
                break;
            }
            // Rank-deficient direction: reseed deterministically and re-orthogonalize.
            if (attempt < d) {
                @memset(qk, 0);
                qk[(k + attempt * 7) % d] = 1.0;
            } else {
                for (qk) |*x| {
                    const u = @as(f64, @floatFromInt(prng.next() >> 11)) * (1.0 / @as(f64, 1 << 53));
                    x.* = u * 2.0 - 1.0;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 1-Instruction K=32 AVX-VNNI / Portable SIMD Kernels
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

/// Horizontally reduce four `@Vector(8, i32)` accumulators into one `@Vector(4, i32)`.
inline fn hsum4xI32x8(
    a0: @Vector(8, i32),
    a1: @Vector(8, i32),
    a2: @Vector(8, i32),
    a3: @Vector(8, i32),
) @Vector(4, i32) {
    const b0 = @shuffle(i32, a0, undefined, [4]i32{ 0, 1, 2, 3 }) + @shuffle(i32, a0, undefined, [4]i32{ 4, 5, 6, 7 });
    const b1 = @shuffle(i32, a1, undefined, [4]i32{ 0, 1, 2, 3 }) + @shuffle(i32, a1, undefined, [4]i32{ 4, 5, 6, 7 });
    const b2 = @shuffle(i32, a2, undefined, [4]i32{ 0, 1, 2, 3 }) + @shuffle(i32, a2, undefined, [4]i32{ 4, 5, 6, 7 });
    const b3 = @shuffle(i32, a3, undefined, [4]i32{ 0, 1, 2, 3 }) + @shuffle(i32, a3, undefined, [4]i32{ 4, 5, 6, 7 });
    const t0 = @shuffle(i32, b0, b1, [4]i32{ 0, 2, ~@as(i32, 0), ~@as(i32, 2) }) +
        @shuffle(i32, b0, b1, [4]i32{ 1, 3, ~@as(i32, 1), ~@as(i32, 3) });
    const t1 = @shuffle(i32, b2, b3, [4]i32{ 0, 2, ~@as(i32, 0), ~@as(i32, 2) }) +
        @shuffle(i32, b2, b3, [4]i32{ 1, 3, ~@as(i32, 1), ~@as(i32, 3) });
    return @shuffle(i32, t0, t1, [4]i32{ 0, 2, ~@as(i32, 0), ~@as(i32, 2) }) +
        @shuffle(i32, t0, t1, [4]i32{ 1, 3, ~@as(i32, 1), ~@as(i32, 3) });
}

inline fn dot1K32(row: *const [K]RowCode, q: *const Query) i32 {
    if (comptime use_vnni) {
        const zero: @Vector(8, i32) = @splat(0);
        const r: @Vector(32, u8) = row.*;
        const qv: @Vector(32, i8) = q.codes;
        const hi = hsumI32x8(vpdpbusd(zero, r, qv));
        if (q.has_lo) {
            const ql: @Vector(32, i8) = q.lo_codes;
            const lo = hsumI32x8(vpdpbusd(zero, r, ql));
            return hi * 128 + lo - q.bias;
        }
        return hi - q.bias;
    } else {
        const rv0: @Vector(16, i32) = @as(@Vector(16, i8), row[0..16].*);
        const qv0: @Vector(16, i32) = @as(@Vector(16, i16), q.codes[0..16].*);
        const rv1: @Vector(16, i32) = @as(@Vector(16, i8), row[16..32].*);
        const qv1: @Vector(16, i32) = @as(@Vector(16, i16), q.codes[16..32].*);
        return @reduce(.Add, rv0 * qv0 + rv1 * qv1);
    }
}

/// 4-row SIMD K=32 dot product returning signed bias-corrected `@Vector(4, i32)`.
inline fn dot4K32(
    r0: @Vector(K, RowCode),
    r1: @Vector(K, RowCode),
    r2: @Vector(K, RowCode),
    r3: @Vector(K, RowCode),
    q: *const Query,
) @Vector(4, i32) {
    if (comptime use_vnni) {
        const zero: @Vector(8, i32) = @splat(0);
        const qv: @Vector(32, i8) = q.codes;
        const hi = hsum4xI32x8(
            vpdpbusd(zero, r0, qv),
            vpdpbusd(zero, r1, qv),
            vpdpbusd(zero, r2, qv),
            vpdpbusd(zero, r3, qv),
        );
        const bias4: @Vector(4, i32) = @splat(q.bias);
        if (q.has_lo) {
            const ql: @Vector(32, i8) = q.lo_codes;
            const lo = hsum4xI32x8(
                vpdpbusd(zero, r0, ql),
                vpdpbusd(zero, r1, ql),
                vpdpbusd(zero, r2, ql),
                vpdpbusd(zero, r3, ql),
            );
            const mul128: @Vector(4, i32) = @splat(128);
            return hi * mul128 + lo - bias4;
        }
        return hi - bias4;
    } else {
        const rows = [4]@Vector(K, RowCode){ r0, r1, r2, r3 };
        var out: [4]i32 = undefined;
        const q0: @Vector(16, i32) = @as(@Vector(16, i16), q.codes[0..16].*);
        const q1: @Vector(16, i32) = @as(@Vector(16, i16), q.codes[16..32].*);
        inline for (0..4) |j| {
            const a: [K]i8 = rows[j];
            const rv0: @Vector(16, i32) = @as(@Vector(16, i8), a[0..16].*);
            const rv1: @Vector(16, i32) = @as(@Vector(16, i8), a[16..32].*);
            out[j] = @reduce(.Add, rv0 * q0 + rv1 * q1);
        }
        return out;
    }
}

// ---------------------------------------------------------------------------
// Streaming Zero-upper[] Parallel Search (Identical Exact Pruning Contract)
// ---------------------------------------------------------------------------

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
        if (!(v > -INF_F32)) return;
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
        return if (self.len == self.items.len) self.items[0] else -INF_F32;
    }
};

inline fn loadAtomicFloor(a: *const std.atomic.Value(u32)) f32 {
    return @bitCast(a.load(.monotonic));
}

inline fn raiseAtomicFloor(a: *std.atomic.Value(u32), val: f32) void {
    if (!(val > -INF_F32)) return;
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

    inline fn pushCand(self: *SlotState, row: u32, upper: f32) void {
        if (self.inline_len < self.inline_buf.len) {
            self.inline_buf[self.inline_len] = .{ .row = row, .upper = upper };
            self.inline_len += 1;
            return;
        }
        self.pushOverflow(row, upper);
    }

    noinline fn pushOverflow(self: *SlotState, row: u32, upper: f32) void {
        self.overflow.append(std.heap.c_allocator, .{ .row = row, .upper = upper }) catch {
            self.oom = true;
        };
    }

    fn reset(self: *SlotState) void {
        self.kept.len = 0;
        self.inline_len = 0;
        self.overflow.clearRetainingCapacity();
        self.oom = false;
    }

    fn deinit(self: *SlotState) void {
        self.overflow.deinit(std.heap.c_allocator);
    }
};

pub const Search = struct {
    codes: []const RowCode,
    factors: []const SubFactor,
    candidates: ?[]const u32,
    total: usize,
    keep: usize,
    group: usize,
    chunk: usize,
    slots: usize,
    states: []SlotState,
    floors: []f32,
    global_floors: []std.atomic.Value(u32),
    unfit: []std.atomic.Value(u8),
    queries: []const Query = &.{},

    pub fn worthIt(live: usize, keep: usize) bool {
        return keep > 0 and live >= min_query_rows and live > keep * 4;
    }

    pub fn init(
        a: std.mem.Allocator,
        sub: *const Index,
        candidates: ?[]const u32,
        total: usize,
        keep: usize,
        nq: usize,
    ) !Search {
        const group = @min(nq, GROUP_MAX);
        const slots = if (total * group >= parallel_min_work) pool.slots() else 1;
        const n_states = slots * group;
        const states = try a.alloc(SlotState, n_states);
        const heaps = try a.alloc(f32, n_states * keep);
        const inline_cap: usize = @min(@max(keep * 8, 64), 512);
        const inline_storage = try a.alloc(Cand, n_states * inline_cap);
        for (states, 0..) |*st, i| {
            st.* = .{
                .kept = .{ .items = heaps[i * keep ..][0..keep] },
                .inline_buf = inline_storage[i * inline_cap ..][0..inline_cap],
            };
        }
        const floors = try a.alloc(f32, group);
        const global_floors = try a.alloc(std.atomic.Value(u32), group);
        for (global_floors) |*gf| gf.* = .init(@bitCast(-INF_F32));
        const unfit = try a.alloc(std.atomic.Value(u8), group);
        for (unfit) |*u| u.* = .init(0);
        return .{
            .codes = sub.codes.items,
            .factors = sub.factors.items,
            .candidates = candidates,
            .total = total,
            .keep = keep,
            .group = group,
            .chunk = @max(64, part_rows),
            .slots = slots,
            .states = states,
            .floors = floors,
            .global_floors = global_floors,
            .unfit = unfit,
        };
    }

    pub fn deinit(self: *Search) void {
        for (self.states) |*st| st.deinit();
    }

    pub fn run(self: *Search, queries: []const Query) void {
        std.debug.assert(queries.len <= self.group);
        self.queries = queries;
        if (queries.len == 0) return;

        const use_slots: usize = if (self.slots > 1 and self.total * queries.len >= parallel_min_work) self.slots else 1;
        for (0..use_slots) |s| {
            for (0..queries.len) |q| self.states[s * self.group + q].reset();
        }
        for (self.global_floors[0..queries.len]) |*gf| gf.store(@bitCast(-INF_F32), .monotonic);
        for (self.unfit[0..queries.len]) |*u| u.store(0, .monotonic);

        if (use_slots > 1) {
            const parts = (self.total + self.chunk - 1) / self.chunk;
            pool.run(self, part, parts);
        } else {
            self.scan(0, 0, self.total);
        }

        // Exact final floor per query = k-th largest lower bound across all slots.
        for (0..queries.len) |q| {
            const dst = &self.states[q].kept;
            for (1..use_slots) |s| {
                const src = &self.states[s * self.group + q].kept;
                for (src.items[0..src.len]) |v| dst.offer(v);
            }
            self.floors[q] = dst.floor();
        }
    }

    /// Ascending shortlist of rows that could still be among the top `keep` for query `at`.
    pub fn shortlist(self: *const Search, a: std.mem.Allocator, at: usize) !?[]u32 {
        if (self.unfit[at].load(.monotonic) != 0) return null;
        const floor = self.floors[at];
        if (!(floor > -INF_F32)) return null;

        const use_slots: usize = if (self.slots > 1 and self.total * self.queries.len >= parallel_min_work) self.slots else 1;
        var count: usize = 0;
        for (0..use_slots) |s| {
            const st = &self.states[s * self.group + at];
            if (st.oom) return null;
            for (st.inline_buf[0..st.inline_len]) |c| {
                if (c.upper >= floor) count += 1;
            }
            for (st.overflow.items) |c| {
                if (c.upper >= floor) count += 1;
            }
        }
        const out = try a.alloc(u32, count);
        var w: usize = 0;
        for (0..use_slots) |s| {
            const st = &self.states[s * self.group + at];
            for (st.inline_buf[0..st.inline_len]) |c| {
                if (c.upper >= floor) {
                    out[w] = c.row;
                    w += 1;
                }
            }
            for (st.overflow.items) |c| {
                if (c.upper >= floor) {
                    out[w] = c.row;
                    w += 1;
                }
            }
        }
        if (use_slots > 1 and w > 1) {
            std.sort.pdq(u32, out[0..w], {}, std.sort.asc(u32));
        }
        return out[0..w];
    }

    fn part(raw: *anyopaque, p: usize, slot: usize) void {
        const self: *Search = @ptrCast(@alignCast(raw));
        const lo = p * self.chunk;
        self.scan(slot, lo, @min(lo + self.chunk, self.total));
    }

    fn scan(self: *Search, slot: usize, lo: usize, hi: usize) void {
        if (self.queries.len == 1) {
            self.scanOne(slot, lo, hi);
        } else {
            self.scanMulti(slot, lo, hi);
        }
    }

    noinline fn admitCold(
        st: *SlotState,
        gfloor: *std.atomic.Value(u32),
        unfit_flag: *std.atomic.Value(u8),
        row: u32,
        lo_b: f32,
        hi_b: f32,
        floor: *f32,
        kept_floor: *f32,
    ) void {
        if (hi_b == INF_F32) {
            unfit_flag.store(1, .monotonic);
            return;
        }
        if (hi_b >= floor.*) {
            st.pushCand(row, hi_b);
        }
        if (lo_b > kept_floor.*) {
            st.kept.offer(lo_b);
            const nf = st.kept.floor();
            if (nf > kept_floor.*) {
                kept_floor.* = nf;
                if (nf > floor.*) {
                    floor.* = nf;
                    raiseAtomicFloor(gfloor, nf);
                }
            }
        }
    }

    fn scanOne(self: *Search, slot: usize, lo: usize, hi: usize) void {
        const q = &self.queries[0];
        const st = &self.states[slot * self.group];
        const gfloor = &self.global_floors[0];
        const unfit_flag = &self.unfit[0];
        var kept_floor = st.kept.floor();
        var floor = @max(kept_floor, loadAtomicFloor(gfloor));

        const q_step4: @Vector(4, f32) = @splat(q.step);
        const q_reach4: @Vector(4, f32) = @splat(q.reach);
        const q_tail4: @Vector(4, f32) = @splat(q.tail);
        const q_margin4: @Vector(4, f32) = @splat(q.margin);
        const codes = self.codes.ptr;
        const factors = self.factors.ptr;

        if (self.candidates) |cand| {
            var j = lo;
            while (j + 4 <= hi) : (j += 4) {
                if ((j & 255) == 0) floor = @max(floor, loadAtomicFloor(gfloor));
                const r0 = cand[j];
                const r1 = cand[j + 1];
                const r2 = cand[j + 2];
                const r3 = cand[j + 3];
                const dots4 = dot4K32(
                    codes[r0 * K ..][0..K].*,
                    codes[r1 * K ..][0..K].*,
                    codes[r2 * K ..][0..K].*,
                    codes[r3 * K ..][0..K].*,
                    q,
                );
                const f0 = factors[r0];
                const f1 = factors[r1];
                const f2 = factors[r2];
                const f3 = factors[r3];
                const gain4: @Vector(4, f32) = .{ f0.gain, f1.gain, f2.gain, f3.gain };
                const hs4: @Vector(4, f32) = .{ @floatCast(f0.head_slack), @floatCast(f1.head_slack), @floatCast(f2.head_slack), @floatCast(f3.head_slack) };
                const tn4: @Vector(4, f32) = .{ @floatCast(f0.tail_norm), @floatCast(f1.tail_norm), @floatCast(f2.tail_norm), @floatCast(f3.tail_norm) };
                const mid = @as(@Vector(4, f32), @floatFromInt(dots4)) * (q_step4 * gain4);
                const off = q_reach4 * hs4 + q_tail4 * tn4 + q_margin4;
                const lo4 = mid - off;
                const hi4 = mid + off;
                const floor4: @Vector(4, f32) = @splat(floor);
                const kfloor4: @Vector(4, f32) = @splat(kept_floor);
                const m_hi: u4 = @bitCast(hi4 >= floor4);
                const m_lo: u4 = @bitCast(lo4 > kfloor4);
                if ((m_hi | m_lo) != 0) {
                    const rows = [4]u32{ r0, r1, r2, r3 };
                    const lo_a: [4]f32 = lo4;
                    const hi_a: [4]f32 = hi4;
                    inline for (0..4) |idx| {
                        if (((m_hi | m_lo) & (@as(u4, 1) << idx)) != 0) {
                            admitCold(st, gfloor, unfit_flag, rows[idx], lo_a[idx], hi_a[idx], &floor, &kept_floor);
                        }
                    }
                }
            }
            while (j < hi) : (j += 1) {
                const r = cand[j];
                const f = factors[r];
                const p = dot1K32(codes[r * K ..][0..K], q);
                const mid = @as(f32, @floatFromInt(p)) * (q.step * f.gain);
                const off = q.reach * @as(f32, @floatCast(f.head_slack)) + q.tail * @as(f32, @floatCast(f.tail_norm)) + q.margin;
                const lo_b = mid - off;
                const hi_b = mid + off;
                if (hi_b >= floor or lo_b > kept_floor) {
                    admitCold(st, gfloor, unfit_flag, r, lo_b, hi_b, &floor, &kept_floor);
                }
            }
        } else {
            var r = lo;
            while (r + 4 <= hi) : (r += 4) {
                if ((r & 255) == 0) floor = @max(floor, loadAtomicFloor(gfloor));
                const base = r * K;
                const dots4 = dot4K32(
                    codes[base..][0..K].*,
                    codes[base + K ..][0..K].*,
                    codes[base + 2 * K ..][0..K].*,
                    codes[base + 3 * K ..][0..K].*,
                    q,
                );
                const f0 = factors[r];
                const f1 = factors[r + 1];
                const f2 = factors[r + 2];
                const f3 = factors[r + 3];
                const gain4: @Vector(4, f32) = .{ f0.gain, f1.gain, f2.gain, f3.gain };
                const hs4: @Vector(4, f32) = .{ @floatCast(f0.head_slack), @floatCast(f1.head_slack), @floatCast(f2.head_slack), @floatCast(f3.head_slack) };
                const tn4: @Vector(4, f32) = .{ @floatCast(f0.tail_norm), @floatCast(f1.tail_norm), @floatCast(f2.tail_norm), @floatCast(f3.tail_norm) };
                const mid = @as(@Vector(4, f32), @floatFromInt(dots4)) * (q_step4 * gain4);
                const off = q_reach4 * hs4 + q_tail4 * tn4 + q_margin4;
                const lo4 = mid - off;
                const hi4 = mid + off;
                const floor4: @Vector(4, f32) = @splat(floor);
                const kfloor4: @Vector(4, f32) = @splat(kept_floor);
                const m_hi: u4 = @bitCast(hi4 >= floor4);
                const m_lo: u4 = @bitCast(lo4 > kfloor4);
                if ((m_hi | m_lo) != 0) {
                    const lo_a: [4]f32 = lo4;
                    const hi_a: [4]f32 = hi4;
                    inline for (0..4) |idx| {
                        if (((m_hi | m_lo) & (@as(u4, 1) << idx)) != 0) {
                            admitCold(st, gfloor, unfit_flag, @intCast(r + idx), lo_a[idx], hi_a[idx], &floor, &kept_floor);
                        }
                    }
                }
            }
            while (r < hi) : (r += 1) {
                const f = factors[r];
                const p = dot1K32(codes[r * K ..][0..K], q);
                const mid = @as(f32, @floatFromInt(p)) * (q.step * f.gain);
                const off = q.reach * @as(f32, @floatCast(f.head_slack)) + q.tail * @as(f32, @floatCast(f.tail_norm)) + q.margin;
                const lo_b = mid - off;
                const hi_b = mid + off;
                if (hi_b >= floor or lo_b > kept_floor) {
                    admitCold(st, gfloor, unfit_flag, @intCast(r), lo_b, hi_b, &floor, &kept_floor);
                }
            }
        }
    }

    fn scanMulti(self: *Search, slot: usize, lo: usize, hi: usize) void {
        const nq = self.queries.len;
        const queries = self.queries;
        const slot_states = self.states[slot * self.group ..][0..nq];
        const gfloors = self.global_floors[0..nq];
        const unfits = self.unfit[0..nq];
        var floors: [GROUP_MAX]f32 = undefined;
        var kept_floors: [GROUP_MAX]f32 = undefined;
        for (0..nq) |qi| {
            kept_floors[qi] = slot_states[qi].kept.floor();
            floors[qi] = @max(kept_floors[qi], loadAtomicFloor(&gfloors[qi]));
        }

        const codes = self.codes.ptr;
        const factors = self.factors.ptr;

        var j = lo;
        while (j + 4 <= hi) : (j += 4) {
            if ((j & 255) == 0) {
                for (0..nq) |qi| floors[qi] = @max(floors[qi], loadAtomicFloor(&gfloors[qi]));
            }
            const rows: [4]u32 = if (self.candidates) |cand|
                .{ cand[j], cand[j + 1], cand[j + 2], cand[j + 3] }
            else
                .{ @intCast(j), @intCast(j + 1), @intCast(j + 2), @intCast(j + 3) };

            // Load 4 rows ONCE into registers, score against ALL `nq` queries!
            const vr0: @Vector(K, RowCode) = codes[rows[0] * K ..][0..K].*;
            const vr1: @Vector(K, RowCode) = codes[rows[1] * K ..][0..K].*;
            const vr2: @Vector(K, RowCode) = codes[rows[2] * K ..][0..K].*;
            const vr3: @Vector(K, RowCode) = codes[rows[3] * K ..][0..K].*;
            const f0 = factors[rows[0]];
            const f1 = factors[rows[1]];
            const f2 = factors[rows[2]];
            const f3 = factors[rows[3]];
            const gain4: @Vector(4, f32) = .{ f0.gain, f1.gain, f2.gain, f3.gain };
            const hs4: @Vector(4, f32) = .{ @floatCast(f0.head_slack), @floatCast(f1.head_slack), @floatCast(f2.head_slack), @floatCast(f3.head_slack) };
            const tn4: @Vector(4, f32) = .{ @floatCast(f0.tail_norm), @floatCast(f1.tail_norm), @floatCast(f2.tail_norm), @floatCast(f3.tail_norm) };

            for (0..nq) |qi| {
                const q = &queries[qi];
                const dots4 = dot4K32(vr0, vr1, vr2, vr3, q);
                const q_step4: @Vector(4, f32) = @splat(q.step);
                const q_reach4: @Vector(4, f32) = @splat(q.reach);
                const q_tail4: @Vector(4, f32) = @splat(q.tail);
                const q_margin4: @Vector(4, f32) = @splat(q.margin);
                const mid = @as(@Vector(4, f32), @floatFromInt(dots4)) * (q_step4 * gain4);
                const off = q_reach4 * hs4 + q_tail4 * tn4 + q_margin4;
                const lo4 = mid - off;
                const hi4 = mid + off;
                const floor4: @Vector(4, f32) = @splat(floors[qi]);
                const kfloor4: @Vector(4, f32) = @splat(kept_floors[qi]);
                const m_hi: u4 = @bitCast(hi4 >= floor4);
                const m_lo: u4 = @bitCast(lo4 > kfloor4);
                if ((m_hi | m_lo) != 0) {
                    const lo_a: [4]f32 = lo4;
                    const hi_a: [4]f32 = hi4;
                    inline for (0..4) |idx| {
                        if (((m_hi | m_lo) & (@as(u4, 1) << idx)) != 0) {
                            admitCold(&slot_states[qi], &gfloors[qi], &unfits[qi], rows[idx], lo_a[idx], hi_a[idx], &floors[qi], &kept_floors[qi]);
                        }
                    }
                }
            }
        }
        while (j < hi) : (j += 1) {
            const r: u32 = if (self.candidates) |cand| cand[j] else @intCast(j);
            const f = factors[r];
            const row_ptr = codes[r * K ..][0..K];
            for (0..nq) |qi| {
                const q = &queries[qi];
                const p = dot1K32(row_ptr, q);
                const mid = @as(f32, @floatFromInt(p)) * (q.step * f.gain);
                const off = q.reach * @as(f32, @floatCast(f.head_slack)) + q.tail * @as(f32, @floatCast(f.tail_norm)) + q.margin;
                const lo_b = mid - off;
                const hi_b = mid + off;
                if (hi_b >= floors[qi] or lo_b > kept_floors[qi]) {
                    admitCold(&slot_states[qi], &gfloors[qi], &unfits[qi], r, lo_b, hi_b, &floors[qi], &kept_floors[qi]);
                }
            }
        }
    }
};

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

fn serialRun(ctx: *anyopaque, work: pool.Work, parts: usize) void {
    for (0..parts) |p| work(ctx, p, 0);
}

test "subspace builds on structured embeddings and bounds are 100% exact" {
    const a = std.testing.allocator;
    const n: usize = 4500;
    const dim: usize = 128;

    var prng = std.Random.DefaultPrng.init(0x12345678);
    const rng = prng.random();

    // Structured rank-24 embeddings + small noise (mirrors real text embeddings).
    const basis_true = try a.alloc(f32, 24 * dim);
    defer a.free(basis_true);
    for (basis_true) |*x| x.* = rng.floatNorm(f32);

    const storage = try a.alloc(f32, n * dim);
    defer a.free(storage);
    const vecs = try a.alloc([*]align(1) const f32, n);
    defer a.free(vecs);
    const invs = try a.alloc(f32, n);
    defer a.free(invs);
    const cf = try a.alloc(coarse.Factor, n);
    defer a.free(cf);

    for (0..n) |i| {
        const dst = storage[i * dim ..][0..dim];
        @memset(dst, 0);
        for (0..24) |c| {
            const w = rng.floatNorm(f32) / @as(f32, @floatFromInt(c + 1));
            for (0..dim) |d| dst[d] += w * basis_true[c * dim + d];
        }
        for (0..dim) |d| dst[d] += 0.05 * rng.floatNorm(f32);
        var sq: f64 = 0;
        for (dst) |x| sq += @as(f64, x) * @as(f64, x);
        invs[i] = @floatCast(1.0 / @sqrt(sq));
        vecs[i] = dst.ptr;
        cf[i] = .{ .gain = 1, .slack = 0 };
    }
    // Mark a few deleted and one unfit (NaN) row.
    cf[7] = .gone;
    storage[13 * dim] = std.math.nan(f32);

    var sub = try Index.build(a, vecs, invs, cf, dim, n, serialRun);
    defer sub.clear(a);
    try std.testing.expect(sub.attempted);
    try std.testing.expect(sub.ready);
    try std.testing.expect(sub.orth_err < 1e-4);

    // Check 100% strict mathematical bound containment across 10 structured queries.
    const q_buf = try a.alloc(f32, dim);
    defer a.free(q_buf);
    for (0..10) |qi| {
        @memset(q_buf, 0);
        for (0..24) |c| {
            const w = rng.floatNorm(f32) / @as(f32, @floatFromInt(c + 1));
            for (0..dim) |d| q_buf[d] += w * basis_true[c * dim + d];
        }
        for (0..dim) |d| q_buf[d] += 0.05 * rng.floatNorm(f32);
        if (qi == 9) q_buf[0] += 5.0; // outlier coordinate test

        const pq = sub.prepare(q_buf) orelse continue;
        for (0..n) |r| {
            if (r == 7 or r == 13) continue;
            var exact_dot: f32 = 0;
            const rv = vecs[r][0..dim];
            for (0..dim) |d| exact_dot += q_buf[d] * rv[d];
            const exact = exact_dot * invs[r];
            const f = sub.factors.items[r];
            const p = dot1K32(sub.codes.items[r * K ..][0..K], &pq);
            const mid = @as(f32, @floatFromInt(p)) * (pq.step * f.gain);
            const off = pq.reach * @as(f32, @floatCast(f.head_slack)) + pq.tail * @as(f32, @floatCast(f.tail_norm)) + pq.margin;
            try std.testing.expect(mid - off <= exact);
            try std.testing.expect(exact <= mid + off);
        }

        // Verify Search shortlist returns null when unfit row 13 is in range,
        // and narrows massively when filtered to valid rows (excluding row 13).
        var search_arena = std.heap.ArenaAllocator.init(a);
        defer search_arena.deinit();
        const sa = search_arena.allocator();

        var search_unfit = try Search.init(sa, &sub, null, n, 10, 1);
        defer search_unfit.deinit();
        const qs = [_]Query{pq};
        search_unfit.run(&qs);
        try std.testing.expect((try search_unfit.shortlist(sa, 0)) == null);

        var valid_rows = try sa.alloc(u32, n - 1);
        var vw: usize = 0;
        for (0..n) |r| {
            if (r == 13) continue;
            valid_rows[vw] = @intCast(r);
            vw += 1;
        }
        var search = try Search.init(sa, &sub, valid_rows, vw, 10, 1);
        defer search.deinit();
        search.run(&qs);
        const list = (try search.shortlist(sa, 0)).?;
        try std.testing.expect(list.len < n / 4); // massive narrowing!
        for (list) |row_idx| try std.testing.expect(row_idx != 7);
    }
}

test "subspace adaptive gate disables cleanly (0 bytes) on isotropic Gaussian" {
    const a = std.testing.allocator;
    const n: usize = 4500;
    const dim: usize = 128;

    var prng = std.Random.DefaultPrng.init(0x98765432);
    const rng = prng.random();

    const storage = try a.alloc(f32, n * dim);
    defer a.free(storage);
    const vecs = try a.alloc([*]align(1) const f32, n);
    defer a.free(vecs);
    const invs = try a.alloc(f32, n);
    defer a.free(invs);
    const cf = try a.alloc(coarse.Factor, n);
    defer a.free(cf);

    for (0..n) |i| {
        const dst = storage[i * dim ..][0..dim];
        var sq: f64 = 0;
        for (dst) |*x| {
            x.* = rng.floatNorm(f32);
            sq += @as(f64, x.*) * @as(f64, x.*);
        }
        invs[i] = @floatCast(1.0 / @sqrt(sq));
        vecs[i] = dst.ptr;
        cf[i] = .{ .gain = 1, .slack = 0 };
    }

    var sub = try Index.build(a, vecs, invs, cf, dim, n, serialRun);
    defer sub.clear(a);
    try std.testing.expect(sub.attempted);
    try std.testing.expect(!sub.ready);
    try std.testing.expectEqual(@as(usize, 0), sub.memoryBytes());
}
