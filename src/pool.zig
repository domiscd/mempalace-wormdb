//! Helper threads, so one or more concurrent procedure calls can share cores.
//!
//! WormDB runs a procedure on its connection's thread and gives it no way to
//! fan work out, so the domain keeps a pool of helper threads. Up to
//! `MAX_FG_JOBS` foreground requests can fan out concurrently, splitting the
//! helpers smoothly across active queries instead of serializing behind one
//! global busy flag.
//!
//! A job is a function called once per part. Parts are claimed one by one, so
//! fast and slow cores each take what they can finish.
//!
//! Work nobody is waiting for (`runInBackground`) runs in its own low-priority
//! slot: foreground requests start immediately without waiting, and helpers
//! always pick foreground work ahead of background work.

const std = @import("std");
const wormdb = @import("wormdb");

const Futex = wormdb.core.compat.Futex;
const Mutex = wormdb.core.compat.Mutex;
const Atomic = std.atomic.Value;

/// `slot` identifies the calling thread (0 = the job's own caller), for
/// per-thread scratch: always below `slots()`.
pub const Work = *const fn (ctx: *anyopaque, part: usize, slot: usize) void;

pub const MAX_THREADS = 16;
const MAX_FG_JOBS = 4;
const BG_JOB = MAX_FG_JOBS;
const TOTAL_JOBS = MAX_FG_JOBS + 1;
const FG_MASK: u32 = (@as(u32, 1) << MAX_FG_JOBS) - 1;
const BG_MASK: u32 = @as(u32, 1) << BG_JOB;

const Job = struct {
    busy: Atomic(bool) align(64) = .init(false),
    open: Atomic(bool) = .init(false),
    inside: Atomic(u32) = .init(0),
    done: Atomic(u32) = .init(0),
    next_part: Atomic(usize) = .init(0),
    work: Work = undefined,
    ctx: *anyopaque = undefined,
    parts: usize = 0,
    job_slots: usize = 0,
    is_bg: bool = false,
    yield_from: usize = 0,
};

var jobs: [TOTAL_JOBS]Job = @splat(.{});
var active_mask: Atomic(u32) = .init(0);

/// Threads a job may run on, the caller included.
var wanted: Atomic(usize) = .init(0);
var spawned: Atomic(usize) = .init(0);
var spawn_lock: Mutex = .{};
var wake: Atomic(u32) = .init(0);

/// Counts foreground/background releases so a waiting background job wakes promptly.
var bg_turn: Atomic(u32) = .init(0);

/// The longest background work stands aside while foreground jobs are active.
const STAND_ASIDE_NS: i128 = 2_000_000;

/// Fix the number of threads a job may use (1 = never fan out). Without a
/// call the default is the machine's cores, capped at 8: an exact scan is
/// bound by memory bandwidth long before it runs out of cores. Takes effect
/// with the next job; not to be called while one runs.
pub fn configure(threads: usize) void {
    wanted.store(std.math.clamp(threads, 1, MAX_THREADS), .release);
}

pub fn slots() usize {
    const w = wanted.load(.acquire);
    if (w != 0) return w;
    const def = std.math.clamp(@min(8, std.Thread.getCpuCount() catch 1), 1, MAX_THREADS);
    _ = wanted.cmpxchgStrong(0, def, .acq_rel, .acquire);
    return wanted.load(.acquire);
}

fn ensureHelpers(target_slots: usize) void {
    if (spawned.load(.acquire) + 1 >= target_slots) return;
    spawn_lock.lock();
    defer spawn_lock.unlock();
    while (spawned.load(.monotonic) + 1 < target_slots) {
        const next_slot = spawned.load(.monotonic) + 1;
        const thread = std.Thread.spawn(wormdb.core.compat.thread_start, helper, .{next_slot}) catch break;
        thread.detach();
        spawned.store(next_slot, .release);
    }
}

/// Call `work(ctx, part, slot)` for every part below `parts`; returns when all
/// of them are done.
pub fn run(ctx: *anyopaque, work: Work, parts: usize) void {
    const s = slots();
    if (parts < 2 or s < 2) {
        for (0..parts) |part| work(ctx, part, 0);
        return;
    }
    const job_idx = claimForeground() orelse {
        for (0..parts) |part| work(ctx, part, 0);
        return;
    };
    defer releaseJob(job_idx);
    _ = fanOut(job_idx, ctx, work, 0, parts, s, false, parts);
}

/// `run` for work nobody is waiting for: the same parts, on the same helpers,
/// but any foreground `run` starts immediately and helpers serve it first.
pub fn runInBackground(ctx: *anyopaque, work: Work, parts: usize) void {
    const s = slots();
    if (parts < 2 or s < 2) {
        for (0..parts) |part| work(ctx, part, 0);
        return;
    }
    var begin: usize = 0;
    while (begin < parts) {
        const aside_until = wormdb.core.compat.nowNs() + STAND_ASIDE_NS;
        while (true) {
            const seen = bg_turn.load(.seq_cst);
            const waited = wormdb.core.compat.nowNs() >= aside_until;
            const fg_active = (active_mask.load(.seq_cst) & FG_MASK) != 0;
            if ((waited or !fg_active) and jobs[BG_JOB].busy.cmpxchgStrong(false, true, .acquire, .monotonic) == null) break;
            Futex.timedWait(&bg_turn, seen, 200_000);
        }
        const yield_from = begin + s * 2;
        begin = fanOut(BG_JOB, ctx, work, begin, parts, s, true, yield_from);
        releaseJob(BG_JOB);
    }
}

fn claimForeground() ?usize {
    for (0..MAX_FG_JOBS) |j| {
        if (jobs[j].busy.cmpxchgStrong(false, true, .acquire, .monotonic) == null) return j;
    }
    return null;
}

fn releaseJob(job_idx: usize) void {
    jobs[job_idx].busy.store(false, .release);
    _ = bg_turn.fetchAdd(1, .seq_cst);
    Futex.wake(&bg_turn, std.math.maxInt(u32));
}

/// Parts `begin` to `end` on the caller and available helpers; the caller owns `jobs[job_idx]`.
/// Returns the first part not done: `end`, unless background work yielded early.
fn fanOut(
    job_idx: usize,
    ctx: *anyopaque,
    work: Work,
    begin: usize,
    end: usize,
    job_slots: usize,
    is_bg: bool,
    yield_from: usize,
) usize {
    ensureHelpers(job_slots);

    const job = &jobs[job_idx];
    const bit: u32 = @as(u32, 1) << @intCast(job_idx);
    job.work = work;
    job.ctx = ctx;
    job.parts = end;
    job.job_slots = job_slots;
    job.is_bg = is_bg;
    job.yield_from = yield_from;
    job.next_part.store(begin, .seq_cst);
    job.open.store(true, .seq_cst);
    _ = active_mask.fetchOr(bit, .seq_cst);
    _ = wake.fetchAdd(1, .seq_cst);
    const n_helpers = spawned.load(.acquire);
    if (n_helpers > 0) Futex.wake(&wake, @intCast(n_helpers));

    drainJob(job, 0);

    // Every part is claimed (or background yielded). Close the job, then wait
    // for any helpers still finishing a part.
    job.open.store(false, .seq_cst);
    const remaining = active_mask.fetchAnd(~bit, .seq_cst) & ~bit;
    if (remaining != 0) {
        // Another foreground or background job is still open: wake any helpers
        // that parked while this job was draining its final parts.
        _ = wake.fetchAdd(1, .seq_cst);
        if (n_helpers > 0) Futex.wake(&wake, @intCast(n_helpers));
    }
    while (true) {
        const seen = job.done.load(.seq_cst);
        if (job.inside.load(.seq_cst) == 0) break;
        Futex.timedWait(&job.done, seen, 1_000_000);
    }
    return @min(job.next_part.load(.seq_cst), end);
}

inline fn bgShouldYield(job: *const Job) bool {
    return job.is_bg and (active_mask.load(.monotonic) & FG_MASK) != 0 and
        job.next_part.load(.monotonic) >= job.yield_from;
}

fn drainJob(job: *Job, slot: usize) void {
    while (true) {
        if (bgShouldYield(job)) return;
        // For helpers working on a background job, drop out immediately if a foreground job arrives.
        if (slot != 0 and job.is_bg and (active_mask.load(.monotonic) & FG_MASK) != 0) return;
        const part = job.next_part.fetchAdd(1, .seq_cst);
        if (part >= job.parts) return;
        job.work(job.ctx, part, slot);
    }
}

fn pickJob(slot: usize) ?usize {
    const mask = active_mask.load(.seq_cst);
    if (mask == 0) return null;

    const fg = mask & FG_MASK;
    if (fg != 0) {
        // Spread helpers across concurrent foreground jobs by starting at `slot % MAX_FG_JOBS`.
        var k: usize = 0;
        while (k < MAX_FG_JOBS) : (k += 1) {
            const idx = (slot + k) & (MAX_FG_JOBS - 1);
            if ((fg & (@as(u32, 1) << @intCast(idx))) == 0) continue;
            const job = &jobs[idx];
            if (slot < job.job_slots and job.open.load(.seq_cst) and job.next_part.load(.monotonic) < job.parts) {
                return idx;
            }
        }
    }

    if ((mask & BG_MASK) != 0) {
        const job = &jobs[BG_JOB];
        if (slot < job.job_slots and job.open.load(.seq_cst) and !bgShouldYield(job) and job.next_part.load(.monotonic) < job.parts) {
            return BG_JOB;
        }
    }
    return null;
}

fn helper(slot: usize) void {
    while (true) {
        const seen = wake.load(.seq_cst);
        const job_idx = pickJob(slot) orelse {
            Futex.wait(&wake, seen);
            continue;
        };
        const job = &jobs[job_idx];
        _ = job.inside.fetchAdd(1, .seq_cst);
        if (job.open.load(.seq_cst) and slot < job.job_slots) {
            drainJob(job, slot);
        }
        if (job.inside.fetchSub(1, .seq_cst) == 1) {
            _ = job.done.fetchAdd(1, .seq_cst);
            Futex.wake(&job.done, 1);
        }
    }
}

test "every part runs exactly once, whoever takes it" {
    const Counter = struct {
        hits: [64]Atomic(u32) = @splat(.init(0)),
        bad_slot: Atomic(u32) = .init(0),

        fn work(raw: *anyopaque, part: usize, slot: usize) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            if (slot >= slots()) _ = self.bad_slot.fetchAdd(1, .monotonic);
            _ = self.hits[part].fetchAdd(1, .monotonic);
        }
    };
    // Shrinking after helpers exist must not let the extra ones in.
    for ([_]usize{ 6, 4, 2 }) |threads| {
        configure(threads);
        for (0..200) |round| {
            var counter = Counter{};
            const parts = 1 + round % 64;
            run(&counter, Counter.work, parts);
            for (counter.hits[0..parts]) |*hit| try std.testing.expectEqual(@as(u32, 1), hit.load(.monotonic));
            for (counter.hits[parts..]) |*hit| try std.testing.expectEqual(@as(u32, 0), hit.load(.monotonic));
            try std.testing.expectEqual(@as(u32, 0), counter.bad_slot.load(.monotonic));
        }
    }
}

test "background work and requests share the helpers without losing a part" {
    const Counter = struct {
        hits: [512]Atomic(u32) = @splat(.init(0)),
        bad_slot: Atomic(u32) = .init(0),
        spin: usize = 0,

        fn work(raw: *anyopaque, part: usize, slot: usize) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            if (slot >= slots()) _ = self.bad_slot.fetchAdd(1, .monotonic);
            var x: u64 = part;
            for (0..self.spin) |i| x = x *% 6364136223846793005 +% i;
            std.mem.doNotOptimizeAway(x);
            _ = self.hits[part].fetchAdd(1, .monotonic);
        }

        fn background(self: *@This()) void {
            runInBackground(self, work, self.hits.len);
        }

        fn check(self: *@This(), parts: usize) !void {
            for (self.hits[0..parts]) |*hit| try std.testing.expectEqual(@as(u32, 1), hit.load(.monotonic));
            for (self.hits[parts..]) |*hit| try std.testing.expectEqual(@as(u32, 0), hit.load(.monotonic));
            try std.testing.expectEqual(@as(u32, 0), self.bad_slot.load(.monotonic));
        }
    };
    configure(4);
    for (0..20) |_| {
        var slow = Counter{ .spin = 20_000 };
        const behind = try std.Thread.spawn(.{}, Counter.background, .{&slow});
        // Requests keep arriving while the background work runs.
        for (0..40) |round| {
            var quick = Counter{ .spin = 200 };
            const parts = 2 + round % 60;
            run(&quick, Counter.work, parts);
            try quick.check(parts);
        }
        behind.join();
        try slow.check(slow.hits.len);
    }
    // Background work alone, and two pieces of it at once.
    var first = Counter{};
    var second = Counter{};
    const other = try std.Thread.spawn(.{}, Counter.background, .{&second});
    first.background();
    other.join();
    try first.check(first.hits.len);
    try second.check(second.hits.len);
}
