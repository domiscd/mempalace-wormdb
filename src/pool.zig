//! Helper threads, so one procedure call can use several cores.
//!
//! WormDB runs a procedure on its connection's thread and gives it no way to
//! fan work out, so the domain keeps a few helpers of its own. They serve one
//! job at a time: a caller that finds them busy does its work alone, on its
//! own thread, exactly as it would without this file.
//!
//! A job is a function called once per part. Parts are claimed one by one, so
//! fast and slow cores each take what they can finish.
//!
//! Work nobody is waiting for (`runInBackground`) lets go of the helpers when
//! a request arrives: the parts in hand are finished, the request takes
//! every helper, and the background work carries on where it stopped.

const std = @import("std");
const wormdb = @import("wormdb");

const Futex = wormdb.core.compat.Futex;
const Atomic = std.atomic.Value;

/// `slot` identifies the calling thread (0 = the job's own caller), for
/// per-thread scratch: always below `slots()`.
pub const Work = *const fn (ctx: *anyopaque, part: usize, slot: usize) void;

pub const MAX_THREADS = 16;

/// Threads a job may run on, the caller included. Set before the first job.
var wanted: usize = 0;
var spawned: usize = 0;
var busy: Atomic(bool) = .init(false);

// The job in flight. Written by its caller before `open` is raised and left
// alone until every helper has checked out.
var job_work: Work = undefined;
var job_ctx: *anyopaque = undefined;
var job_parts: usize = 0;
/// Slots the job may use. A helper spawned before `configure` lowered the
/// count has a slot at or above this and sits the job out.
var job_slots: usize = 0;
var next_part: Atomic(usize) = .init(0);
var open: Atomic(bool) = .init(false);
var inside: Atomic(u32) = .init(0);
var wake: Atomic(u32) = .init(0);
var done: Atomic(u32) = .init(0);

/// The job in flight is background work, which lets go when someone waits.
var yielding: Atomic(bool) = .init(false);
/// The part from which background work may let go: it finishes a few parts
/// each time it has the helpers, however many callers are waiting.
var yield_from: usize = 0;
/// Callers waiting for background work to let go.
var urgent: Atomic(u32) = .init(0);
/// Counts every time the helpers are let go; who waits for them sleeps on it.
var turn: Atomic(u32) = .init(0);

/// The longest a caller waits for background work to let go before doing its
/// job alone: several parts' worth.
const GIVE_WAY_NS: i128 = 4_000_000;
/// The longest background work stands aside for waiting callers before it
/// competes for the helpers like anyone else.
const STAND_ASIDE_NS: i128 = 2_000_000;

/// Fix the number of threads a job may use (1 = never fan out). Without a
/// call the default is the machine's cores, capped at 8: an exact scan is
/// bound by memory bandwidth long before it runs out of cores. Takes effect
/// with the next job; not to be called while one runs.
pub fn configure(threads: usize) void {
    wanted = std.math.clamp(threads, 1, MAX_THREADS);
}

pub fn slots() usize {
    if (wanted == 0) configure(@min(8, std.Thread.getCpuCount() catch 1));
    return wanted;
}

/// Call `work(ctx, part, slot)` for every part below `parts`; returns when all
/// of them are done.
pub fn run(ctx: *anyopaque, work: Work, parts: usize) void {
    if (parts < 2 or slots() < 2 or !(take() or waitForBackground())) {
        for (0..parts) |part| work(ctx, part, 0);
        return;
    }
    defer release();
    _ = fanOut(ctx, work, 0, parts);
}

/// `run` for work nobody is waiting for: the same parts, on the same helpers,
/// but any `run` that arrives meanwhile goes first.
pub fn runInBackground(ctx: *anyopaque, work: Work, parts: usize) void {
    if (parts < 2 or slots() < 2) {
        for (0..parts) |part| work(ctx, part, 0);
        return;
    }
    var begin: usize = 0;
    while (begin < parts) {
        const aside_until = wormdb.core.compat.nowNs() + STAND_ASIDE_NS;
        while (true) {
            const seen = turn.load(.seq_cst);
            const waited = wormdb.core.compat.nowNs() >= aside_until;
            if ((waited or urgent.load(.seq_cst) == 0) and take()) break;
            Futex.timedWait(&turn, seen, 200_000);
        }
        yield_from = begin + slots() * 2;
        yielding.store(true, .seq_cst);
        begin = fanOut(ctx, work, begin, parts);
        yielding.store(false, .seq_cst);
        release();
    }
}

fn take() bool {
    return busy.cmpxchgStrong(false, true, .acquire, .monotonic) == null;
}

fn release() void {
    busy.store(false, .release);
    _ = turn.fetchAdd(1, .seq_cst);
    Futex.wake(&turn, std.math.maxInt(u32));
}

/// The helpers are busy. If it is with background work, wait for it to let go
/// and take them; false when they are busy with a job like the caller's own,
/// or when the wait was not worth it.
fn waitForBackground() bool {
    if (!yielding.load(.seq_cst)) return false;
    _ = urgent.fetchAdd(1, .seq_cst);
    defer _ = urgent.fetchSub(1, .seq_cst);
    const give_up = wormdb.core.compat.nowNs() + GIVE_WAY_NS;
    while (true) {
        const seen = turn.load(.seq_cst);
        if (take()) return true;
        if (wormdb.core.compat.nowNs() >= give_up) return false;
        Futex.timedWait(&turn, seen, 200_000);
    }
}

/// Parts `begin` to `end` on every thread; the caller holds the helpers.
/// Returns the first part not done: `end`, unless the job let go early.
fn fanOut(ctx: *anyopaque, work: Work, begin: usize, end: usize) usize {
    while (spawned + 1 < wanted) {
        const thread = std.Thread.spawn(wormdb.core.compat.thread_start, helper, .{spawned + 1}) catch break;
        thread.detach();
        spawned += 1;
    }

    job_work = work;
    job_ctx = ctx;
    job_parts = end;
    job_slots = wanted;
    next_part.store(begin, .seq_cst);
    open.store(true, .seq_cst);
    _ = wake.fetchAdd(1, .seq_cst);
    // Every helper: which ones a wake reaches is not ours to choose, and the
    // ones without a part to take go straight back to sleep.
    Futex.wake(&wake, @intCast(spawned));

    drain(0);

    // Every part is claimed. Close the job, then wait for the helpers still
    // finishing one. A helper counts itself in before it looks at `open`, and
    // this side lowers `open` before it reads the count: one of the two sees
    // the other, so no helper touches the job after this returns.
    open.store(false, .seq_cst);
    while (true) {
        const seen = done.load(.seq_cst);
        if (inside.load(.seq_cst) == 0) break;
        Futex.timedWait(&done, seen, 1_000_000);
    }
    return @min(next_part.load(.seq_cst), end);
}

fn drain(slot: usize) void {
    while (true) {
        // Background work stops taking parts while a caller waits for the helpers.
        if (yielding.load(.monotonic) and urgent.load(.monotonic) != 0 and
            next_part.load(.monotonic) >= yield_from) return;
        const part = next_part.fetchAdd(1, .seq_cst);
        if (part >= job_parts) return;
        job_work(job_ctx, part, slot);
    }
}

fn helper(slot: usize) void {
    var seen: u32 = 0;
    while (true) {
        const now = wake.load(.seq_cst);
        if (now == seen) {
            Futex.timedWait(&wake, seen, 1_000_000_000);
            continue;
        }
        seen = now;
        _ = inside.fetchAdd(1, .seq_cst);
        if (open.load(.seq_cst) and slot < job_slots) drain(slot);
        _ = inside.fetchSub(1, .seq_cst);
        _ = done.fetchAdd(1, .seq_cst);
        Futex.wake(&done, 1);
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
