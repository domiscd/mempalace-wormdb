//! Composition root: the WormDB engine + the MemPalace domain, served over
//! WormWire (TCP). Derived from WormDB's own src/main.zig, minus clustering and
//! the gateways.
//!
//! Local-first by construction: it binds 127.0.0.1 unless --bind says otherwise,
//! and a loopback listener runs without SCT auth (the same trust boundary as a
//! file in the user's home directory). A non-loopback bind keeps the engine's
//! fail-closed auth.
//!
//! One server per data directory: the engine has no data-dir lock of its own,
//! and two processes appending to one WAL would corrupt it, so this binary
//! holds an exclusive lock on <data>/LOCK for as long as it runs. A second
//! server exits with status 3 when the one that holds the lock announces
//! itself, and waits for the lock when it does not: that one is coming up, or
//! on its way out (`mp_retire`).
//!
//! Whoever starts it does not have to poll the port. The moment the listener
//! is bound the server prints `ready <port>` on stdout and writes
//! <data>/endpoint.json, so `--port 0` (let the system choose) is the normal
//! way to start it. endpoint.json belongs to whoever holds the lock: it is
//! there while a server can be reached and gone when that server leaves. A
//! server that is killed leaves it behind, which is why it also names the
//! server's process: a client can see that the process is gone without asking
//! a port nobody listens on, and the next server removes the file.

const std = @import("std");
const builtin = @import("builtin");
const wormdb = @import("wormdb");
const mempalace = @import("mempalace_domain");

const dom = wormdb.procedures.domain;
const registry = wormdb.procedures.registry;
const Store = wormdb.storage.Store;
const EventBus = wormdb.event.EventBus;
const Server = wormdb.server.Server;
const NamespaceRegistry = wormdb.vector.NamespaceRegistry;

const DOMAINS = .{mempalace.manifest};

comptime {
    dom.validate(DOMAINS, registry.builtin_names);
}

const Args = struct {
    /// 0 lets the system choose; the port in use is announced either way.
    port: u16 = 6399,
    bind: []const u8 = "127.0.0.1",
    data: []const u8 = "./data",
    no_sync: bool = false,
    /// A log size at which the running server folds its WAL into the snapshot,
    /// whatever the snapshot's size. 0 leaves it to the domain's rule
    /// (`fold_while_running`), which goes by the size of the snapshot.
    wal_max_mb: usize = 0,
    /// Threads one large vector scan may use; 0 keeps the domain's default.
    scan_threads: usize = 0,
};

fn parseArgs(args: []const []const u8) !Args {
    var out = Args{};
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--no-sync")) {
            out.no_sync = true;
            continue;
        }
        if (i + 1 >= args.len) return error.InvalidArgs;
        i += 1;
        if (std.mem.eql(u8, a, "--port")) {
            out.port = try std.fmt.parseInt(u16, args[i], 10);
        } else if (std.mem.eql(u8, a, "--bind")) {
            out.bind = args[i];
        } else if (std.mem.eql(u8, a, "--data")) {
            out.data = args[i];
        } else if (std.mem.eql(u8, a, "--wal-max-mb")) {
            out.wal_max_mb = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--scan-threads")) {
            out.scan_threads = try std.fmt.parseInt(usize, args[i], 10);
        } else {
            std.log.err("unknown argument: {s}", .{a});
            return error.InvalidArgs;
        }
    }
    return out;
}

/// Where `announce` publishes the port; set once in `main`.
var endpoint_dir: []const u8 = "";

/// The listener is bound: tell the process that started this one (stdout), then
/// every other process that wants this data directory (endpoint.json). Neither
/// is needed to serve, so a failure here is only logged.
fn announce(_: ?*anyopaque, port: u16) void {
    const compat = wormdb.core.compat;
    var line_buf: [32]u8 = undefined;
    const line = std.fmt.bufPrint(&line_buf, "ready {d}\n", .{port}) catch unreachable;
    compat.File.writeAll(compat.File.stdout(), line) catch {};

    var path_buf: [2][std.fs.max_path_bytes]u8 = undefined;
    const final = std.fmt.bufPrint(&path_buf[0], "{s}/endpoint.json", .{endpoint_dir}) catch return;
    const temp = std.fmt.bufPrint(&path_buf[1], "{s}/endpoint.json.tmp", .{endpoint_dir}) catch return;
    var body_buf: [64]u8 = undefined;
    const body = std.fmt.bufPrint(&body_buf, "{{\"port\": {d}, \"pid\": {d}}}\n", .{ port, processId() }) catch unreachable;
    publish(temp, final, body) catch |e| std.log.warn("could not publish {s}: {s}", .{ final, @errorName(e) });
}

/// This process's id as the system knows it, or 0 where there is no way to ask.
fn processId() u64 {
    return switch (builtin.os.tag) {
        .windows => std.os.windows.GetCurrentProcessId(),
        .linux => @intCast(std.os.linux.getpid()),
        else => if (builtin.link_libc) @intCast(std.c.getpid()) else 0,
    };
}

/// The server is leaving (`mp_retire`): nobody new should be sent to it.
fn withdraw() void {
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = std.fmt.bufPrint(&path_buf, "{s}/endpoint.json", .{endpoint_dir}) catch return;
    wormdb.core.compat.Dir.deleteFile(wormdb.core.compat.cwd(), path) catch {};
}

/// How long a second server waits for one that does not announce itself.
const LOCK_WAIT_NS: i128 = 60 * std.time.ns_per_s;

/// The lock on the data directory. Exits with status 3 if another server has
/// it and can be reached, or still has it after `LOCK_WAIT_NS`.
fn lockDataDir(io: std.Io, lock_path: []const u8, endpoint_path: []const u8, data: []const u8) !std.Io.File {
    const compat = wormdb.core.compat;
    const started = compat.nowNs();
    var never: std.atomic.Value(u32) = .init(0);
    while (true) {
        return std.Io.Dir.cwd().createFile(io, lock_path, .{
            .truncate = false,
            .lock = .exclusive,
            .lock_nonblocking = true,
        }) catch |e| switch (e) {
            error.WouldBlock => {
                const announced = if (std.Io.Dir.cwd().access(io, endpoint_path, .{})) |_| true else |_| false;
                if (announced or compat.nowNs() - started > LOCK_WAIT_NS) {
                    std.log.err("data directory {s} is already served by another process", .{data});
                    std.process.exit(3);
                }
                // Coming up or on its way out: either way it will not be long.
                compat.Futex.timedWait(&never, 0, 1_000_000);
                continue;
            },
            else => return e,
        };
    }
}

fn publish(temp: []const u8, final: []const u8, body: []const u8) !void {
    const compat = wormdb.core.compat;
    const file = try compat.Dir.createFile(compat.cwd(), temp, .{ .truncate = true });
    {
        defer compat.File.close(file);
        try compat.File.writeAll(file, body);
    }
    if (comptime builtin.os.tag == .windows) {
        // MoveFileExW closes its kernel handle before returning, avoiding the
        // brief GENERIC_WRITE sharing-violation window in Zig's dirRenameWindows.
        const MoveFileExW = @extern(
            *const fn ([*:0]const u16, [*:0]const u16, u32) callconv(.winapi) c_int,
            .{ .name = "MoveFileExW", .library_name = "kernel32" },
        );
        const MOVEFILE_REPLACE_EXISTING: u32 = 0x1;
        var old_w: [std.fs.max_path_bytes + 1]u16 = undefined;
        var new_w: [std.fs.max_path_bytes + 1]u16 = undefined;
        const old_len = try std.unicode.utf8ToUtf16Le(&old_w, temp);
        old_w[old_len] = 0;
        const new_len = try std.unicode.utf8ToUtf16Le(&new_w, final);
        new_w[new_len] = 0;
        if (MoveFileExW(@ptrCast(&old_w), @ptrCast(&new_w), MOVEFILE_REPLACE_EXISTING) != 0) return;
    }
    try compat.Dir.rename(compat.cwd(), temp, final);
}

fn isLoopback(addr: []const u8) bool {
    return std.mem.startsWith(u8, addr, "127.") or std.mem.eql(u8, addr, "::1");
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const started = wormdb.core.compat.nowNs();
    const args = try parseArgs(try init.minimal.args.toSlice(init.arena.allocator()));

    const io = std.Io.Threaded.global_single_threaded.io();
    try std.Io.Dir.cwd().createDirPath(io, args.data);

    // Replication shares the client port; keep it closed (no cluster here).
    var org_trust = try wormdb.cluster.OrgTrust.fromConfig(allocator, .{});
    org_trust.enforce = true;

    const lock_path = try std.fmt.allocPrint(allocator, "{s}/LOCK", .{args.data});
    defer allocator.free(lock_path);
    const endpoint_path = try std.fmt.allocPrint(allocator, "{s}/endpoint.json", .{args.data});
    defer allocator.free(endpoint_path);
    const lock_file = try lockDataDir(io, lock_path, endpoint_path, args.data);
    defer lock_file.close(io);
    const locked = wormdb.core.compat.nowNs();
    // Left by a server that was killed: nobody listens where it points.
    std.Io.Dir.cwd().deleteFile(io, endpoint_path) catch {};

    const wal_path = try std.fmt.allocPrint(allocator, "{s}/wormdb.wal", .{args.data});
    defer allocator.free(wal_path);
    const snapshot_path = try std.fmt.allocPrint(allocator, "{s}/wormdb.snapshot", .{args.data});
    defer allocator.free(snapshot_path);

    var vector_registry = NamespaceRegistry.init(allocator, .{});
    defer vector_registry.deinit();

    var store = try Store.initWithRegistry(allocator, .{
        .wal_path = wal_path,
        .snapshot_path = snapshot_path,
        .sync_writes = !args.no_sync,
        // When the log is folded is the domain's decision (`foldIfLong`): the
        // engine's own limit does nothing while writes are synced, and
        // without sync it stops every writer for the length of a snapshot.
        // An engine that cannot checkpoint behind its WAL writer keeps it.
        .max_wal_size = if (mempalace.can_checkpoint and mempalace.durable_ack)
            0
        else
            (if (args.wal_max_mb != 0) args.wal_max_mb else 256) << 20,
        .persistence = .full,
    }, &vector_registry);
    defer store.deinit();
    // A fold a write started reads the store: let it finish first.
    defer mempalace.waitForFold();
    defer mempalace.waitForEvacuation();
    if (args.wal_max_mb != 0) mempalace.fold_while_running = .fixed(@as(u64, args.wal_max_mb) << 20);
    const store_ms = @as(f64, @floatFromInt(wormdb.core.compat.nowNs() - locked)) / 1e6;
    const waited_ms = @as(f64, @floatFromInt(locked - started)) / 1e6;
    try store.startBackgroundTasks();

    mempalace.instance_label = args.data;
    mempalace.on_retire = withdraw;
    endpoint_dir = args.data;
    if (args.scan_threads != 0) mempalace.pool.configure(args.scan_threads);
    registry.registerDomains(comptime dom.collectProcedures(DOMAINS));

    var event_bus = EventBus.init(allocator);
    defer event_bus.deinit();
    var metrics = wormdb.server.ServerMetrics.init();

    const loopback = isLoopback(args.bind);
    if (!loopback) std.log.warn("binding {s}: not loopback, SCT auth is enforced and no keys are configured", .{args.bind});

    var server = Server.init(allocator, &store, &event_bus, .{
        .bind_address = args.bind,
        .port = args.port,
        .vector_registry = &vector_registry,
        .org_trust = &org_trust,
        .metrics = &metrics,
        .auth_enforce = !loopback,
        .on_listening = announce,
    });

    if (waited_ms >= 1) std.log.info("mempalace-wormdb: waited {d:.1} ms for the server before this one to leave", .{waited_ms});
    std.log.info("mempalace-wormdb: store {s} opened in {d:.1} ms", .{ args.data, store_ms });
    try server.run();
}
