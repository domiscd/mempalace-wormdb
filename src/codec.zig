//! Little-endian packing for the domain's batch arguments and replies.
//!
//! WormWire EXEC arguments are length-prefixed bytes, so one argument can carry
//! a whole batch: ids, metadata JSON, verbatim documents and raw f32 vectors,
//! with no text escaping and no per-record round trip.

const std = @import("std");
const builtin = @import("builtin");

comptime {
    // Vectors travel and are stored as raw little-endian f32.
    std.debug.assert(builtin.cpu.arch.endian() == .little);
}

pub const DecodeError = error{Truncated};

pub const Reader = struct {
    buf: []const u8,
    pos: usize = 0,

    pub fn init(buf: []const u8) Reader {
        return .{ .buf = buf };
    }

    pub fn done(self: *const Reader) bool {
        return self.pos == self.buf.len;
    }

    pub fn take(self: *Reader, n: usize) DecodeError![]const u8 {
        if (n > self.buf.len - self.pos) return error.Truncated;
        const out = self.buf[self.pos..][0..n];
        self.pos += n;
        return out;
    }

    pub fn int(self: *Reader, comptime T: type) DecodeError!T {
        const bytes = try self.take(@sizeOf(T));
        return std.mem.readInt(T, bytes[0..@sizeOf(T)], .little);
    }

    pub fn blob(self: *Reader) DecodeError![]const u8 {
        const n = try self.int(u32);
        return self.take(n);
    }

    pub fn floats(self: *Reader, n: usize) DecodeError![]align(1) const f32 {
        const bytes = try self.take(n * @sizeOf(f32));
        return std.mem.bytesAsSlice(f32, bytes);
    }
};

pub const Writer = struct {
    list: std.ArrayListUnmanaged(u8) = .empty,
    alloc: std.mem.Allocator,

    pub fn init(alloc: std.mem.Allocator) Writer {
        return .{ .alloc = alloc };
    }

    pub fn len(self: *const Writer) usize {
        return self.list.items.len;
    }

    pub fn bytes(self: *Writer, data: []const u8) !void {
        try self.list.appendSlice(self.alloc, data);
    }

    pub fn int(self: *Writer, comptime T: type, v: T) !void {
        var buf: [@sizeOf(T)]u8 = undefined;
        std.mem.writeInt(T, &buf, v, .little);
        try self.list.appendSlice(self.alloc, &buf);
    }

    pub fn patchInt(self: *Writer, comptime T: type, at: usize, v: T) void {
        std.mem.writeInt(T, self.list.items[at..][0..@sizeOf(T)], v, .little);
    }

    pub fn blob(self: *Writer, data: []const u8) !void {
        try self.int(u32, @intCast(data.len));
        try self.list.appendSlice(self.alloc, data);
    }

    pub fn float(self: *Writer, v: f32) !void {
        try self.int(u32, @bitCast(v));
    }

    pub fn floats(self: *Writer, v: []align(1) const f32) !void {
        try self.list.appendSlice(self.alloc, std.mem.sliceAsBytes(v));
    }

    pub fn slice(self: *Writer) []const u8 {
        return self.list.items;
    }
};

test "round trip" {
    var w = Writer.init(std.testing.allocator);
    defer w.list.deinit(std.testing.allocator);
    try w.int(u32, 7);
    try w.blob("héllo\x00");
    try w.floats(&[_]f32{ 1.5, -2.0 });
    try w.int(u64, 1 << 40);

    var r = Reader.init(w.slice());
    try std.testing.expectEqual(@as(u32, 7), try r.int(u32));
    try std.testing.expectEqualStrings("héllo\x00", try r.blob());
    const v = try r.floats(2);
    try std.testing.expectEqual(@as(f32, -2.0), v[1]);
    try std.testing.expectEqual(@as(u64, 1 << 40), try r.int(u64));
    try std.testing.expect(r.done());
    try std.testing.expectError(error.Truncated, r.int(u32));
}
