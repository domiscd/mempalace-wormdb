//! Shallow merge of two JSON objects, the way `dict.update` merges metadata:
//! a key of the patch replaces the stored value or is added at the end.
//!
//! Works on the text. A stored value the patch does not name is copied byte
//! for byte, so an update cannot reformat a number or re-escape a string it
//! was never asked to touch.

const std = @import("std");

pub const Error = error{ BadMetadata, OutOfMemory };

const Member = struct {
    /// The key as written, quotes included.
    key: []const u8,
    value: []const u8,
};

fn skipSpace(text: []const u8, at: usize) usize {
    var i = at;
    while (i < text.len) : (i += 1) switch (text[i]) {
        ' ', '\t', '\n', '\r' => {},
        else => break,
    };
    return i;
}

/// End of the string that opens at `at`.
fn stringEnd(text: []const u8, at: usize) Error!usize {
    if (at >= text.len or text[at] != '"') return error.BadMetadata;
    var i = at + 1;
    while (i < text.len) : (i += 1) switch (text[i]) {
        '\\' => i += 1,
        '"' => return i + 1,
        else => {},
    };
    return error.BadMetadata;
}

/// End of the value that starts at `at`. Checks nesting, not grammar: the
/// merged object is parsed in full before it is stored.
fn valueEnd(text: []const u8, at: usize) Error!usize {
    if (at >= text.len) return error.BadMetadata;
    switch (text[at]) {
        '"' => return stringEnd(text, at),
        '{', '[' => {
            var depth: usize = 0;
            var i = at;
            while (i < text.len) switch (text[i]) {
                '"' => i = try stringEnd(text, i),
                '{', '[' => {
                    depth += 1;
                    i += 1;
                },
                '}', ']' => {
                    depth -= 1;
                    i += 1;
                    if (depth == 0) return i;
                },
                else => i += 1,
            };
            return error.BadMetadata;
        },
        else => {
            var i = at;
            while (i < text.len) : (i += 1) switch (text[i]) {
                ',', '}', ']', ' ', '\t', '\n', '\r' => break,
                else => {},
            };
            if (i == at) return error.BadMetadata;
            return i;
        },
    }
}

/// The top-level members of a JSON object, in order. Empty text and `null`
/// read as an empty object.
fn members(a: std.mem.Allocator, text: []const u8, out: *std.ArrayListUnmanaged(Member)) Error!void {
    var i = skipSpace(text, 0);
    if (i == text.len) return;
    if (std.mem.eql(u8, std.mem.trim(u8, text, " \t\r\n"), "null")) return;
    if (text[i] != '{') return error.BadMetadata;
    i = skipSpace(text, i + 1);
    if (i < text.len and text[i] == '}') {
        if (skipSpace(text, i + 1) != text.len) return error.BadMetadata;
        return;
    }
    while (true) {
        const key_end = try stringEnd(text, i);
        const key = text[i..key_end];
        i = skipSpace(text, key_end);
        if (i >= text.len or text[i] != ':') return error.BadMetadata;
        i = skipSpace(text, i + 1);
        const value_end = try valueEnd(text, i);
        try out.append(a, .{ .key = key, .value = text[i..value_end] });
        i = skipSpace(text, value_end);
        if (i >= text.len) return error.BadMetadata;
        if (text[i] == '}') break;
        if (text[i] != ',') return error.BadMetadata;
        i = skipSpace(text, i + 1);
    }
    if (skipSpace(text, i + 1) != text.len) return error.BadMetadata;
}

/// Whether two keys, as written, name the same key. Only keys with an escape
/// in them need decoding.
fn sameKey(a: std.mem.Allocator, x: []const u8, y: []const u8) Error!bool {
    if (std.mem.eql(u8, x, y)) return true;
    if (std.mem.indexOfScalar(u8, x, '\\') == null and std.mem.indexOfScalar(u8, y, '\\') == null) return false;
    const dx = std.json.parseFromSliceLeaky([]const u8, a, x, .{}) catch return error.BadMetadata;
    const dy = std.json.parseFromSliceLeaky([]const u8, a, y, .{}) catch return error.BadMetadata;
    return std.mem.eql(u8, dx, dy);
}

fn put(a: std.mem.Allocator, list: *std.ArrayListUnmanaged(Member), m: Member) Error!void {
    for (list.items) |*have| {
        if (try sameKey(a, have.key, m.key)) {
            have.value = m.value;
            return;
        }
    }
    try list.append(a, m);
}

/// `base` with every member of `patch` applied. Returns `base` itself when
/// the patch changes nothing. Scratch memory and the result come from `a`.
pub fn merge(a: std.mem.Allocator, base: []const u8, patch: []const u8) Error![]const u8 {
    var patch_members: std.ArrayListUnmanaged(Member) = .empty;
    try members(a, patch, &patch_members);
    if (patch_members.items.len == 0) return base;

    var raw: std.ArrayListUnmanaged(Member) = .empty;
    try members(a, base, &raw);
    // A key written twice keeps its first place and its last value, as it
    // does when a JSON parser reads it into a dictionary.
    var merged: std.ArrayListUnmanaged(Member) = .empty;
    try merged.ensureTotalCapacity(a, raw.items.len + patch_members.items.len);
    for (raw.items) |m| try put(a, &merged, m);
    for (patch_members.items) |m| try put(a, &merged, m);

    var size: usize = 2;
    for (merged.items) |m| size += m.key.len + 1 + m.value.len + 1;
    var out: std.ArrayListUnmanaged(u8) = .empty;
    try out.ensureTotalCapacity(a, size);
    out.appendAssumeCapacity('{');
    for (merged.items, 0..) |m, n| {
        if (n > 0) out.appendAssumeCapacity(',');
        out.appendSliceAssumeCapacity(m.key);
        out.appendAssumeCapacity(':');
        out.appendSliceAssumeCapacity(m.value);
    }
    out.appendAssumeCapacity('}');
    return out.items;
}

const testing = std.testing;

fn expectMerge(expected: []const u8, base: []const u8, patch: []const u8) !void {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    try testing.expectEqualStrings(expected, try merge(arena.allocator(), base, patch));
}

test "a patch replaces in place and appends what is new" {
    try expectMerge("{\"wing\":\"b\",\"n\":1,\"room\":\"x\"}", "{\"wing\":\"a\",\"n\":1}", "{\"room\":\"x\",\"wing\":\"b\"}");
    try expectMerge("{\"a\":null}", "{\"a\":[1,{\"b\":\"}\"}]}", "{\"a\":null}");
    try expectMerge("{\"a\":1}", "", "{\"a\":1}");
    try expectMerge("{\"a\":1}", "{}", " { \"a\" : 1 } ");
    try expectMerge("{\"a\":1}", "null", "{\"a\":1}");
}

test "what the patch does not name is kept byte for byte" {
    const base = "{\"f\": 1.50, \"s\":\"a\\u00e9\\\"}\", \"nested\": {\"k\": [1, 2,  3]}}";
    try expectMerge(base, base, "{}");
    try expectMerge(base, base, "");
    try expectMerge("{\"f\":1.50,\"s\":\"a\\u00e9\\\"}\",\"nested\":{\"k\": [1, 2,  3]},\"x\":true}", base, "{\"x\":true}");
}

test "keys match by what they say, and a repeated key keeps its last value" {
    try expectMerge("{\"ab\":2}", "{\"ab\":1}", "{\"a\\u0062\":2}");
    try expectMerge("{\"a\":3,\"b\":2}", "{\"a\":1,\"b\":2,\"a\":9}", "{\"a\":3}");
}

test "text that is not an object is refused" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_][]const u8{ "[1]", "{\"a\":1", "{\"a\" 1}", "{\"a\":1} x", "{a:1}", "{\"a\":}", "7" }) |bad| {
        try testing.expectError(error.BadMetadata, merge(a, "{\"k\":1}", bad));
        try testing.expectError(error.BadMetadata, merge(a, bad, "{\"k\":1}"));
    }
}
