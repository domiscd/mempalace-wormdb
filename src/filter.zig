//! Chroma-style `where` / `where_document` evaluation, inside the engine.
//!
//! The semantics are the ones MemPalace specifies in
//! mempalace/backends/_filters.py, which every backend must reproduce:
//!
//! - a bare {"key": value} is equality;
//! - a missing key reads as null, so $ne and $nin match rows without the key,
//!   and $eq / $in / range operators do not;
//! - booleans compare as 0 / 1, and 1 == 1.0;
//! - a range comparison between incomparable types is false, not an error;
//! - $and / $or take lists of clauses; an unknown operator is refused.
//!
//! Layout:
//! - Each metadata key has one contiguous `[]u32` column.
//! - Tagged column encoding:
//!   - `0`: row has no such key.
//!   - `(v << 1) | 1` (LSB = 1): inline signed 31-bit integer `v` in `[-2^30, 2^30 - 1]`.
//!     Avoids interning high-cardinality integers (like `chunk_index`) into the
//!     dictionary and preserves signed order for direct AVX2 range comparisons.
//!   - `id << 1` (LSB = 0, id > 0): dictionary value `values[id]`.
//! - Dictionary strings live end-to-end inside one contiguous `string_buf` (zero
//!   per-string heap allocations), indexed by a compact 5-byte/slot `u32` hash-set.

const std = @import("std");
const stamp = @import("stamp.zig");

pub const Error = error{ UnsupportedFilter, BadFilter, BadMetadata, OutOfMemory };

pub const Tag = enum(u8) { null_, boolean, int, float, str, other };

/// LSB tag for inline signed 31-bit integers in column cells.
pub const INLINE_BIT: u32 = 1;
pub const INLINE_MIN: i64 = -(1 << 30);
pub const INLINE_MAX: i64 = (1 << 30) - 1;

pub inline fn canInline(i: i64) bool {
    return i >= INLINE_MIN and i <= INLINE_MAX;
}

pub inline fn isInline(raw: u32) bool {
    return (raw & INLINE_BIT) != 0;
}

pub inline fn encodeInline(v: i32) u32 {
    return (@as(u32, @bitCast(v)) << 1) | INLINE_BIT;
}

pub inline fn decodeInline(raw: u32) i32 {
    return @as(i32, @bitCast(raw)) >> 1;
}

pub inline fn encodeDict(dict_id: u32) u32 {
    return dict_id << 1;
}

pub inline fn decodeDict(raw: u32) u32 {
    return raw >> 1;
}

/// One distinct dictionary metadata value of a collection (24 bytes).
pub const Val = struct {
    /// Exact integer value (boolean / int); for a string timestamp, microseconds since epoch.
    int: i64 = 0,
    /// Numeric view (boolean / int / float) or string slice inside `Meta.string_buf`.
    payload: extern union {
        num: f64,
        str: extern struct { off: u32, len: u32 },
    } = .{ .num = 0 },
    tag: Tag,
    /// For a string: what it says about time (stamp.zig), worked out once per
    /// distinct value so a newest-first read never parses.
    when: stamp.Kind = .none,

    pub inline fn num(self: *const Val) f64 {
        return self.payload.num;
    }
};

comptime {
    std.debug.assert(@sizeOf(Val) == 24);
}

/// (column, tagged raw value) of one metadata field of one row.
pub const Pair = struct { key: u32, val: u32 };

const NumKey = struct { tag: Tag, bits: u64 };

fn floatBits(x: f64) u64 {
    return @bitCast(if (x == 0) @as(f64, 0) else x); // -0.0 and 0.0 are one value
}

const StringIdxCtx = struct {
    meta: *const Meta,

    pub fn hash(self: @This(), dict_id: u32) u64 {
        return std.hash.Wyhash.hash(0, self.meta.strOf(&self.meta.values.items[dict_id]));
    }

    pub fn eql(self: @This(), a: u32, b: u32) bool {
        return std.mem.eql(u8, self.meta.strOf(&self.meta.values.items[a]), self.meta.strOf(&self.meta.values.items[b]));
    }
};

const StringSliceAdapter = struct {
    meta: *const Meta,

    pub fn hash(_: @This(), s: []const u8) u64 {
        return std.hash.Wyhash.hash(0, s);
    }

    pub fn eql(self: @This(), s: []const u8, dict_id: u32) bool {
        return std.mem.eql(u8, s, self.meta.strOf(&self.meta.values.items[dict_id]));
    }
};

/// 5-byte/slot string index hash-set (`u32` dict_id + 1B metadata), replacing
/// 25-byte/slot `StringHashMapUnmanaged(u32)`.
const StringIdSet = std.HashMapUnmanaged(u32, void, StringIdxCtx, 80);

/// A collection's metadata: key and value dictionaries plus one column per key.
pub const Meta = struct {
    key_ids: std.StringHashMapUnmanaged(u32) = .empty,
    key_names: std.ArrayList([]const u8) = .empty,
    columns: std.ArrayList(std.ArrayList(u32)) = .empty,
    /// True if any non-zero dictionary value (non-inline-int) has been stored in column `k`.
    col_has_dict: std.ArrayList(bool) = .empty,
    /// Dictionary id -> value. Id 0 is unused/missing.
    values: std.ArrayList(Val) = .empty,
    /// Contiguous backing storage for all distinct string values (zero per-string mallocs).
    string_buf: std.ArrayList(u8) = .empty,
    string_ids: StringIdSet = .empty,
    number_ids: std.AutoHashMapUnmanaged(NumKey, u32) = .empty,
    null_id: u32 = 0,
    other_id: u32 = 0,
    /// Length of every column.
    rows: usize = 0,
    string_bytes: usize = 0,

    pub fn deinit(self: *Meta, gpa: std.mem.Allocator) void {
        for (self.key_names.items) |name| gpa.free(name);
        for (self.columns.items) |*c| c.deinit(gpa);
        self.key_ids.deinit(gpa);
        self.key_names.deinit(gpa);
        self.columns.deinit(gpa);
        self.col_has_dict.deinit(gpa);
        self.values.deinit(gpa);
        self.string_buf.deinit(gpa);
        self.string_ids.deinit(gpa);
        self.number_ids.deinit(gpa);
        self.* = .{};
    }

    pub inline fn strOf(self: *const Meta, v: *const Val) []const u8 {
        return self.string_buf.items[v.payload.str.off..][0..v.payload.str.len];
    }

    pub fn lookupKey(self: *const Meta, name: []const u8) ?u32 {
        return self.key_ids.get(name);
    }

    /// Returns the tagged column cell (`encodeDict(dict_id)`) for string `s`, or null.
    pub fn lookupString(self: *const Meta, s: []const u8) ?u32 {
        const dict_id = self.string_ids.getKeyAdapted(s, StringSliceAdapter{ .meta = self }) orelse return null;
        return encodeDict(dict_id);
    }

    pub fn column(self: *const Meta, key: u32) []const u32 {
        return self.columns.items[key].items;
    }

    /// Dictionary `Val` for a tagged column cell `raw`, or null if missing or inline int.
    pub inline fn value(self: *const Meta, raw: u32) ?*const Val {
        if (raw == 0 or isInline(raw)) return null;
        return &self.values.items[decodeDict(raw)];
    }

    fn internKey(self: *Meta, gpa: std.mem.Allocator, name: []const u8) error{OutOfMemory}!u32 {
        if (self.key_ids.get(name)) |id| return id;
        const owned = try gpa.dupe(u8, name);
        errdefer gpa.free(owned);
        var fresh: std.ArrayList(u32) = .empty;
        errdefer fresh.deinit(gpa);
        try fresh.appendNTimes(gpa, 0, self.rows);
        try self.key_names.ensureUnusedCapacity(gpa, 1);
        try self.columns.ensureUnusedCapacity(gpa, 1);
        try self.col_has_dict.ensureUnusedCapacity(gpa, 1);
        const id: u32 = @intCast(self.key_names.items.len);
        try self.key_ids.put(gpa, owned, id);
        self.key_names.appendAssumeCapacity(owned);
        self.columns.appendAssumeCapacity(fresh);
        self.col_has_dict.appendAssumeCapacity(false);
        return id;
    }

    fn newValue(self: *Meta, gpa: std.mem.Allocator, v: Val) error{OutOfMemory}!u32 {
        if (self.values.items.len == 0) try self.values.append(gpa, .{ .tag = .null_ }); // id 0
        try self.values.append(gpa, v);
        return @intCast(self.values.items.len - 1);
    }

    fn newValueAssumeCapacity(self: *Meta, v: Val) u32 {
        self.values.appendAssumeCapacity(v);
        return @intCast(self.values.items.len - 1);
    }

    fn internString(self: *Meta, gpa: std.mem.Allocator, s: []const u8) error{OutOfMemory}!u32 {
        if (self.string_ids.getKeyAdapted(s, StringSliceAdapter{ .meta = self })) |dict_id| {
            return encodeDict(dict_id);
        }
        try self.string_ids.ensureUnusedCapacityContext(gpa, 1, StringIdxCtx{ .meta = self });
        try self.string_buf.ensureUnusedCapacity(gpa, s.len);
        const off: u32 = @intCast(self.string_buf.items.len);
        self.string_buf.appendSliceAssumeCapacity(s);
        const stored = self.string_buf.items[off..][0..s.len];
        const time = stamp.classify(stored);
        const dict_id = self.newValue(gpa, .{
            .tag = .str,
            .when = time.kind,
            .int = time.micros,
            .payload = .{ .str = .{ .off = off, .len = @intCast(s.len) } },
        }) catch |e| {
            self.string_buf.shrinkRetainingCapacity(off);
            return e;
        };
        self.string_ids.putAssumeCapacityNoClobberContext(dict_id, {}, StringIdxCtx{ .meta = self });
        self.string_bytes += s.len;
        return encodeDict(dict_id);
    }

    fn internNumber(self: *Meta, gpa: std.mem.Allocator, v: Val) error{OutOfMemory}!u32 {
        const key = NumKey{ .tag = v.tag, .bits = if (v.tag == .float) floatBits(v.payload.num) else @bitCast(v.int) };
        if (self.number_ids.get(key)) |dict_id| return encodeDict(dict_id);
        try self.number_ids.ensureUnusedCapacity(gpa, 1);
        const dict_id = try self.newValue(gpa, v);
        self.number_ids.putAssumeCapacity(key, dict_id);
        return encodeDict(dict_id);
    }

    /// Parse one metadata JSON object into (column, tagged value) pairs, adding
    /// any new key or value to the dictionaries. `pairs` grows in `scratch`.
    pub fn parse(
        self: *Meta,
        gpa: std.mem.Allocator,
        scratch: std.mem.Allocator,
        meta_json: []const u8,
        pairs: *std.ArrayList(Pair),
    ) Error!void {
        if (meta_json.len == 0) return;
        if (try self.parseFlat(gpa, scratch, meta_json, pairs)) return;
        return self.parseTree(gpa, scratch, meta_json, pairs);
    }

    const Field = struct { name: []const u8, scalar: std.json.Value };

    /// Reads `meta_json` if it is an object whose values are all strings,
    /// numbers, booleans or null and whose keys are all different. Returns
    /// false, having changed nothing, for any other text.
    fn parseFlat(
        self: *Meta,
        gpa: std.mem.Allocator,
        scratch: std.mem.Allocator,
        meta_json: []const u8,
        pairs: *std.ArrayList(Pair),
    ) error{OutOfMemory}!bool {
        var scanner = std.json.Scanner.initCompleteInput(scratch, meta_json);
        if ((try nextToken(&scanner, scratch) orelse return false) != .object_begin) return false;
        var stack_fields: [16]Field = undefined;
        var stack_len: usize = 0;
        var heap_fields: std.ArrayList(Field) = .empty;
        while (true) {
            const name = switch (try nextToken(&scanner, scratch) orelse return false) {
                .object_end => break,
                .string => |text| text,
                .allocated_string => |text| text,
                else => return false,
            };
            const cur = if (heap_fields.items.len > 0) heap_fields.items else stack_fields[0..stack_len];
            for (cur) |seen| {
                if (std.mem.eql(u8, seen.name, name)) return false;
            }
            const scalar: std.json.Value = switch (try nextToken(&scanner, scratch) orelse return false) {
                .null => .null,
                .true => .{ .bool = true },
                .false => .{ .bool = false },
                .number => |text| std.json.Value.parseFromNumberSlice(text),
                .allocated_number => |text| std.json.Value.parseFromNumberSlice(text),
                .string => |text| .{ .string = text },
                .allocated_string => |text| .{ .string = text },
                else => return false,
            };
            if (scalar == .number_string) {
                _ = std.fmt.parseFloat(f64, scalar.number_string) catch return false;
            }
            if (heap_fields.items.len == 0 and stack_len < stack_fields.len) {
                stack_fields[stack_len] = .{ .name = name, .scalar = scalar };
                stack_len += 1;
            } else {
                if (heap_fields.items.len == 0) {
                    try heap_fields.ensureTotalCapacity(scratch, stack_fields.len * 2);
                    heap_fields.appendSliceAssumeCapacity(&stack_fields);
                }
                try heap_fields.append(scratch, .{ .name = name, .scalar = scalar });
            }
        }
        if ((try nextToken(&scanner, scratch) orelse return false) != .end_of_document) return false;

        const fields = if (heap_fields.items.len > 0) heap_fields.items else stack_fields[0..stack_len];
        try pairs.ensureUnusedCapacity(scratch, fields.len);
        for (fields) |field| {
            const key = try self.internKey(gpa, field.name);
            const val = self.internScalar(gpa, field.scalar) catch |e| switch (e) {
                error.OutOfMemory => return error.OutOfMemory,
                else => unreachable, // every number was checked above
            };
            pairs.appendAssumeCapacity(.{ .key = key, .val = val });
        }
        return true;
    }

    fn nextToken(scanner: *std.json.Scanner, scratch: std.mem.Allocator) error{OutOfMemory}!?std.json.Token {
        return scanner.nextAlloc(scratch, .alloc_if_needed) catch |e| switch (e) {
            error.OutOfMemory => error.OutOfMemory,
            else => null,
        };
    }

    /// The tagged column value of one metadata value; a list or an object is `other`.
    fn internScalar(self: *Meta, gpa: std.mem.Allocator, scalar: std.json.Value) Error!u32 {
        return switch (scalar) {
            .null => blk: {
                if (self.null_id == 0) self.null_id = try self.newValue(gpa, .{ .tag = .null_ });
                break :blk encodeDict(self.null_id);
            },
            .bool => |b| try self.internNumber(gpa, .{
                .tag = .boolean,
                .int = @intFromBool(b),
                .payload = .{ .num = if (b) 1 else 0 },
            }),
            .integer => |i| if (canInline(i))
                encodeInline(@intCast(i))
            else
                try self.internNumber(gpa, .{
                    .tag = .int,
                    .int = i,
                    .payload = .{ .num = @floatFromInt(i) },
                }),
            .float => |x| try self.internNumber(gpa, .{ .tag = .float, .payload = .{ .num = x } }),
            .number_string => |text| try self.internNumber(gpa, .{
                .tag = .float,
                .payload = .{ .num = std.fmt.parseFloat(f64, text) catch return error.BadMetadata },
            }),
            .string => |text| try self.internString(gpa, text),
            else => blk: {
                if (self.other_id == 0) self.other_id = try self.newValue(gpa, .{ .tag = .other });
                break :blk encodeDict(self.other_id);
            },
        };
    }

    fn parseTree(
        self: *Meta,
        gpa: std.mem.Allocator,
        scratch: std.mem.Allocator,
        meta_json: []const u8,
        pairs: *std.ArrayList(Pair),
    ) Error!void {
        const parsed = std.json.parseFromSliceLeaky(std.json.Value, scratch, meta_json, .{}) catch
            return error.BadMetadata;
        const obj = switch (parsed) {
            .null => return,
            .object => |o| o,
            else => return error.BadMetadata,
        };
        var it = obj.iterator();
        while (it.next()) |e| {
            const key = try self.internKey(gpa, e.key_ptr.*);
            const val = try self.internScalar(gpa, e.value_ptr.*);
            try pairs.append(scratch, .{ .key = key, .val = val });
        }
    }

    /// What `absorb` returns: for each key and dictionary id of the other
    /// dictionary, its key / tagged raw column value in this one.
    pub const Remap = struct { keys: []const u32, values: []const u32 };

    /// How many strings, numbers, values and string bytes a dictionary holds.
    pub const Size = struct { strings: usize = 0, numbers: usize = 0, values: usize = 0, string_bytes: usize = 0 };

    pub fn size(self: *const Meta) Size {
        return .{
            .strings = self.string_ids.count(),
            .numbers = self.number_ids.count(),
            .values = self.values.items.len,
            .string_bytes = self.string_bytes,
        };
    }

    pub fn reserve(self: *Meta, gpa: std.mem.Allocator, more: Size) error{OutOfMemory}!void {
        try self.string_ids.ensureUnusedCapacityContext(gpa, @intCast(more.strings), StringIdxCtx{ .meta = self });
        try self.string_buf.ensureUnusedCapacity(gpa, more.string_bytes);
        try self.number_ids.ensureUnusedCapacity(gpa, @intCast(more.numbers));
        try self.values.ensureUnusedCapacity(gpa, more.values + 2);
    }

    /// Take in the keys and values of `other`, a dictionary filled by `parse`
    /// somewhere else (another thread, while a collection loads).
    /// `values[other_dict_id]` holds the tagged raw column cell (`encodeDict(new_dict_id)`).
    pub fn absorb(self: *Meta, gpa: std.mem.Allocator, a: std.mem.Allocator, other: *Meta) error{OutOfMemory}!Remap {
        const keys = try a.alloc(u32, other.key_names.items.len);
        for (other.key_names.items, keys) |name, *key| key.* = try self.internKey(gpa, name);

        const values = try a.alloc(u32, @max(other.values.items.len, 1));
        values[0] = 0;
        try self.reserve(gpa, other.size());
        if (self.values.items.len == 0) self.values.appendAssumeCapacity(.{ .tag = .null_ }); // id 0
        for (other.values.items, 0..) |*v, id| {
            if (id == 0) continue;
            const dst_dict: u32 = switch (v.tag) {
                .null_ => blk: {
                    if (self.null_id == 0) self.null_id = self.newValueAssumeCapacity(.{ .tag = .null_ });
                    break :blk self.null_id;
                },
                .other => blk: {
                    if (self.other_id == 0) self.other_id = self.newValueAssumeCapacity(.{ .tag = .other });
                    break :blk self.other_id;
                },
                .boolean, .int, .float => blk: {
                    const key = NumKey{ .tag = v.tag, .bits = if (v.tag == .float) floatBits(v.payload.num) else @bitCast(v.int) };
                    const seat = self.number_ids.getOrPutAssumeCapacity(key);
                    if (!seat.found_existing) seat.value_ptr.* = self.newValueAssumeCapacity(v.*);
                    break :blk seat.value_ptr.*;
                },
                .str => blk: {
                    const s = other.strOf(v);
                    if (self.string_ids.getKeyAdapted(s, StringSliceAdapter{ .meta = self })) |existing_id| {
                        break :blk existing_id;
                    }
                    const off: u32 = @intCast(self.string_buf.items.len);
                    self.string_buf.appendSliceAssumeCapacity(s);
                    var copied = v.*;
                    copied.payload = .{ .str = .{ .off = off, .len = @intCast(s.len) } };
                    const new_id = self.newValueAssumeCapacity(copied);
                    self.string_ids.putAssumeCapacityNoClobberContext(new_id, {}, StringIdxCtx{ .meta = self });
                    self.string_bytes += s.len;
                    break :blk new_id;
                },
            };
            values[id] = encodeDict(dst_dict);
        }
        return .{ .keys = keys, .values = values };
    }

    pub fn startRows(self: *Meta, gpa: std.mem.Allocator, n: usize, capacity: usize) error{OutOfMemory}!void {
        std.debug.assert(self.rows == 0);
        for (self.columns.items) |*c| {
            try c.ensureTotalCapacityPrecise(gpa, @max(n, capacity));
            c.items.len = n;
            @memset(c.items, 0);
        }
        self.rows = n;
    }

    /// Set the fields of `row` from pairs that name another dictionary's ids.
    pub fn setRowMapped(self: *Meta, row: usize, pairs: []const Pair, map: Remap) void {
        for (pairs) |p| {
            const dst_key = map.keys[p.key];
            const val = if (isInline(p.val)) p.val else map.values[decodeDict(p.val)];
            if (val != 0 and !isInline(val)) self.col_has_dict.items[dst_key] = true;
            self.columns.items[dst_key].items[row] = val;
        }
    }

    pub fn reserveRows(self: *Meta, gpa: std.mem.Allocator, extra: usize) error{OutOfMemory}!void {
        for (self.columns.items) |*c| try c.ensureUnusedCapacity(gpa, extra);
    }

    pub fn appendRowAssumeCapacity(self: *Meta, pairs: []const Pair) void {
        for (self.columns.items) |*c| c.appendAssumeCapacity(0);
        for (pairs) |p| {
            if (p.val != 0 and !isInline(p.val)) self.col_has_dict.items[p.key] = true;
            self.columns.items[p.key].items[self.rows] = p.val;
        }
        self.rows += 1;
    }

    pub fn setRow(self: *Meta, row: usize, pairs: []const Pair) void {
        for (self.columns.items) |*c| c.items[row] = 0;
        for (pairs) |p| {
            if (p.val != 0 and !isInline(p.val)) self.col_has_dict.items[p.key] = true;
            self.columns.items[p.key].items[row] = p.val;
        }
    }

    pub fn moveRow(self: *Meta, dst: usize, src: usize) void {
        for (self.columns.items) |*c| c.items[dst] = c.items[src];
    }

    pub fn truncateRows(self: *Meta, n: usize) void {
        for (self.columns.items) |*c| c.shrinkRetainingCapacity(n);
        self.rows = n;
    }

    pub fn bytes(self: *const Meta) usize {
        var total: usize = self.string_buf.capacity + self.values.capacity * @sizeOf(Val) +
            self.string_ids.capacity() * 5;
        for (self.columns.items) |c| total += c.capacity * @sizeOf(u32);
        return total;
    }
};

pub const Lit = union(enum) {
    null_,
    num: struct { f: f64, i: ?i64 },
    str: []const u8,
    other,

    fn fromJson(v: std.json.Value) Lit {
        return switch (v) {
            .null => .null_,
            .bool => |b| .{ .num = .{ .f = if (b) 1 else 0, .i = @intFromBool(b) } },
            .integer => |i| .{ .num = .{ .f = @floatFromInt(i), .i = i } },
            .float => |x| .{ .num = .{ .f = x, .i = null } },
            .number_string => |s| .{ .num = .{ .f = std.fmt.parseFloat(f64, s) catch return .other, .i = null } },
            .string => |s| .{ .str = s },
            else => .other,
        };
    }
};

pub const Op = enum {
    eq,
    ne,
    in,
    nin,
    contains,
    gt,
    gte,
    lt,
    lte,

    fn parse(name: []const u8) ?Op {
        const table = [_]struct { []const u8, Op }{
            .{ "$eq", .eq },   .{ "$ne", .ne },   .{ "$in", .in },
            .{ "$nin", .nin }, .{ "$gt", .gt },   .{ "$gte", .gte },
            .{ "$lt", .lt },   .{ "$lte", .lte }, .{ "$contains", .contains },
        };
        for (table) |entry| {
            if (std.mem.eql(u8, entry[0], name)) return entry[1];
        }
        return null;
    }

    fn isMembership(self: Op) bool {
        return switch (self) {
            .eq, .ne, .in, .nin => true,
            else => false,
        };
    }
};

pub const Cmp = struct {
    /// The key's column; null when no row of the collection ever carried it.
    column: ?[]const u32,
    /// True when the column only holds missing (0) or inline signed 31-bit ints.
    inline_only: bool = false,
    op: Op,
    /// eq / ne / in / nin: the tagged raw column cells that equal the literal(s).
    ids: []const u32 = &.{},
    /// eq / ne / in / nin: whether a row without the key equals a literal (null does).
    missing: bool = false,
    /// contains and range operators: the literal itself.
    lit: Lit = .null_,
};

pub const Node = union(enum) {
    all: []const Node,
    any: []const Node,
    never,
    cmp: Cmp,
    doc_contains: []const u8,

    /// True when evaluating this tree needs the document text.
    pub fn needsDocument(self: *const Node) bool {
        return switch (self.*) {
            .doc_contains => true,
            .all, .any => |kids| for (kids) |*k| {
                if (k.needsDocument()) break true;
            } else false,
            else => false,
        };
    }
};

const always: Node = .{ .all = &.{} };

/// Compile a `where` JSON document. Null means "no filter".
pub fn compileWhere(arena: std.mem.Allocator, meta: *const Meta, text: []const u8) Error!?Node {
    return compile(arena, meta, text, false);
}

/// Compile a `where_document` JSON document. Null means "no filter".
pub fn compileWhereDocument(arena: std.mem.Allocator, text: []const u8) Error!?Node {
    return compile(arena, null, text, true);
}

fn compile(arena: std.mem.Allocator, meta: ?*const Meta, text: []const u8, is_doc: bool) Error!?Node {
    if (text.len == 0) return null;
    const parsed = std.json.parseFromSliceLeaky(std.json.Value, arena, text, .{}) catch
        return error.BadFilter;
    return compileValue(arena, meta, parsed, is_doc);
}

fn compileValue(arena: std.mem.Allocator, meta: ?*const Meta, v: std.json.Value, is_doc: bool) Error!?Node {
    switch (v) {
        .null => return null,
        .object => |obj| {
            if (obj.count() == 0) return null;
            return try compileObject(arena, meta, obj, is_doc);
        },
        .array => |arr| return if (arr.items.len == 0) null else .never,
        else => return .never,
    }
}

fn compileObject(arena: std.mem.Allocator, meta: ?*const Meta, obj: std.json.ObjectMap, is_doc: bool) Error!Node {
    var parts: std.ArrayList(Node) = .empty;
    var it = obj.iterator();
    while (it.next()) |e| {
        const key = e.key_ptr.*;
        const val = e.value_ptr.*;
        const is_and = std.mem.eql(u8, key, "$and");
        if (is_and or std.mem.eql(u8, key, "$or")) {
            var kids: std.ArrayList(Node) = .empty;
            if (val == .array) {
                for (val.array.items) |clause| {
                    try kids.append(arena, (try compileValue(arena, meta, clause, is_doc)) orelse always);
                }
            }
            try parts.append(arena, if (is_and) .{ .all = kids.items } else .{ .any = kids.items });
            continue;
        }
        if (is_doc) {
            if (!std.mem.eql(u8, key, "$contains")) return error.UnsupportedFilter;
            try parts.append(arena, .{ .doc_contains = try needleText(arena, Lit.fromJson(val)) });
            continue;
        }
        if (key.len > 0 and key[0] == '$') return error.UnsupportedFilter;
        const m = meta.?;
        const col_id = m.lookupKey(key);
        const column: ?[]const u32 = if (col_id) |id| m.column(id) else null;
        const inline_only = if (col_id) |id| !m.col_has_dict.items[id] else false;
        if (val == .object) {
            var ops = val.object.iterator();
            while (ops.next()) |oe| {
                const op = Op.parse(oe.key_ptr.*) orelse return error.UnsupportedFilter;
                var cmp = Cmp{ .column = column, .inline_only = inline_only, .op = op };
                if (op == .in or op == .nin) {
                    var ids: std.ArrayList(u32) = .empty;
                    if (oe.value_ptr.* == .array) {
                        for (oe.value_ptr.array.items) |item| {
                            if (try resolve(arena, m, Lit.fromJson(item), &ids)) cmp.missing = true;
                        }
                    }
                    cmp.ids = ids.items;
                } else if (op.isMembership()) {
                    var ids: std.ArrayList(u32) = .empty;
                    cmp.missing = try resolve(arena, m, Lit.fromJson(oe.value_ptr.*), &ids);
                    cmp.ids = ids.items;
                } else {
                    cmp.lit = Lit.fromJson(oe.value_ptr.*);
                }
                try parts.append(arena, .{ .cmp = cmp });
            }
        } else {
            var ids: std.ArrayList(u32) = .empty;
            const missing = try resolve(arena, m, Lit.fromJson(val), &ids);
            try parts.append(arena, .{ .cmp = .{
                .column = column,
                .inline_only = inline_only,
                .op = .eq,
                .ids = ids.items,
                .missing = missing,
            } });
        }
    }
    return .{ .all = parts.items };
}

/// Append the tagged column cells of every stored value equal to `lit`.
/// Returns true when a row without the key also equals it (only null does).
fn resolve(arena: std.mem.Allocator, meta: *const Meta, lit: Lit, ids: *std.ArrayList(u32)) error{OutOfMemory}!bool {
    switch (lit) {
        .null_ => {
            if (meta.null_id != 0) try ids.append(arena, encodeDict(meta.null_id));
            return true;
        },
        .str => |s| if (meta.lookupString(s)) |raw| try ids.append(arena, raw),
        .num => |n| {
            const as_int: ?i64 = n.i orelse blk: {
                if (n.f != @floor(n.f) or @abs(n.f) > 9.0e15) break :blk null;
                break :blk @intFromFloat(n.f);
            };
            if (as_int) |i| {
                if (canInline(i)) {
                    try ids.append(arena, encodeInline(@intCast(i)));
                } else if (meta.number_ids.get(.{ .tag = .int, .bits = @bitCast(i) })) |dict_id| {
                    try ids.append(arena, encodeDict(dict_id));
                }
                if (i == 0 or i == 1) {
                    if (meta.number_ids.get(.{ .tag = .boolean, .bits = @bitCast(i) })) |dict_id| {
                        try ids.append(arena, encodeDict(dict_id));
                    }
                }
            }
            if (meta.number_ids.get(.{ .tag = .float, .bits = floatBits(n.f) })) |dict_id| {
                try ids.append(arena, encodeDict(dict_id));
            }
        },
        .other => {},
    }
    return false;
}

/// Python's str(value) for the literals a filter can carry.
fn needleText(arena: std.mem.Allocator, lit: Lit) Error![]const u8 {
    return switch (lit) {
        .str => |s| s,
        .null_ => "None",
        .num => |n| if (n.i) |i|
            try std.fmt.allocPrint(arena, "{d}", .{i})
        else
            try std.fmt.allocPrint(arena, "{d}", .{n.f}),
        .other => error.BadFilter,
    };
}

/// Evaluate a compiled filter against row `row` of `meta`'s columns.
pub fn matches(node: *const Node, meta: *const Meta, row: usize, doc: ?[]const u8) bool {
    switch (node.*) {
        .never => return false,
        .all => |kids| {
            for (kids) |*k| {
                if (!matches(k, meta, row, doc)) return false;
            }
            return true;
        },
        .any => |kids| {
            for (kids) |*k| {
                if (matches(k, meta, row, doc)) return true;
            }
            return false;
        },
        .doc_contains => |needle| return std.mem.indexOf(u8, doc orelse "", needle) != null,
        .cmp => |*c| return evalCmp(c, meta, row),
    }
}

const Combine = enum { set, bit_and, bit_or };

/// Evaluate a compiled `where` for every row at once: `mask[row]` becomes 1
/// where the row matches, 0 where it does not. Fuses `$and` / `$or` leaf
/// clauses directly into `mask` without temporary buffers.
pub fn fillMask(arena: std.mem.Allocator, node: *const Node, meta: *const Meta, mask: []u8) error{OutOfMemory}!void {
    std.debug.assert(mask.len == meta.rows);
    try fillMaskMode(arena, node, meta, mask, .set);
}

fn fillMaskMode(
    arena: std.mem.Allocator,
    node: *const Node,
    meta: *const Meta,
    mask: []u8,
    comptime mode: Combine,
) error{OutOfMemory}!void {
    switch (node.*) {
        .never => switch (mode) {
            .set, .bit_and => @memset(mask, 0),
            .bit_or => {},
        },
        .doc_contains => switch (mode) {
            .set, .bit_or => @memset(mask, 1),
            .bit_and => {},
        },
        .cmp => |*c| fillCmpMode(c, meta, mask, mode),
        .all => |kids| {
            if (kids.len == 0) {
                switch (mode) {
                    .set, .bit_or => @memset(mask, 1),
                    .bit_and => {},
                }
                return;
            }
            if (mode == .set) {
                try fillMaskMode(arena, &kids[0], meta, mask, .set);
                for (kids[1..]) |*k| try fillMaskMode(arena, k, meta, mask, .bit_and);
            } else if (mode == .bit_and) {
                for (kids) |*k| try fillMaskMode(arena, k, meta, mask, .bit_and);
            } else {
                const tmp = try arena.alloc(u8, mask.len);
                try fillMaskMode(arena, node, meta, tmp, .set);
                combineMaskVec(mask, tmp, .bit_or);
            }
        },
        .any => |kids| {
            if (kids.len == 0) {
                switch (mode) {
                    .set, .bit_and => @memset(mask, 0),
                    .bit_or => {},
                }
                return;
            }
            if (mode == .set) {
                try fillMaskMode(arena, &kids[0], meta, mask, .set);
                for (kids[1..]) |*k| try fillMaskMode(arena, k, meta, mask, .bit_or);
            } else if (mode == .bit_or) {
                for (kids) |*k| try fillMaskMode(arena, k, meta, mask, .bit_or);
            } else {
                const tmp = try arena.alloc(u8, mask.len);
                try fillMaskMode(arena, node, meta, tmp, .set);
                combineMaskVec(mask, tmp, .bit_and);
            }
        },
    }
}

fn combineMaskVec(dst: []u8, src: []const u8, comptime mode: Combine) void {
    const V = @Vector(32, u8);
    var i: usize = 0;
    while (i + 32 <= dst.len) : (i += 32) {
        const a: V = dst[i..][0..32].*;
        const b: V = src[i..][0..32].*;
        dst[i..][0..32].* = switch (mode) {
            .bit_and => a & b,
            .bit_or => a | b,
            .set => b,
        };
    }
    while (i < dst.len) : (i += 1) {
        switch (mode) {
            .bit_and => dst[i] &= src[i],
            .bit_or => dst[i] |= src[i],
            .set => dst[i] = src[i],
        }
    }
}

inline fn storeVec8(mask: []u8, i: usize, hits: @Vector(8, u8), comptime mode: Combine) void {
    switch (mode) {
        .set => mask[i..][0..8].* = hits,
        .bit_and => {
            const cur: @Vector(8, u8) = mask[i..][0..8].*;
            mask[i..][0..8].* = cur & hits;
        },
        .bit_or => {
            const cur: @Vector(8, u8) = mask[i..][0..8].*;
            mask[i..][0..8].* = cur | hits;
        },
    }
}

inline fn storeScalar(m: *u8, hit: u8, comptime mode: Combine) void {
    switch (mode) {
        .set => m.* = hit,
        .bit_and => m.* &= hit,
        .bit_or => m.* |= hit,
    }
}

fn fillInlineRange(
    column: []const u32,
    op: Op,
    f: f64,
    mask: []u8,
    comptime mode: Combine,
) void {
    const V = @Vector(8, i32);
    const ones: V = @splat(1);
    const zeros: V = @splat(0);
    const u8_one: @Vector(8, u8) = @splat(1);
    const u8_zero: @Vector(8, u8) = @splat(0);

    if (std.math.isNan(f)) {
        switch (mode) {
            .set, .bit_and => @memset(mask, 0),
            .bit_or => {},
        }
        return;
    }

    const min_f: f64 = @floatFromInt(INLINE_MIN);
    const max_f: f64 = @floatFromInt(INLINE_MAX);
    const Kind = enum { none, all_inline, lt_enc, lte_enc, gt_enc, gte_enc };
    var kind: Kind = .none;
    var thresh: i32 = 0;

    switch (op) {
        .lt => {
            if (f <= min_f) {
                kind = .none;
            } else if (f > max_f) {
                kind = .all_inline;
            } else {
                const bound: i32 = @intFromFloat(@ceil(f));
                kind = .lt_enc;
                thresh = @bitCast(encodeInline(bound));
            }
        },
        .lte => {
            if (f < min_f) {
                kind = .none;
            } else if (f >= max_f) {
                kind = .all_inline;
            } else {
                const bound: i32 = @intFromFloat(@floor(f));
                kind = .lte_enc;
                thresh = @bitCast(encodeInline(bound));
            }
        },
        .gt => {
            if (f >= max_f) {
                kind = .none;
            } else if (f < min_f) {
                kind = .all_inline;
            } else {
                const bound: i32 = @intFromFloat(@floor(f));
                kind = .gt_enc;
                thresh = @bitCast(encodeInline(bound));
            }
        },
        .gte => {
            if (f > max_f) {
                kind = .none;
            } else if (f <= min_f) {
                kind = .all_inline;
            } else {
                const bound: i32 = @intFromFloat(@ceil(f));
                kind = .gte_enc;
                thresh = @bitCast(encodeInline(bound));
            }
        },
        else => unreachable,
    }

    if (kind == .none) {
        switch (mode) {
            .set, .bit_and => @memset(mask, 0),
            .bit_or => {},
        }
        return;
    }

    const tv: V = @splat(thresh);
    const false_v: @Vector(8, bool) = @splat(false);
    var i: usize = 0;
    while (i + 8 <= mask.len) : (i += 8) {
        const raw_u: @Vector(8, u32) = column[i..][0..8].*;
        const raw: V = @bitCast(raw_u);
        const is_inl = (raw & ones) != zeros;
        const ok = switch (kind) {
            .all_inline => is_inl,
            .lt_enc => @select(bool, is_inl, raw < tv, false_v),
            .lte_enc => @select(bool, is_inl, raw <= tv, false_v),
            .gt_enc => @select(bool, is_inl, raw > tv, false_v),
            .gte_enc => @select(bool, is_inl, raw >= tv, false_v),
            .none => unreachable,
        };
        const hits = @select(u8, ok, u8_one, u8_zero);
        storeVec8(mask, i, hits, mode);
    }
    while (i < mask.len) : (i += 1) {
        const raw: i32 = @bitCast(column[i]);
        const is_inl = (raw & 1) != 0;
        const ok = switch (kind) {
            .all_inline => is_inl,
            .lt_enc => is_inl and raw < thresh,
            .lte_enc => is_inl and raw <= thresh,
            .gt_enc => is_inl and raw > thresh,
            .gte_enc => is_inl and raw >= thresh,
            .none => unreachable,
        };
        storeScalar(&mask[i], @intFromBool(ok), mode);
    }
}

fn fillCmpMode(c: *const Cmp, meta: *const Meta, mask: []u8, comptime mode: Combine) void {
    if (!c.op.isMembership()) {
        // Fast SIMD path for inline-only numeric columns (e.g. chunk_index < N).
        if (c.inline_only and c.lit == .num and (c.op == .lt or c.op == .lte or c.op == .gt or c.op == .gte)) {
            if (c.column) |full| {
                fillInlineRange(full[0..mask.len], c.op, c.lit.num.f, mask, mode);
                return;
            }
        }
        for (mask, 0..) |*m, row| storeScalar(m, @intFromBool(evalCmp(c, meta, row)), mode);
        return;
    }

    const neg = c.op == .ne or c.op == .nin;
    const full = c.column orelse {
        const fill: u8 = @intFromBool(if (neg) !c.missing else c.missing);
        switch (mode) {
            .set => @memset(mask, fill),
            .bit_and => if (fill == 0) @memset(mask, 0),
            .bit_or => if (fill != 0) @memset(mask, 1),
        }
        return;
    };

    const column = full[0..mask.len];
    const V = @Vector(8, u32);
    const u8_one: @Vector(8, u8) = @splat(1);
    const u8_zero: @Vector(8, u8) = @splat(0);

    // Dominant case: single equality/inequality id without null match.
    if (c.ids.len == 1 and !c.missing) {
        const id = c.ids[0];
        const target: V = @splat(id);
        var i: usize = 0;
        while (i + 8 <= mask.len) : (i += 8) {
            const v: V = column[i..][0..8].*;
            const cmp = if (neg) v != target else v == target;
            storeVec8(mask, i, @select(u8, cmp, u8_one, u8_zero), mode);
        }
        while (i < mask.len) : (i += 1) {
            const hit: u8 = @intFromBool(if (neg) column[i] != id else column[i] == id);
            storeScalar(&mask[i], hit, mode);
        }
        return;
    }

    // General membership ($in / $nin / null-matching / multi-type numeric equality).
    if (mode == .set) {
        if (c.ids.len == 0) {
            if (c.missing) {
                const zero_v: V = @splat(0);
                var i: usize = 0;
                while (i + 8 <= mask.len) : (i += 8) {
                    const v: V = column[i..][0..8].*;
                    const cmp = if (neg) v != zero_v else v == zero_v;
                    mask[i..][0..8].* = @select(u8, cmp, u8_one, u8_zero);
                }
                while (i < mask.len) : (i += 1) {
                    mask[i] = @intFromBool(if (neg) column[i] != 0 else column[i] == 0);
                }
            } else {
                @memset(mask, @intFromBool(neg));
            }
            return;
        }
        @memset(mask, 0);
        for (c.ids) |id| {
            const target: V = @splat(id);
            var i: usize = 0;
            while (i + 8 <= mask.len) : (i += 8) {
                const v: V = column[i..][0..8].*;
                const cur: @Vector(8, u8) = mask[i..][0..8].*;
                mask[i..][0..8].* = cur | @select(u8, v == target, u8_one, u8_zero);
            }
            while (i < mask.len) : (i += 1) mask[i] |= @intFromBool(column[i] == id);
        }
        if (c.missing) {
            for (mask, column) |*m, v| m.* |= @intFromBool(v == 0);
        }
        if (neg) {
            for (mask) |*m| m.* ^= 1;
        }
        return;
    }

    // Fused bit_and / bit_or for multi-id membership.
    for (mask, column) |*m, raw| {
        const hit: u8 = @intFromBool(if (neg) !member(c, raw) else member(c, raw));
        storeScalar(m, hit, mode);
    }
}

inline fn member(c: *const Cmp, raw: u32) bool {
    if (raw == 0) return c.missing;
    for (c.ids) |candidate| {
        if (candidate == raw) return true;
    }
    return false;
}

fn evalCmp(c: *const Cmp, meta: *const Meta, row: usize) bool {
    const raw: u32 = if (c.column) |column| column[row] else 0;
    return switch (c.op) {
        .eq, .in => member(c, raw),
        .ne, .nin => !member(c, raw),
        .contains => contains(meta, raw, c.lit),
        .gt => order(meta, raw, c.lit) == .gt,
        .gte => if (order(meta, raw, c.lit)) |o| o != .lt else false,
        .lt => order(meta, raw, c.lit) == .lt,
        .lte => if (order(meta, raw, c.lit)) |o| o != .gt else false,
    };
}

fn order(meta: *const Meta, raw: u32, lit: Lit) ?std.math.Order {
    if (raw == 0) return null;
    if (isInline(raw)) {
        return switch (lit) {
            .num => |n| std.math.order(@as(f64, @floatFromInt(decodeInline(raw))), n.f),
            else => null,
        };
    }
    const v = &meta.values.items[decodeDict(raw)];
    switch (v.tag) {
        .boolean, .int, .float => switch (lit) {
            .num => |n| return std.math.order(v.payload.num, n.f),
            else => return null,
        },
        .str => switch (lit) {
            // Python orders str by code point; for UTF-8 that is byte order.
            .str => |s| return std.mem.order(u8, meta.strOf(v), s),
            else => return null,
        },
        else => return null,
    }
}

/// `str(expected) in str(actual or "")`.
fn contains(meta: *const Meta, raw: u32, lit: Lit) bool {
    var needle_buf: [64]u8 = undefined;
    const needle: []const u8 = switch (lit) {
        .str => |s| s,
        .null_ => "None",
        .num => |n| if (n.i) |i|
            std.fmt.bufPrint(&needle_buf, "{d}", .{i}) catch return false
        else
            std.fmt.bufPrint(&needle_buf, "{d}", .{n.f}) catch return false,
        .other => return false,
    };
    var hay_buf: [64]u8 = undefined;
    var hay: []const u8 = "";
    if (raw != 0) {
        if (isInline(raw)) {
            const iv = decodeInline(raw);
            if (iv != 0) {
                hay = std.fmt.bufPrint(&hay_buf, "{d}", .{iv}) catch return false;
            }
        } else {
            const v = &meta.values.items[decodeDict(raw)];
            switch (v.tag) {
                .str => hay = meta.strOf(v),
                .boolean, .int => if (v.int != 0) {
                    hay = std.fmt.bufPrint(&hay_buf, "{d}", .{v.int}) catch return false;
                },
                .float => if (v.payload.num != 0) {
                    hay = std.fmt.bufPrint(&hay_buf, "{d}", .{v.payload.num}) catch return false;
                },
                else => {},
            }
        }
    }
    return std.mem.indexOf(u8, hay, needle) != null;
}

// ---------------------------------------------------------------------------

const testing = std.testing;

const TestRows = struct {
    arena: std.heap.ArenaAllocator,
    meta: Meta = .{},

    fn init(rows: []const []const u8) !*TestRows {
        const self = try testing.allocator.create(TestRows);
        self.* = .{ .arena = std.heap.ArenaAllocator.init(testing.allocator) };
        const a = self.arena.allocator();
        for (rows) |meta_json| {
            var pairs: std.ArrayList(Pair) = .empty;
            try self.meta.parse(a, a, meta_json, &pairs);
            try self.meta.reserveRows(a, 1);
            self.meta.appendRowAssumeCapacity(pairs.items);
        }
        return self;
    }

    fn deinit(self: *TestRows) void {
        self.arena.deinit();
        testing.allocator.destroy(self);
    }

    /// Row-at-a-time and whole-column evaluation must always agree.
    fn checkRow(self: *TestRows, row: usize, where: []const u8) !bool {
        const a = self.arena.allocator();
        const node = (try compileWhere(a, &self.meta, where)) orelse return true;
        const by_row = matches(&node, &self.meta, row, null);
        const mask = try a.alloc(u8, self.meta.rows);
        try fillMask(a, &node, &self.meta, mask);
        try testing.expectEqual(by_row, mask[row] == 1);
        return by_row;
    }

    fn check(self: *TestRows, where: []const u8) !bool {
        return self.checkRow(0, where);
    }
};

test "where follows the MemPalace filter rules" {
    const row = try TestRows.init(&.{
        \\{"wing":"w","n":3,"score":0.5,"flag":true,"none":null,"s":"héllo"}
    });
    defer row.deinit();

    try testing.expect(try row.check(""));
    try testing.expect(try row.check("{}"));
    try testing.expect(try row.check("{\"wing\":\"w\"}"));
    try testing.expect(!try row.check("{\"wing\":\"v\"}"));
    try testing.expect(!try row.check("{\"wing\":1}"));
    try testing.expect(try row.check("{\"n\":3}"));
    try testing.expect(try row.check("{\"n\":3.0}"));
    try testing.expect(!try row.check("{\"n\":\"3\"}"));
    try testing.expect(try row.check("{\"flag\":1}"));
    try testing.expect(try row.check("{\"flag\":true}"));
    try testing.expect(try row.check("{\"none\":null}"));
    try testing.expect(try row.check("{\"missing\":null}"));
    try testing.expect(!try row.check("{\"missing\":\"x\"}"));

    try testing.expect(try row.check("{\"missing\":{\"$ne\":\"x\"}}"));
    try testing.expect(try row.check("{\"missing\":{\"$nin\":[\"x\"]}}"));
    try testing.expect(!try row.check("{\"missing\":{\"$in\":[\"x\"]}}"));
    try testing.expect(!try row.check("{\"missing\":{\"$gt\":0}}"));
    try testing.expect(try row.check("{\"wing\":{\"$in\":[\"a\",\"w\"]}}"));
    try testing.expect(!try row.check("{\"wing\":{\"$nin\":[\"a\",\"w\"]}}"));
    try testing.expect(try row.check("{\"none\":{\"$in\":[1,null]}}"));
    try testing.expect(!try row.check("{\"none\":{\"$ne\":null}}"));

    try testing.expect(try row.check("{\"n\":{\"$gt\":2,\"$lte\":3}}"));
    try testing.expect(!try row.check("{\"n\":{\"$gt\":3}}"));
    try testing.expect(try row.check("{\"score\":{\"$lt\":1}}"));
    try testing.expect(!try row.check("{\"wing\":{\"$gt\":0}}"));
    try testing.expect(try row.check("{\"wing\":{\"$gte\":\"a\"}}"));
    try testing.expect(try row.check("{\"s\":{\"$contains\":\"éll\"}}"));
    try testing.expect(!try row.check("{\"s\":{\"$contains\":\"xyz\"}}"));
    try testing.expect(try row.check("{\"n\":{\"$contains\":3}}"));

    try testing.expect(try row.check("{\"$and\":[{\"wing\":\"w\"},{\"n\":{\"$gte\":3}}]}"));
    try testing.expect(!try row.check("{\"$and\":[{\"wing\":\"w\"},{\"n\":4}]}"));
    try testing.expect(try row.check("{\"$or\":[{\"wing\":\"v\"},{\"n\":3}]}"));
    try testing.expect(!try row.check("{\"$or\":[]}"));
    try testing.expect(try row.check("{\"$and\":[]}"));
    try testing.expect(!try row.check("{\"wing\":\"w\",\"n\":4}"));
    try testing.expect(!try row.check("7"));

    try testing.expectError(error.UnsupportedFilter, row.check("{\"wing\":{\"$regex\":\"w\"}}"));
    try testing.expectError(error.UnsupportedFilter, row.check("{\"$not\":{\"wing\":\"w\"}}"));
    try testing.expectError(error.BadFilter, row.check("{not json"));
}

test "inline int range SIMD matches row-at-a-time on edge cases" {
    const rows = try TestRows.init(&.{
        "{\"k\":-10}",
        "{\"k\":-1}",
        "{\"k\":0}",
        "{\"k\":1}",
        "{\"k\":5}",
        "{\"k\":6}",
        "{\"k\":1000000}",
        "{}",
        "{\"k\":-1073741824}",
        "{\"k\":1073741823}",
    });
    defer rows.deinit();
    for ([_][]const u8{
        "{\"k\":{\"$lt\":5}}",
        "{\"k\":{\"$lt\":5.5}}",
        "{\"k\":{\"$lt\":-1.5}}",
        "{\"k\":{\"$lte\":5}}",
        "{\"k\":{\"$lte\":5.5}}",
        "{\"k\":{\"$lte\":-1.5}}",
        "{\"k\":{\"$gt\":5}}",
        "{\"k\":{\"$gt\":5.5}}",
        "{\"k\":{\"$gt\":-1.5}}",
        "{\"k\":{\"$gte\":5}}",
        "{\"k\":{\"$gte\":5.5}}",
        "{\"k\":{\"$gte\":-1.5}}",
        "{\"k\":{\"$lt\":1e20}}",
        "{\"k\":{\"$gt\":-1e20}}",
        "{\"k\":{\"$gt\":1e20}}",
        "{\"k\":{\"$lt\":-1e20}}",
        "{\"$and\":[{\"k\":{\"$gte\":0}},{\"k\":{\"$lt\":6}}]}",
    }) |where| {
        for (0..rows.meta.rows) |r| _ = try rows.checkRow(r, where);
    }
}

test "values are shared between rows; numbers of one value equal each other" {
    const rows = try TestRows.init(&.{
        "{\"wing\":\"code\",\"n\":1}",
        "{\"wing\":\"code\",\"n\":1.0,\"late\":\"x\"}",
        "{\"wing\":\"notes\",\"n\":true}",
        "{}",
    });
    defer rows.deinit();

    // "code" is stored once; columns are as long as the row count, including
    // the one whose key first appeared on row 1.
    try testing.expectEqual(@as(usize, 4), rows.meta.rows);
    const wing = rows.meta.column(rows.meta.lookupKey("wing").?);
    try testing.expectEqual(wing[0], wing[1]);
    try testing.expect(wing[2] != wing[0] and wing[3] == 0);
    try testing.expectEqualSlices(u32, &.{ 0, rows.meta.lookupString("x").?, 0, 0 }, rows.meta.column(rows.meta.lookupKey("late").?));

    for (0..3) |r| {
        try testing.expect(try rows.checkRow(r, "{\"n\":1}"));
        try testing.expect(try rows.checkRow(r, "{\"n\":1.0}"));
        try testing.expect(try rows.checkRow(r, "{\"n\":true}"));
        try testing.expect(try rows.checkRow(r, "{\"n\":{\"$in\":[7,1]}}"));
    }
    try testing.expect(!try rows.checkRow(3, "{\"n\":1}"));
    try testing.expect(try rows.checkRow(3, "{\"n\":{\"$ne\":1}}"));
    try testing.expect(try rows.checkRow(3, "{\"wing\":null}"));

    rows.meta.setRow(0, &.{});
    try testing.expect(!try rows.checkRow(0, "{\"wing\":\"code\"}"));
    rows.meta.moveRow(0, 2);
    try testing.expect(try rows.checkRow(0, "{\"wing\":\"notes\"}"));
    rows.meta.truncateRows(2);
    try testing.expectEqual(@as(usize, 2), rows.meta.column(0).len);
}

test "metadata that is not a flat object is read the same, or refused the same" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var meta: Meta = .{};
    var pairs: std.ArrayList(Pair) = .empty;

    // Escapes in keys and values, numbers of every kind, nested values.
    try meta.parse(a, a, "{\"k\\u00e9y\":\"a\\nb\",\"big\":123456789012345678901234567890,\"neg\":-0.0,\"exp\":1e3," ++
        "\"list\":[1,{\"x\":null}],\"obj\":{\"y\":2}}", &pairs);
    try testing.expectEqual(@as(usize, 6), pairs.items.len);
    try testing.expectEqualStrings("a\nb", meta.strOf(meta.value(pairs.items[0].val).?));
    try testing.expectEqual(pairs.items[0].key, meta.lookupKey("k\u{e9}y").?);
    try testing.expectEqual(Tag.float, meta.value(pairs.items[1].val).?.tag);
    try testing.expectEqual(@as(f64, 0), meta.value(pairs.items[2].val).?.num());
    try testing.expectEqual(@as(f64, 1000), meta.value(pairs.items[3].val).?.num());
    try testing.expectEqual(Tag.other, meta.value(pairs.items[4].val).?.tag);
    try testing.expectEqual(pairs.items[4].val, pairs.items[5].val);

    pairs.clearRetainingCapacity();
    try meta.parse(a, a, " { \"a\" : true , \"b\" : null } ", &pairs);
    try testing.expectEqual(@as(usize, 2), pairs.items.len);
    pairs.clearRetainingCapacity();
    try meta.parse(a, a, "null", &pairs);
    try meta.parse(a, a, "{}", &pairs);
    try testing.expectEqual(@as(usize, 0), pairs.items.len);

    // Refused, and nothing of a refused text is left behind in the dictionary.
    const keys_before = meta.key_names.items.len;
    const values_before = meta.values.items.len;
    for ([_][]const u8{
        "{\"dup\":1,\"dup\":2}",
        "{\"fresh\":\"value\",",
        "{\"fresh\":\"value\"} trailing",
        "{\"fresh\":tru}",
        "[1,2]",
        "\"text\"",
        "7",
        "{\"fresh\":01}",
    }) |bad| {
        try testing.expectError(error.BadMetadata, meta.parse(a, a, bad, &pairs));
        try testing.expectEqual(@as(usize, 0), pairs.items.len);
    }
    try testing.expectEqual(keys_before, meta.key_names.items.len);
    try testing.expectEqual(values_before, meta.values.items.len);
}

test "a dictionary filled elsewhere is absorbed without changing what rows say" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const rows = [_][]const u8{
        "{\"wing\":\"code\",\"n\":1,\"at\":\"2026-01-02T03:04:05+00:00\"}",
        "{\"wing\":\"notes\",\"n\":1.0,\"flag\":true,\"none\":null}",
        "{\"n\":2,\"wing\":\"code\",\"deep\":[1]}",
        "{}",
        "{\"wing\":\"other\",\"flag\":false}",
    };

    // One dictionary reads every row; two others read alternate rows and are absorbed.
    var whole: Meta = .{};
    var merged: Meta = .{};
    var halves = [2]Meta{ .{}, .{} };
    var staged: [rows.len]std.ArrayList(Pair) = @splat(.empty);
    for (rows, 0..) |text, r| {
        var pairs: std.ArrayList(Pair) = .empty;
        try whole.parse(a, a, text, &pairs);
        try whole.reserveRows(a, 1);
        whole.appendRowAssumeCapacity(pairs.items);
        try halves[r % 2].parse(a, a, text, &staged[r]);
    }
    const maps = [2]Meta.Remap{ try merged.absorb(a, a, &halves[0]), try merged.absorb(a, a, &halves[1]) };
    try merged.startRows(a, rows.len, rows.len + 8);
    for (0..rows.len) |r| merged.setRowMapped(r, staged[r].items, maps[r % 2]);

    try testing.expectEqual(whole.rows, merged.rows);
    try testing.expectEqual(whole.key_names.items.len, merged.key_names.items.len);
    try testing.expectEqual(whole.values.items.len, merged.values.items.len);
    try testing.expectEqual(whole.string_bytes, merged.string_bytes);
    for ([_][]const u8{
        "{\"wing\":\"code\"}",               "{\"n\":1}",                                  "{\"n\":{\"$gte\":2}}",
        "{\"flag\":true}",                   "{\"flag\":{\"$ne\":true}}",                  "{\"none\":null}",
        "{\"at\":{\"$contains\":\"2026\"}}", "{\"wing\":{\"$in\":[\"notes\",\"other\"]}}", "{\"deep\":null}",
        "{\"missing\":null}",
    }) |where| {
        const want = (try compileWhere(a, &whole, where)).?;
        const got = (try compileWhere(a, &merged, where)).?;
        for (0..rows.len) |r| try testing.expectEqual(matches(&want, &whole, r, null), matches(&got, &merged, r, null));
    }
    // A timestamp keeps what was worked out about it when it was first read.
    const at = merged.value(merged.lookupString("2026-01-02T03:04:05+00:00").?).?;
    try testing.expect(at.when != .none);
}

test "where_document" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const meta = Meta{};

    const plain = (try compileWhereDocument(a, "{\"$contains\":\"brown fox\"}")).?;
    try testing.expect(plain.needsDocument());
    try testing.expect(matches(&plain, &meta, 0, "the quick brown fox"));
    try testing.expect(!matches(&plain, &meta, 0, "the quick red fox"));

    const either = (try compileWhereDocument(a, "{\"$or\":[{\"$contains\":\"zzz\"},{\"$contains\":\"quick\"}]}")).?;
    try testing.expect(matches(&either, &meta, 0, "the quick brown fox"));

    try testing.expect((try compileWhereDocument(a, "")) == null);
    try testing.expectError(error.UnsupportedFilter, compileWhereDocument(a, "{\"$regex\":\"x\"}"));
}
