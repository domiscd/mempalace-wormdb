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
//! Layout: metadata is dictionary-encoded into columns when a row enters the
//! index. Every distinct value of a collection gets a u32 id, and each
//! metadata key has one contiguous `[]u32` holding the value id of every row
//! (0 = the row has no such key). MemPalace's filters are overwhelmingly
//! equality on a handful of low-cardinality fields (wing, room, source_file),
//! so a query resolves its literals to ids once and then a row costs one u32
//! load and compare per clause: no JSON, no string compare, no pointer chase.

const std = @import("std");
const stamp = @import("stamp.zig");

pub const Error = error{ UnsupportedFilter, BadFilter, BadMetadata, OutOfMemory };

pub const Tag = enum(u8) { null_, boolean, int, float, str, other };

/// One distinct metadata value of a collection.
pub const Val = struct {
    tag: Tag,
    /// For a string: what it says about time (stamp.zig), worked out once per
    /// distinct value so a newest-first read never parses.
    when: stamp.Kind = .none,
    /// Numeric view of boolean / int / float values.
    num: f64 = 0,
    /// Exact value of boolean / int values; for a string that is a timestamp,
    /// its microseconds since the epoch.
    int: i64 = 0,
    str: []const u8 = "",
};

/// (column, value id) of one metadata field of one row.
pub const Pair = struct { key: u32, val: u32 };

const NumKey = struct { tag: Tag, bits: u64 };

fn floatBits(x: f64) u64 {
    return @bitCast(if (x == 0) @as(f64, 0) else x); // -0.0 and 0.0 are one value
}

/// A collection's metadata: key and value dictionaries plus one column per key.
pub const Meta = struct {
    key_ids: std.StringHashMapUnmanaged(u32) = .empty,
    key_names: std.ArrayListUnmanaged([]const u8) = .empty,
    columns: std.ArrayListUnmanaged(std.ArrayListUnmanaged(u32)) = .empty,
    /// Value id -> value. Id 0 is "the row has no such key".
    values: std.ArrayListUnmanaged(Val) = .empty,
    string_ids: std.StringHashMapUnmanaged(u32) = .empty,
    number_ids: std.AutoHashMapUnmanaged(NumKey, u32) = .empty,
    null_id: u32 = 0,
    other_id: u32 = 0,
    /// Length of every column.
    rows: usize = 0,
    string_bytes: usize = 0,

    pub fn deinit(self: *Meta, gpa: std.mem.Allocator) void {
        for (self.key_names.items) |name| gpa.free(name);
        for (self.columns.items) |*c| c.deinit(gpa);
        for (self.values.items) |v| {
            if (v.tag == .str) gpa.free(v.str);
        }
        self.key_ids.deinit(gpa);
        self.key_names.deinit(gpa);
        self.columns.deinit(gpa);
        self.values.deinit(gpa);
        self.string_ids.deinit(gpa);
        self.number_ids.deinit(gpa);
        self.* = .{};
    }

    pub fn lookupKey(self: *const Meta, name: []const u8) ?u32 {
        return self.key_ids.get(name);
    }

    pub fn column(self: *const Meta, key: u32) []const u32 {
        return self.columns.items[key].items;
    }

    pub fn value(self: *const Meta, id: u32) ?*const Val {
        return if (id == 0) null else &self.values.items[id];
    }

    fn internKey(self: *Meta, gpa: std.mem.Allocator, name: []const u8) error{OutOfMemory}!u32 {
        if (self.key_ids.get(name)) |id| return id;
        const owned = try gpa.dupe(u8, name);
        errdefer gpa.free(owned);
        var fresh: std.ArrayListUnmanaged(u32) = .empty;
        errdefer fresh.deinit(gpa);
        try fresh.appendNTimes(gpa, 0, self.rows);
        try self.key_names.ensureUnusedCapacity(gpa, 1);
        try self.columns.ensureUnusedCapacity(gpa, 1);
        const id: u32 = @intCast(self.key_names.items.len);
        try self.key_ids.put(gpa, owned, id);
        self.key_names.appendAssumeCapacity(owned);
        self.columns.appendAssumeCapacity(fresh);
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
        if (self.string_ids.get(s)) |id| return id;
        const owned = try gpa.dupe(u8, s);
        errdefer gpa.free(owned);
        try self.string_ids.ensureUnusedCapacity(gpa, 1);
        const time = stamp.classify(owned);
        const id = try self.newValue(gpa, .{ .tag = .str, .str = owned, .when = time.kind, .int = time.micros });
        self.string_ids.putAssumeCapacity(owned, id);
        self.string_bytes += owned.len;
        return id;
    }

    fn internNumber(self: *Meta, gpa: std.mem.Allocator, v: Val) error{OutOfMemory}!u32 {
        const key = NumKey{ .tag = v.tag, .bits = if (v.tag == .float) floatBits(v.num) else @bitCast(v.int) };
        if (self.number_ids.get(key)) |id| return id;
        try self.number_ids.ensureUnusedCapacity(gpa, 1);
        const id = try self.newValue(gpa, v);
        self.number_ids.putAssumeCapacity(key, id);
        return id;
    }

    /// Parse one metadata JSON object into (column, value id) pairs, adding
    /// any new key or value to the dictionaries. `pairs` grows in `scratch`.
    pub fn parse(
        self: *Meta,
        gpa: std.mem.Allocator,
        scratch: std.mem.Allocator,
        meta_json: []const u8,
        pairs: *std.ArrayListUnmanaged(Pair),
    ) Error!void {
        if (meta_json.len == 0) return;
        // Metadata is almost always a flat object of scalars, which can be read
        // token by token; everything else goes through the general parser,
        // whose verdict on what is and is not valid stays the only one.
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
        pairs: *std.ArrayListUnmanaged(Pair),
    ) error{OutOfMemory}!bool {
        var scanner = std.json.Scanner.initCompleteInput(scratch, meta_json);
        if ((try nextToken(&scanner, scratch) orelse return false) != .object_begin) return false;
        var fields: std.ArrayListUnmanaged(Field) = .empty;
        while (true) {
            const name = switch (try nextToken(&scanner, scratch) orelse return false) {
                .object_end => break,
                .string => |text| text,
                .allocated_string => |text| text,
                else => return false,
            };
            for (fields.items) |seen| {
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
            try fields.append(scratch, .{ .name = name, .scalar = scalar });
        }
        if ((try nextToken(&scanner, scratch) orelse return false) != .end_of_document) return false;

        try pairs.ensureUnusedCapacity(scratch, fields.items.len);
        for (fields.items) |field| {
            const key = try self.internKey(gpa, field.name);
            const val = self.internScalar(gpa, field.scalar) catch |e| switch (e) {
                error.OutOfMemory => return error.OutOfMemory,
                else => unreachable, // every number was checked above
            };
            pairs.appendAssumeCapacity(.{ .key = key, .val = val });
        }
        return true;
    }

    /// The next token, or null when the text is not valid JSON.
    fn nextToken(scanner: *std.json.Scanner, scratch: std.mem.Allocator) error{OutOfMemory}!?std.json.Token {
        return scanner.nextAlloc(scratch, .alloc_if_needed) catch |e| switch (e) {
            error.OutOfMemory => error.OutOfMemory,
            else => null,
        };
    }

    /// The id of one metadata value; a list or an object is `other`.
    fn internScalar(self: *Meta, gpa: std.mem.Allocator, scalar: std.json.Value) Error!u32 {
        return switch (scalar) {
            .null => blk: {
                if (self.null_id == 0) self.null_id = try self.newValue(gpa, .{ .tag = .null_ });
                break :blk self.null_id;
            },
            .bool => |b| try self.internNumber(gpa, .{
                .tag = .boolean,
                .int = @intFromBool(b),
                .num = if (b) 1 else 0,
            }),
            .integer => |i| try self.internNumber(gpa, .{ .tag = .int, .int = i, .num = @floatFromInt(i) }),
            .float => |x| try self.internNumber(gpa, .{ .tag = .float, .num = x }),
            .number_string => |text| try self.internNumber(gpa, .{
                .tag = .float,
                .num = std.fmt.parseFloat(f64, text) catch return error.BadMetadata,
            }),
            .string => |text| try self.internString(gpa, text),
            else => blk: {
                if (self.other_id == 0) self.other_id = try self.newValue(gpa, .{ .tag = .other });
                break :blk self.other_id;
            },
        };
    }

    fn parseTree(
        self: *Meta,
        gpa: std.mem.Allocator,
        scratch: std.mem.Allocator,
        meta_json: []const u8,
        pairs: *std.ArrayListUnmanaged(Pair),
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

    /// What `absorb` returns: for each key and value id of the other
    /// dictionary, its id in this one.
    pub const Remap = struct { keys: []const u32, values: []const u32 };

    /// How many strings, numbers and values a dictionary holds.
    pub const Size = struct { strings: usize = 0, numbers: usize = 0, values: usize = 0 };

    pub fn size(self: *const Meta) Size {
        return .{ .strings = self.string_ids.count(), .numbers = self.number_ids.count(), .values = self.values.items.len };
    }

    /// Make room for `more` in one step. Before several dictionaries are
    /// absorbed one after another, this is what keeps the tables from being
    /// rebuilt each time one of them outgrows the room the last one left.
    pub fn reserve(self: *Meta, gpa: std.mem.Allocator, more: Size) error{OutOfMemory}!void {
        try self.string_ids.ensureUnusedCapacity(gpa, @intCast(more.strings));
        try self.number_ids.ensureUnusedCapacity(gpa, @intCast(more.numbers));
        try self.values.ensureUnusedCapacity(gpa, more.values + 2);
    }

    /// Take in the keys and values of `other`, a dictionary filled by `parse`
    /// somewhere else (another thread, while a collection loads). A string
    /// this dictionary does not have yet moves over without being copied.
    /// The remap lives in `a`.
    pub fn absorb(self: *Meta, gpa: std.mem.Allocator, a: std.mem.Allocator, other: *Meta) error{OutOfMemory}!Remap {
        const keys = try a.alloc(u32, other.key_names.items.len);
        for (other.key_names.items, keys) |name, *key| key.* = try self.internKey(gpa, name);

        const values = try a.alloc(u32, @max(other.values.items.len, 1));
        values[0] = 0;
        // Nothing below can fail, and every value is looked up exactly once.
        try self.reserve(gpa, other.size());
        if (self.values.items.len == 0) self.values.appendAssumeCapacity(.{ .tag = .null_ }); // id 0
        for (other.values.items, 0..) |*v, id| {
            if (id == 0) continue;
            values[id] = switch (v.tag) {
                .null_ => blk: {
                    if (self.null_id == 0) self.null_id = self.newValueAssumeCapacity(.{ .tag = .null_ });
                    break :blk self.null_id;
                },
                .other => blk: {
                    if (self.other_id == 0) self.other_id = self.newValueAssumeCapacity(.{ .tag = .other });
                    break :blk self.other_id;
                },
                .boolean, .int, .float => blk: {
                    const key = NumKey{ .tag = v.tag, .bits = if (v.tag == .float) floatBits(v.num) else @bitCast(v.int) };
                    const seat = self.number_ids.getOrPutAssumeCapacity(key);
                    if (!seat.found_existing) seat.value_ptr.* = self.newValueAssumeCapacity(v.*);
                    break :blk seat.value_ptr.*;
                },
                .str => blk: {
                    const seat = self.string_ids.getOrPutAssumeCapacity(v.str);
                    if (seat.found_existing) break :blk seat.value_ptr.*;
                    seat.value_ptr.* = self.newValueAssumeCapacity(v.*);
                    self.string_bytes += v.str.len;
                    v.* = .{ .tag = .null_ }; // the bytes are this dictionary's now
                    break :blk seat.value_ptr.*;
                },
            };
        }
        return .{ .keys = keys, .values = values };
    }

    /// Give every column `n` empty rows, with room for `capacity`. For a
    /// dictionary that has keys but no rows yet.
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
        for (pairs) |p| self.columns.items[map.keys[p.key]].items[row] = map.values[p.val];
    }

    /// Make room so that `extra` calls to `appendRowAssumeCapacity` cannot fail.
    pub fn reserveRows(self: *Meta, gpa: std.mem.Allocator, extra: usize) error{OutOfMemory}!void {
        for (self.columns.items) |*c| try c.ensureUnusedCapacity(gpa, extra);
    }

    pub fn appendRowAssumeCapacity(self: *Meta, pairs: []const Pair) void {
        for (self.columns.items) |*c| c.appendAssumeCapacity(0);
        for (pairs) |p| self.columns.items[p.key].items[self.rows] = p.val;
        self.rows += 1;
    }

    pub fn setRow(self: *Meta, row: usize, pairs: []const Pair) void {
        for (self.columns.items) |*c| c.items[row] = 0;
        for (pairs) |p| self.columns.items[p.key].items[row] = p.val;
    }

    pub fn moveRow(self: *Meta, dst: usize, src: usize) void {
        for (self.columns.items) |*c| c.items[dst] = c.items[src];
    }

    pub fn truncateRows(self: *Meta, n: usize) void {
        for (self.columns.items) |*c| c.shrinkRetainingCapacity(n);
        self.rows = n;
    }

    pub fn bytes(self: *const Meta) usize {
        var total: usize = self.string_bytes + self.values.capacity * @sizeOf(Val);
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
    op: Op,
    /// eq / ne / in / nin: the value ids that equal the literal(s).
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
    var parts: std.ArrayListUnmanaged(Node) = .empty;
    var it = obj.iterator();
    while (it.next()) |e| {
        const key = e.key_ptr.*;
        const val = e.value_ptr.*;
        const is_and = std.mem.eql(u8, key, "$and");
        if (is_and or std.mem.eql(u8, key, "$or")) {
            var kids: std.ArrayListUnmanaged(Node) = .empty;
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
        const column: ?[]const u32 = if (m.lookupKey(key)) |id| m.column(id) else null;
        if (val == .object) {
            var ops = val.object.iterator();
            while (ops.next()) |oe| {
                const op = Op.parse(oe.key_ptr.*) orelse return error.UnsupportedFilter;
                var cmp = Cmp{ .column = column, .op = op };
                if (op == .in or op == .nin) {
                    var ids: std.ArrayListUnmanaged(u32) = .empty;
                    if (oe.value_ptr.* == .array) {
                        for (oe.value_ptr.array.items) |item| {
                            if (try resolve(arena, m, Lit.fromJson(item), &ids)) cmp.missing = true;
                        }
                    }
                    cmp.ids = ids.items;
                } else if (op.isMembership()) {
                    var ids: std.ArrayListUnmanaged(u32) = .empty;
                    cmp.missing = try resolve(arena, m, Lit.fromJson(oe.value_ptr.*), &ids);
                    cmp.ids = ids.items;
                } else {
                    cmp.lit = Lit.fromJson(oe.value_ptr.*);
                }
                try parts.append(arena, .{ .cmp = cmp });
            }
        } else {
            var ids: std.ArrayListUnmanaged(u32) = .empty;
            const missing = try resolve(arena, m, Lit.fromJson(val), &ids);
            try parts.append(arena, .{ .cmp = .{ .column = column, .op = .eq, .ids = ids.items, .missing = missing } });
        }
    }
    return .{ .all = parts.items };
}

/// Append the ids of every stored value equal to `lit`. Returns true when a
/// row without the key also equals it (only null does).
///
/// A number equals a stored boolean, int or float of the same value, so one
/// literal can resolve to up to three ids.
fn resolve(arena: std.mem.Allocator, meta: *const Meta, lit: Lit, ids: *std.ArrayListUnmanaged(u32)) error{OutOfMemory}!bool {
    switch (lit) {
        .null_ => {
            if (meta.null_id != 0) try ids.append(arena, meta.null_id);
            return true;
        },
        .str => |s| if (meta.string_ids.get(s)) |id| try ids.append(arena, id),
        .num => |n| {
            const as_int: ?i64 = n.i orelse blk: {
                if (n.f != @floor(n.f) or @abs(n.f) > 9.0e15) break :blk null;
                break :blk @intFromFloat(n.f);
            };
            if (as_int) |i| {
                if (meta.number_ids.get(.{ .tag = .int, .bits = @bitCast(i) })) |id| try ids.append(arena, id);
                if (i == 0 or i == 1) {
                    if (meta.number_ids.get(.{ .tag = .boolean, .bits = @bitCast(i) })) |id| try ids.append(arena, id);
                }
            }
            if (meta.number_ids.get(.{ .tag = .float, .bits = floatBits(n.f) })) |id| try ids.append(arena, id);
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

/// Evaluate a compiled `where` for every row at once: `mask[row]` becomes 1
/// where the row matches, 0 where it does not.
///
/// Equality on a column is a straight loop over contiguous u32 that the
/// compiler vectorizes, so a 100k-row filter costs tens of microseconds; the
/// row-at-a-time `matches` above walks the filter tree once per row instead.
/// A `doc_contains` node cannot be decided from metadata and is left as 1.
pub fn fillMask(arena: std.mem.Allocator, node: *const Node, meta: *const Meta, mask: []u8) error{OutOfMemory}!void {
    std.debug.assert(mask.len == meta.rows);
    switch (node.*) {
        .never => @memset(mask, 0),
        .doc_contains => @memset(mask, 1),
        .cmp => |*c| fillCmp(c, meta, mask),
        .all => |kids| {
            if (kids.len == 0) return @memset(mask, 1);
            try fillMask(arena, &kids[0], meta, mask);
            if (kids.len == 1) return;
            const tmp = try arena.alloc(u8, mask.len);
            for (kids[1..]) |*k| {
                try fillMask(arena, k, meta, tmp);
                for (mask, tmp) |*m, t| m.* &= t;
            }
        },
        .any => |kids| {
            if (kids.len == 0) return @memset(mask, 0);
            try fillMask(arena, &kids[0], meta, mask);
            if (kids.len == 1) return;
            const tmp = try arena.alloc(u8, mask.len);
            for (kids[1..]) |*k| {
                try fillMask(arena, k, meta, tmp);
                for (mask, tmp) |*m, t| m.* |= t;
            }
        },
    }
}

fn fillCmp(c: *const Cmp, meta: *const Meta, mask: []u8) void {
    if (!c.op.isMembership()) {
        for (mask, 0..) |*m, row| m.* = @intFromBool(evalCmp(c, meta, row));
        return;
    }
    if (c.column) |full| {
        const column = full[0..mask.len];
        if (c.ids.len == 1) {
            const id = c.ids[0];
            for (mask, column) |*m, v| m.* = @intFromBool(v == id);
        } else {
            @memset(mask, 0);
            for (c.ids) |id| {
                for (mask, column) |*m, v| m.* |= @intFromBool(v == id);
            }
        }
        if (c.missing) {
            for (mask, column) |*m, v| m.* |= @intFromBool(v == 0);
        }
    } else {
        @memset(mask, @intFromBool(c.missing));
    }
    if (c.op == .ne or c.op == .nin) {
        for (mask) |*m| m.* ^= 1;
    }
}

inline fn member(c: *const Cmp, id: u32) bool {
    if (id == 0) return c.missing;
    for (c.ids) |candidate| {
        if (candidate == id) return true;
    }
    return false;
}

fn evalCmp(c: *const Cmp, meta: *const Meta, row: usize) bool {
    const id: u32 = if (c.column) |column| column[row] else 0;
    return switch (c.op) {
        .eq, .in => member(c, id),
        .ne, .nin => !member(c, id),
        .contains => contains(meta.value(id), c.lit),
        .gt => order(meta.value(id), c.lit) == .gt,
        .gte => if (order(meta.value(id), c.lit)) |o| o != .lt else false,
        .lt => order(meta.value(id), c.lit) == .lt,
        .lte => if (order(meta.value(id), c.lit)) |o| o != .gt else false,
    };
}

fn order(value: ?*const Val, lit: Lit) ?std.math.Order {
    const v = value orelse return null;
    switch (v.tag) {
        .boolean, .int, .float => switch (lit) {
            .num => |n| return std.math.order(v.num, n.f),
            else => return null,
        },
        .str => switch (lit) {
            // Python orders str by code point; for UTF-8 that is byte order.
            .str => |s| return std.mem.order(u8, v.str, s),
            else => return null,
        },
        else => return null,
    }
}

/// `str(expected) in str(actual or "")`.
fn contains(value: ?*const Val, lit: Lit) bool {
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
    if (value) |v| {
        switch (v.tag) {
            .str => hay = v.str,
            .boolean, .int => if (v.int != 0) {
                hay = std.fmt.bufPrint(&hay_buf, "{d}", .{v.int}) catch return false;
            },
            .float => if (v.num != 0) {
                hay = std.fmt.bufPrint(&hay_buf, "{d}", .{v.num}) catch return false;
            },
            else => {},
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
            var pairs: std.ArrayListUnmanaged(Pair) = .empty;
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
    try testing.expectEqualSlices(u32, &.{ 0, rows.meta.string_ids.get("x").?, 0, 0 }, rows.meta.column(rows.meta.lookupKey("late").?));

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
    var pairs: std.ArrayListUnmanaged(Pair) = .empty;

    // Escapes in keys and values, numbers of every kind, nested values.
    try meta.parse(a, a, "{\"k\\u00e9y\":\"a\\nb\",\"big\":123456789012345678901234567890,\"neg\":-0.0,\"exp\":1e3," ++
        "\"list\":[1,{\"x\":null}],\"obj\":{\"y\":2}}", &pairs);
    try testing.expectEqual(@as(usize, 6), pairs.items.len);
    try testing.expectEqualStrings("a\nb", meta.value(pairs.items[0].val).?.str);
    try testing.expectEqual(pairs.items[0].key, meta.lookupKey("k\u{e9}y").?);
    try testing.expectEqual(Tag.float, meta.value(pairs.items[1].val).?.tag);
    try testing.expectEqual(@as(f64, 0), meta.value(pairs.items[2].val).?.num);
    try testing.expectEqual(@as(f64, 1000), meta.value(pairs.items[3].val).?.num);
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
    var staged: [rows.len]std.ArrayListUnmanaged(Pair) = @splat(.empty);
    for (rows, 0..) |text, r| {
        var pairs: std.ArrayListUnmanaged(Pair) = .empty;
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
    const at = merged.value(merged.string_ids.get("2026-01-02T03:04:05+00:00").?).?;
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
