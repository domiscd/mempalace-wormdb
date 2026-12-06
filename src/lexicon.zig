//! Lexical search inside the engine: MemPalace's tokenizer and Okapi BM25
//! over an inverted index the domain keeps next to the vectors.
//!
//! Tokens are the ones `mempalace.lexical.tokenize` produces: text is
//! lowercased, every run of two or more word characters (Python's `\w`) is a
//! token, and inside a run each stretch of Chinese or Japanese characters is
//! broken into overlapping character bigrams, plus the stretch itself when it
//! is longer than two. Two deliberate differences, neither visible outside
//! this file because documents and queries pass through the same code: a
//! final sigma is folded into the ordinary one, and a term is identified by a
//! 64-bit hash of its bytes.
//!
//! A posting is (row, term frequency, generation). Replacing or deleting a row
//! bumps the row's generation, which strands its old postings without anyone
//! having to find them; they are swept out once they outnumber the live ones.
//! Scoring is BM25 with the smoothed IDF the Python side uses, over the whole
//! collection: a `where` filter narrows which rows may be returned, not the
//! statistics.

const std = @import("std");
const tables = @import("unicode_tables.zig");

pub const K1: f64 = 1.5;
pub const B: f64 = 0.75;

/// A stored document that needed escaping starts with this, and then spells
/// `\`, NUL and lone surrogates as `\\`, `\0` and `\uXXXX`
/// (mempalace/stored_text.py). None of the three is a word character.
const ESCAPE_PREFIX = "\x01mpesc:";

// ---------------------------------------------------------------------------
// Characters
// ---------------------------------------------------------------------------

fn isWord(cp: u21) bool {
    if (cp < 0x80) return switch (cp) {
        '0'...'9', 'A'...'Z', 'a'...'z', '_' => true,
        else => false,
    };
    var lo: usize = 0;
    var hi: usize = tables.word_ranges.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const range = tables.word_ranges[mid];
        if (cp < range[0]) hi = mid else if (cp > range[1]) lo = mid + 1 else return true;
    }
    return false;
}

fn lower(cp: u21) u21 {
    if (cp < 0x80) return if (cp >= 'A' and cp <= 'Z') cp + 32 else cp;
    // Capital and final sigma both become the ordinary one.
    if (cp == 0x3A3 or cp == 0x3C2) return 0x3C3;
    var lo: usize = 0;
    var hi: usize = tables.lower_from.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const from = tables.lower_from[mid];
        if (cp < from) hi = mid else if (cp > from) lo = mid + 1 else return tables.lower_to[mid];
    }
    return cp;
}

/// For an ASCII word character, its lowercase form; 0 for every other byte.
const ascii_word: [256]u8 = blk: {
    var table: [256]u8 = @splat(0);
    for ('0'..'9' + 1) |c| table[c] = c;
    for ('a'..'z' + 1) |c| table[c] = c;
    for ('A'..'Z' + 1) |c| table[c] = c + 32;
    table['_'] = '_';
    break :blk table;
};

fn isCjk(cp: u21) bool {
    return switch (cp) {
        0x3040...0x30ff, 0x3400...0x4dbf, 0x4e00...0x9fff, 0xf900...0xfaff => true,
        else => false,
    };
}

// ---------------------------------------------------------------------------
// Tokenizer
// ---------------------------------------------------------------------------

/// Splits text into tokens. Holds only scratch space, reused between calls.
pub const Tokenizer = struct {
    run: std.ArrayListUnmanaged(u21) = .empty,
    bytes: std.ArrayListUnmanaged(u8) = .empty,

    pub fn deinit(self: *Tokenizer, a: std.mem.Allocator) void {
        self.run.deinit(a);
        self.bytes.deinit(a);
    }

    /// Calls `sink.token(bytes)` for each token of `text`, in order. The bytes
    /// are valid for the duration of the call.
    pub fn feed(self: *Tokenizer, a: std.mem.Allocator, text: []const u8, sink: anytype) !void {
        self.run.clearRetainingCapacity();
        const escaped = std.mem.startsWith(u8, text, ESCAPE_PREFIX);
        var i: usize = if (escaped) ESCAPE_PREFIX.len else 0;
        while (i < text.len) {
            const byte = text[i];
            if (byte < 0x80) {
                if (escaped and byte == '\\') {
                    try self.flush(a, sink);
                    i += if (i + 1 < text.len and text[i + 1] == 'u') 6 else 2;
                    continue;
                }
                // Most text is ASCII words between ASCII punctuation: such a
                // word is a token as it stands, with no need to decode it.
                if (self.run.items.len == 0 and ascii_word[byte] != 0) {
                    var end = i + 1;
                    while (end < text.len and ascii_word[text[end]] != 0) end += 1;
                    if (end == text.len or text[end] < 0x80) {
                        if (end - i >= 2) try self.emitAscii(a, text[i..end], sink);
                        i = end;
                        continue;
                    }
                    // Another script follows and may carry the word on.
                }
                i += 1;
                if (isWord(byte)) try self.run.append(a, lower(byte)) else try self.flush(a, sink);
                continue;
            }
            const len = std.unicode.utf8ByteSequenceLength(byte) catch 1;
            const cp: ?u21 = if (len > 1 and i + len <= text.len) std.unicode.utf8Decode(text[i..][0..len]) catch null else null;
            i += if (cp == null) 1 else len;
            const c = cp orelse {
                try self.flush(a, sink);
                continue;
            };
            if (c == 0x130) {
                // Lowercases to "i" plus a combining dot, which ends the word.
                try self.run.append(a, 'i');
                try self.flush(a, sink);
                continue;
            }
            const folded = lower(c);
            if (isWord(folded)) try self.run.append(a, folded) else try self.flush(a, sink);
        }
        try self.flush(a, sink);
    }

    /// End of a run of word characters: emit its tokens.
    fn flush(self: *Tokenizer, a: std.mem.Allocator, sink: anytype) !void {
        const run = self.run.items;
        defer self.run.clearRetainingCapacity();
        if (run.len < 2) return;
        var start: usize = 0;
        var i: usize = 0;
        while (i < run.len) {
            if (!isCjk(run[i])) {
                i += 1;
                continue;
            }
            var end = i + 1;
            while (end < run.len and isCjk(run[end])) end += 1;
            if (i > start) try self.emit(a, run[start..i], sink);
            if (end - i == 1) {
                try self.emit(a, run[i..end], sink);
            } else {
                for (i..end - 1) |k| try self.emit(a, run[k .. k + 2], sink);
                if (end - i > 2) try self.emit(a, run[i..end], sink);
            }
            start = end;
            i = end;
        }
        if (start < run.len) try self.emit(a, run[start..], sink);
    }

    fn emitAscii(self: *Tokenizer, a: std.mem.Allocator, word: []const u8, sink: anytype) !void {
        self.bytes.clearRetainingCapacity();
        try self.bytes.ensureTotalCapacity(a, word.len);
        const out = self.bytes.addManyAsSliceAssumeCapacity(word.len);
        for (word, out) |c, *o| o.* = ascii_word[c];
        try sink.token(out);
    }

    fn emit(self: *Tokenizer, a: std.mem.Allocator, cps: []const u21, sink: anytype) !void {
        self.bytes.clearRetainingCapacity();
        try self.bytes.ensureTotalCapacity(a, cps.len * 4);
        for (cps) |cp| {
            var buf: [4]u8 = undefined;
            const n = std.unicode.utf8Encode(cp, &buf) catch continue;
            self.bytes.appendSliceAssumeCapacity(buf[0..n]);
        }
        try sink.token(self.bytes.items);
    }
};

const HashSink = struct {
    a: std.mem.Allocator,
    out: *std.ArrayListUnmanaged(u64),

    pub fn token(self: *HashSink, bytes: []const u8) !void {
        try self.out.append(self.a, std.hash.Wyhash.hash(0, bytes));
    }
};

/// A document's terms as (hash, frequency), and how many tokens it has.
pub const Terms = struct {
    pairs: []const Pair = &.{},
    tokens: u32 = 0,

    pub const Pair = struct { hash: u64, tf: u16 };
};

/// Working space for `termsOf`, reused from one document to the next.
pub const Scratch = struct {
    tok: Tokenizer = .{},
    hashes: std.ArrayListUnmanaged(u64) = .empty,
    pairs: std.ArrayListUnmanaged(Terms.Pair) = .empty,

    pub fn deinit(self: *Scratch, a: std.mem.Allocator) void {
        self.tok.deinit(a);
        self.hashes.deinit(a);
        self.pairs.deinit(a);
    }
};

/// Tokenize `doc` into its term frequencies. The result is valid until the
/// next call with the same `scratch`, which grows in `a`.
pub fn termsOf(a: std.mem.Allocator, scratch: *Scratch, doc: []const u8) !Terms {
    const hashes = &scratch.hashes;
    hashes.clearRetainingCapacity();
    var sink = HashSink{ .a = a, .out = hashes };
    try scratch.tok.feed(a, doc, &sink);
    const all = hashes.items;
    if (all.len == 0) return .{};
    std.sort.pdq(u64, all, {}, std.sort.asc(u64));
    const pairs = &scratch.pairs;
    pairs.clearRetainingCapacity();
    try pairs.ensureTotalCapacity(a, all.len);
    var i: usize = 0;
    while (i < all.len) {
        var j = i + 1;
        while (j < all.len and all[j] == all[i]) j += 1;
        pairs.appendAssumeCapacity(.{ .hash = all[i], .tf = @intCast(@min(j - i, std.math.maxInt(u16))) });
        i = j;
    }
    return .{ .pairs = pairs.items, .tokens = @intCast(@min(all.len, std.math.maxInt(u32))) };
}

// ---------------------------------------------------------------------------
// Index
// ---------------------------------------------------------------------------

pub const Posting = extern struct { row: u32, tf: u16, gen: u16 };

const RowInfo = struct {
    /// Tokens in the row's document.
    len: u32 = 0,
    /// Distinct terms, which is how many live postings name the row.
    terms: u32 = 0,
    /// What the row's live postings carry.
    gen: u16 = 0,
};

pub const Scored = struct { score: f64, row: u32 };

/// In a renumbering, the new number of a row that no longer exists.
pub const GONE: u32 = std.math.maxInt(u32);

/// True when `x` ranks below `y`: lower score, or the later row on a tie.
fn worse(x: Scored, y: Scored) bool {
    return x.score < y.score or (x.score == y.score and x.row > y.row);
}

fn better(_: void, x: Scored, y: Scored) bool {
    return worse(y, x);
}

/// The terms are kept in this many separate tables, chosen by the top bits of
/// a term's hash, so that a whole collection can be indexed by several threads
/// at once: each table is built by one of them (`Builder`).
pub const PARTS = 64;

fn partOf(hash: u64) usize {
    return @intCast(hash >> 58);
}

const Part = struct {
    terms: std.AutoHashMapUnmanaged(u64, u32) = .empty,
    postings: std.ArrayListUnmanaged(std.ArrayListUnmanaged(Posting)) = .empty,
};

pub const Index = struct {
    /// Built from the stored documents, in the background once a collection
    /// has loaded or by the first search that finds it missing; kept current
    /// by writes from then on.
    ready: bool = false,
    parts: [PARTS]Part = @splat(.{}),
    rows: std.ArrayListUnmanaged(RowInfo) = .empty,
    total_len: u64 = 0,
    live: u64 = 0,
    stale: u64 = 0,

    pub fn clear(self: *Index, gpa: std.mem.Allocator) void {
        for (&self.parts) |*part| {
            for (part.postings.items) |*list| list.deinit(gpa);
            part.postings.deinit(gpa);
            part.terms.deinit(gpa);
        }
        self.rows.deinit(gpa);
        self.* = .{};
    }

    /// Distinct terms.
    pub fn termCount(self: *const Index) usize {
        var total: usize = 0;
        for (&self.parts) |*part| total += part.terms.count();
        return total;
    }

    /// Record `terms` as the document of `row`, replacing what was there.
    pub fn set(self: *Index, gpa: std.mem.Allocator, row: u32, terms: Terms) !void {
        if (row >= self.rows.items.len) try self.rows.appendNTimes(gpa, .{}, row + 1 - self.rows.items.len);
        self.remove(row);
        const info = &self.rows.items[row];
        var added: u32 = 0;
        // A failure part way leaves the row empty rather than half indexed.
        errdefer {
            self.live += added;
            info.terms = added;
            self.remove(row);
        }
        for (terms.pairs) |pair| {
            const part = &self.parts[partOf(pair.hash)];
            try part.postings.ensureUnusedCapacity(gpa, 1);
            const entry = try part.terms.getOrPut(gpa, pair.hash);
            if (!entry.found_existing) {
                entry.value_ptr.* = @intCast(part.postings.items.len);
                part.postings.appendAssumeCapacity(.empty);
            }
            try part.postings.items[entry.value_ptr.*].append(gpa, .{ .row = row, .tf = pair.tf, .gen = info.gen });
            added += 1;
        }
        info.len = terms.tokens;
        info.terms = added;
        self.total_len += terms.tokens;
        self.live += added;
    }

    /// Forget the document of `row`. Its postings stay behind, out of date.
    pub fn remove(self: *Index, row: u32) void {
        if (row >= self.rows.items.len) return;
        const info = &self.rows.items[row];
        if (info.terms == 0 and info.len == 0) return;
        self.total_len -= info.len;
        self.live -= info.terms;
        self.stale += info.terms;
        info.* = .{ .gen = info.gen +% 1 };
        // A generation that wrapped could come to match postings left from its
        // last time around, so those go now rather than when they pile up.
        if (info.gen == 0 or (self.stale > 1024 and self.stale > self.live)) self.sweep(null);
    }

    /// Drop out-of-date postings. With `moved`, also give the rest their rows'
    /// new numbers.
    fn sweep(self: *Index, moved: ?[]const u32) void {
        const rows = self.rows.items;
        for (&self.parts) |*part| {
            for (part.postings.items) |*list| {
                var kept: usize = 0;
                for (list.items) |p| {
                    if (rows[p.row].gen != p.gen or rows[p.row].terms == 0) continue;
                    list.items[kept] = if (moved) |m| .{ .row = m[p.row], .tf = p.tf, .gen = p.gen } else p;
                    kept += 1;
                }
                list.shrinkRetainingCapacity(kept);
            }
        }
        self.stale = 0;
    }

    /// The collection squeezed out its deleted rows, keeping the order of the
    /// rest: `moved[old]` is a surviving row's new number and `GONE` for a
    /// deleted one, `count` how many survive.
    pub fn renumber(self: *Index, moved: []const u32, count: usize) void {
        const rows = self.rows.items;
        // Whatever a deleted row still held goes with it.
        for (rows, 0..) |info, old| {
            if (moved[old] == GONE and (info.terms != 0 or info.len != 0)) self.remove(@intCast(old));
        }
        self.sweep(moved[0..rows.len]);
        for (rows, 0..) |info, old| {
            if (moved[old] != GONE) rows[moved[old]] = info;
        }
        if (count < rows.len) self.rows.shrinkRetainingCapacity(count);
    }

    pub fn bytes(self: *const Index) usize {
        var total: usize = self.rows.capacity * @sizeOf(RowInfo);
        for (&self.parts) |*part| {
            total += part.terms.capacity() * 12 + part.postings.capacity * @sizeOf(std.ArrayListUnmanaged(Posting));
            for (part.postings.items) |list| total += list.capacity * @sizeOf(Posting);
        }
        return total;
    }

    /// The `keep` best rows for `query`, best first. `docs` is the number of
    /// live rows in the collection and `row_count` its row slots; `mask`, when
    /// given, is nonzero for the rows that may be returned.
    pub fn search(
        self: *const Index,
        a: std.mem.Allocator,
        query: []const u8,
        row_count: usize,
        docs: u64,
        mask: ?[]const u8,
        keep: usize,
    ) ![]Scored {
        if (docs == 0 or self.total_len == 0 or keep == 0) return &.{};
        var scratch: Scratch = .{};
        const terms = try termsOf(a, &scratch, query);
        if (terms.pairs.len == 0) return &.{};

        const n: f64 = @floatFromInt(docs);
        const avgdl = @as(f64, @floatFromInt(self.total_len)) / n;
        const rows = self.rows.items;
        const scores = try a.alloc(f64, row_count);
        @memset(scores, 0);
        var touched: std.ArrayListUnmanaged(u32) = .empty;

        for (terms.pairs) |pair| {
            const part = &self.parts[partOf(pair.hash)];
            const list = part.postings.items[part.terms.get(pair.hash) orelse continue].items;
            var df: u64 = 0;
            for (list) |p| df += @intFromBool(rows[p.row].gen == p.gen and rows[p.row].terms != 0);
            if (df == 0) continue;
            const d: f64 = @floatFromInt(df);
            const idf = @log((n - d + 0.5) / (d + 0.5) + 1.0);
            for (list) |p| {
                const info = rows[p.row];
                if (info.gen != p.gen or info.terms == 0) continue;
                if (mask) |m| {
                    if (m[p.row] == 0) continue;
                }
                const tf: f64 = @floatFromInt(p.tf);
                const dl: f64 = @floatFromInt(info.len);
                if (scores[p.row] == 0) try touched.append(a, p.row);
                scores[p.row] += idf * tf * (K1 + 1) / (tf + K1 * (1 - B + B * dl / avgdl));
            }
        }

        // Bounded heap whose root is the worst hit kept so far.
        const heap = try a.alloc(Scored, @min(keep, touched.items.len));
        var len: usize = 0;
        for (touched.items) |row| {
            const hit = Scored{ .score = scores[row], .row = row };
            if (len < heap.len) {
                var i = len;
                len += 1;
                heap[i] = hit;
                while (i > 0) {
                    const parent = (i - 1) / 2;
                    if (!worse(heap[i], heap[parent])) break;
                    std.mem.swap(Scored, &heap[i], &heap[parent]);
                    i = parent;
                }
            } else if (worse(heap[0], hit)) {
                heap[0] = hit;
                var i: usize = 0;
                while (true) {
                    var m = i;
                    const l = 2 * i + 1;
                    const r = l + 1;
                    if (l < len and worse(heap[l], heap[m])) m = l;
                    if (r < len and worse(heap[r], heap[m])) m = r;
                    if (m == i) break;
                    std.mem.swap(Scored, &heap[i], &heap[m]);
                    i = m;
                }
            }
        }
        std.sort.heap(Scored, heap[0..len], {}, better);
        return heap[0..len];
    }
};

// ---------------------------------------------------------------------------
// Building a whole index at once
// ---------------------------------------------------------------------------

/// Indexes many rows on several threads. Each thread tokenizes documents into
/// its own slot (`add`); then each of the index's tables is put together by
/// one thread from what every slot holds for it (`finishPart`); `finish` hands
/// over the rest. The result is the index `set` would have built row by row.
pub const Builder = struct {
    slots: []Slot,
    rows: []RowInfo,

    const Seen = struct { hash: u64, row: u32, tf: u16 };

    const Slot = struct {
        scratch: Scratch align(64) = .{},
        /// What this thread has seen, by the table it belongs to.
        seen: [PARTS]std.ArrayListUnmanaged(Seen) = @splat(.empty),
        total_len: u64 = 0,
        live: u64 = 0,
    };

    pub fn init(gpa: std.mem.Allocator, slot_count: usize, row_count: usize) !Builder {
        const slots = try gpa.alloc(Slot, slot_count);
        errdefer gpa.free(slots);
        for (slots) |*slot| slot.* = .{};
        const rows = try gpa.alloc(RowInfo, row_count);
        @memset(rows, .{});
        return .{ .slots = slots, .rows = rows };
    }

    pub fn deinit(self: *Builder, gpa: std.mem.Allocator) void {
        for (self.slots) |*slot| {
            slot.scratch.deinit(gpa);
            for (&slot.seen) |*list| list.deinit(gpa);
        }
        gpa.free(self.slots);
        gpa.free(self.rows);
        self.* = undefined;
    }

    /// The thread that owns `slot` indexes the document of `row`. Each row at
    /// most once, in any order.
    pub fn add(self: *Builder, gpa: std.mem.Allocator, slot_no: usize, row: u32, doc: []const u8) !void {
        const slot = &self.slots[slot_no];
        const terms = try termsOf(gpa, &slot.scratch, doc);
        for (terms.pairs) |pair| {
            try slot.seen[partOf(pair.hash)].append(gpa, .{ .hash = pair.hash, .row = row, .tf = pair.tf });
        }
        self.rows[row] = .{ .len = terms.tokens, .terms = @intCast(terms.pairs.len) };
        slot.total_len += terms.tokens;
        slot.live += terms.pairs.len;
    }

    /// Build table `part` of `index`. Safe to call for different tables from
    /// different threads once every `add` has returned.
    pub fn finishPart(self: *Builder, gpa: std.mem.Allocator, index: *Index, part_no: usize) !void {
        var count: usize = 0;
        for (self.slots) |*slot| count += slot.seen[part_no].items.len;
        if (count == 0) return;
        const all = try gpa.alloc(Seen, count);
        defer gpa.free(all);
        var at: usize = 0;
        for (self.slots) |*slot| {
            const mine = slot.seen[part_no].items;
            @memcpy(all[at..][0..mine.len], mine);
            at += mine.len;
            slot.seen[part_no].clearAndFree(gpa);
        }
        // By term, and within a term by row, as row-by-row indexing leaves them.
        std.sort.pdq(Seen, all, {}, struct {
            fn lessThan(_: void, x: Seen, y: Seen) bool {
                return x.hash < y.hash or (x.hash == y.hash and x.row < y.row);
            }
        }.lessThan);
        var distinct: usize = 1;
        for (all[1..], all[0 .. all.len - 1]) |next, prev| distinct += @intFromBool(next.hash != prev.hash);

        const part = &index.parts[part_no];
        try part.terms.ensureTotalCapacity(gpa, @intCast(distinct));
        try part.postings.ensureTotalCapacityPrecise(gpa, distinct);
        var i: usize = 0;
        while (i < all.len) {
            var j = i + 1;
            while (j < all.len and all[j].hash == all[i].hash) j += 1;
            var list: std.ArrayListUnmanaged(Posting) = .empty;
            try list.ensureTotalCapacityPrecise(gpa, j - i);
            for (all[i..j]) |seen| list.appendAssumeCapacity(.{ .row = seen.row, .tf = seen.tf, .gen = 0 });
            part.terms.putAssumeCapacityNoClobber(all[i].hash, @intCast(part.postings.items.len));
            part.postings.appendAssumeCapacity(list);
            i = j;
        }
    }

    /// After every table: the per-row figures and the totals. `index` is
    /// complete, though not yet marked ready.
    pub fn finish(self: *Builder, gpa: std.mem.Allocator, index: *Index) !void {
        try index.rows.appendSlice(gpa, self.rows);
        for (self.slots) |*slot| {
            index.total_len += slot.total_len;
            index.live += slot.live;
        }
    }
};

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

const testing = std.testing;

const JoinSink = struct {
    a: std.mem.Allocator,
    out: std.ArrayListUnmanaged(u8) = .empty,

    pub fn token(self: *JoinSink, bytes: []const u8) !void {
        try self.out.appendSlice(self.a, bytes);
        try self.out.append(self.a, '\n');
    }
};

/// The tokens of `text`, each followed by a newline. For checking the
/// tokenizer against the Python one.
pub fn tokenLines(a: std.mem.Allocator, text: []const u8) ![]const u8 {
    var tok: Tokenizer = .{};
    defer tok.deinit(a);
    var sink = JoinSink{ .a = a };
    try tok.feed(a, text, &sink);
    return sink.out.items;
}

fn expectTokens(expected: []const u8, text: []const u8) !void {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const lines = try arena.allocator().dupe(u8, try tokenLines(arena.allocator(), text));
    for (lines) |*c| {
        if (c.* == '\n') c.* = '|';
    }
    try testing.expectEqualStrings(expected, std.mem.trimEnd(u8, lines, "|"));
}

test "tokens are lowercased runs of two or more word characters" {
    try expectTokens("the|quick_brown|fox|42|x1", "The Quick_Brown fox, a 42 x1!");
    try expectTokens("", "a b c - . !");
    try expectTokens("héllo|wörld|straße|ñandú", "Héllo WÖRLD—Straße “Ñandú”");
    try expectTokens("привет|мир", "Привет, МИР");
    // Not word characters: combining marks, punctuation from other scripts, a no-break space.
    try expectTokens("ab|cd", "ab\u{00a0}cd");
    try expectTokens("ab|cd", "ab\u{0301}cd");
    try expectTokens("stanbul", "İstanbul");
    // A final sigma is the same letter as any other.
    try expectTokens("οδοσ|σοφόσ", "ΟΔΟΣ σοφός");
}

test "Chinese and Japanese runs become bigrams, with the run when it is longer than two" {
    try expectTokens("日本|本語|日本語", "日本語");
    try expectTokens("東京", "東京");
    try expectTokens("ab|日", "ab日");
    try expectTokens("a|日本|b", "a日本b");
    try expectTokens("", "日");
    try expectTokens("かな|なカ|カナ|かなカナ|mix", "かなカナ mix");
}

test "an escaped stored document is read through its escapes" {
    try expectTokens("left|right|tail", "\x01mpesc:left\\0right\\uDC80tail");
    try expectTokens("ab|cd", "\x01mpesc:ab\\\\cd");
    try expectTokens("mpesc|plain", "mpesc: plain");
}

test "ASCII words next to other scripts read the same as anywhere else" {
    try expectTokens("naïve|café|ab|çd|x1_y|zz", "naïve CAFÉ ab-çd x1_y a zz");
    try expectTokens("abc|日本|本語|日本語", "ABC日本語");
    try expectTokens("abcé", "ABCé"); // one word: the ASCII part stays in it
    try expectTokens("ab|éé|cd", "ab é éé cd");
    try expectTokens("ab", "a ab");
    try expectTokens("tail", "\x01mpesc:a\\0tail");
    try expectTokens("ab|cd", "AB\x7fCD");
}

test "invalid UTF-8 breaks a word instead of failing" {
    try expectTokens("ab|cd", "ab\xffcd");
    try expectTokens("ab", "ab\xe6\x97");
}

fn addDoc(index: *Index, a: std.mem.Allocator, row: u32, doc: []const u8) !void {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var scratch: Scratch = .{};
    try index.set(a, row, try termsOf(arena.allocator(), &scratch, doc));
}

test "BM25 ranks like the Python reference" {
    var index: Index = .{};
    defer index.clear(testing.allocator);
    const docs = [_][]const u8{
        "the quick brown fox jumps over the lazy dog",
        "a quick reminder about the auth migration",
        "",
        "fox fox fox",
        "nothing in common with the query at all here",
    };
    for (docs, 0..) |doc, row| try addDoc(&index, testing.allocator, @intCast(row), doc);

    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const hits = try index.search(arena.allocator(), "Quick FOX", docs.len, docs.len, null, 10);
    // mempalace.lexical.bm25_scores("Quick FOX", docs)
    try testing.expectEqual(@as(usize, 3), hits.len);
    try testing.expectEqual(@as(u32, 3), hits[0].row);
    try testing.expectApproxEqAbs(@as(f64, 1.6415038825385622), hits[0].score, 1e-12);
    try testing.expectEqual(@as(u32, 0), hits[1].row);
    try testing.expectApproxEqAbs(@as(f64, 1.3468749805444615), hits[1].score, 1e-12);
    try testing.expectEqual(@as(u32, 1), hits[2].row);
    try testing.expectApproxEqAbs(@as(f64, 0.8337797498608571), hits[2].score, 1e-12);

    // A mask narrows the rows returned, and `keep` cuts from the bottom.
    const masked = try index.search(arena.allocator(), "quick fox", docs.len, docs.len, &.{ 1, 1, 1, 0, 1 }, 1);
    try testing.expectEqual(@as(usize, 1), masked.len);
    try testing.expectEqual(@as(u32, 0), masked[0].row);
    try testing.expectEqual(@as(usize, 0), (try index.search(arena.allocator(), "zebra !", docs.len, docs.len, null, 5)).len);
}

test "replacing and deleting rows keeps the statistics exact" {
    var index: Index = .{};
    defer index.clear(testing.allocator);
    var fresh: Index = .{};
    defer fresh.clear(testing.allocator);
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // Churn one index hard enough to sweep; build the other from the end state.
    const words = [_][]const u8{ "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta" };
    const n_rows = 64;
    var final: [n_rows][]const u8 = @splat("");
    var prng = std.Random.DefaultPrng.init(5);
    const random = prng.random();
    for (0..4000) |_| {
        const row = random.uintLessThan(u32, n_rows);
        if (random.uintLessThan(u8, 5) == 0) {
            index.remove(row);
            final[row] = "";
            continue;
        }
        var doc: std.ArrayListUnmanaged(u8) = .empty;
        for (0..random.intRangeAtMost(usize, 1, 12)) |_| {
            try doc.appendSlice(a, words[random.uintLessThan(usize, words.len)]);
            try doc.append(a, ' ');
        }
        try addDoc(&index, testing.allocator, row, doc.items);
        final[row] = doc.items;
    }
    for (final, 0..) |doc, row| try addDoc(&fresh, testing.allocator, @intCast(row), doc);
    try testing.expectEqual(fresh.total_len, index.total_len);
    try testing.expectEqual(fresh.live, index.live);

    for ([_][]const u8{ "alpha", "gamma theta", "zeta eta beta" }) |query| {
        const got = try index.search(a, query, n_rows, n_rows, null, n_rows);
        const want = try fresh.search(a, query, n_rows, n_rows, null, n_rows);
        try testing.expectEqual(want.len, got.len);
        for (want, got) |w, g| {
            try testing.expectEqual(w.row, g.row);
            try testing.expectEqual(w.score, g.score);
        }
    }

    // Squeeze out every other row, as the collection does when it compacts.
    var moved: [n_rows]u32 = undefined;
    var count: u32 = 0;
    for (0..n_rows) |row| {
        // Odd rows go; every fourth of them still holds its document when they do.
        if (row % 2 == 1 and row % 8 != 1) index.remove(@intCast(row));
        moved[row] = if (row % 2 == 0) count else GONE;
        if (row % 2 == 0) count += 1;
    }
    index.renumber(&moved, count);
    var half: Index = .{};
    defer half.clear(testing.allocator);
    for (0..n_rows / 2) |row| try addDoc(&half, testing.allocator, @intCast(row), final[row * 2]);
    try testing.expectEqual(half.total_len, index.total_len);
    try testing.expectEqual(half.live, index.live);
    try testing.expectEqual(@as(u64, 0), index.stale);
    const got = try index.search(a, "delta epsilon", count, count, null, n_rows);
    const want = try half.search(a, "delta epsilon", count, count, null, n_rows);
    try testing.expectEqual(want.len, got.len);
    for (want, got) |w, g| {
        try testing.expectEqual(w.row, g.row);
        try testing.expectEqual(w.score, g.score);
    }
}

test "an index built at once is the index built row by row" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const words = [_][]const u8{ "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "日本語", "naïve" };
    const n_rows = 300;
    var docs: [n_rows][]const u8 = undefined;
    var prng = std.Random.DefaultPrng.init(11);
    const random = prng.random();
    for (&docs, 0..) |*doc, row| {
        var text: std.ArrayListUnmanaged(u8) = .empty;
        // Every seventh row has no document, as a deleted row has none.
        if (row % 7 != 3) {
            for (0..random.intRangeAtMost(usize, 1, 20)) |_| {
                try text.print(a, "{s} w{d} ", .{ words[random.uintLessThan(usize, words.len)], random.uintLessThan(u32, 40) });
            }
        }
        doc.* = text.items;
    }

    var one_by_one: Index = .{};
    defer one_by_one.clear(testing.allocator);
    for (docs, 0..) |doc, row| try addDoc(&one_by_one, testing.allocator, @intCast(row), doc);

    // Three slots take the rows in turn, out of order.
    var at_once: Index = .{};
    defer at_once.clear(testing.allocator);
    var builder = try Builder.init(testing.allocator, 3, n_rows);
    defer builder.deinit(testing.allocator);
    for (0..n_rows) |k| {
        const row = n_rows - 1 - k;
        if (docs[row].len > 0) try builder.add(testing.allocator, row % 3, @intCast(row), docs[row]);
    }
    for (0..PARTS) |part| try builder.finishPart(testing.allocator, &at_once, part);
    try builder.finish(testing.allocator, &at_once);

    try testing.expectEqual(one_by_one.total_len, at_once.total_len);
    try testing.expectEqual(one_by_one.live, at_once.live);
    try testing.expectEqual(one_by_one.termCount(), at_once.termCount());
    for ([_][]const u8{ "alpha", "gamma w3", "日本語 naïve theta", "w1 w2 w39 zeta", "nothing" }) |query| {
        const want = try one_by_one.search(a, query, n_rows, n_rows, null, n_rows);
        const got = try at_once.search(a, query, n_rows, n_rows, null, n_rows);
        try testing.expectEqual(want.len, got.len);
        for (want, got) |w, g| {
            try testing.expectEqual(w.row, g.row);
            try testing.expectEqual(w.score, g.score);
        }
    }

    // And it takes writes afterwards like any other.
    try addDoc(&at_once, testing.allocator, 5, "zebra zebra alpha");
    try addDoc(&one_by_one, testing.allocator, 5, "zebra zebra alpha");
    at_once.remove(9);
    one_by_one.remove(9);
    const want = try one_by_one.search(a, "zebra alpha", n_rows, n_rows, null, 10);
    const got = try at_once.search(a, "zebra alpha", n_rows, n_rows, null, 10);
    try testing.expectEqual(want.len, got.len);
    for (want, got) |w, g| {
        try testing.expectEqual(w.row, g.row);
        try testing.expectEqual(w.score, g.score);
    }
}

test "a row rewritten past the generation limit matches only its current document" {
    var index: Index = .{};
    defer index.clear(testing.allocator);
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var scratch: Scratch = .{};

    // Enough live postings that the churn below never outnumbers them: the
    // only sweep is the one the wrap itself asks for.
    var doc: std.ArrayListUnmanaged(u8) = .empty;
    for (0..64) |w| try doc.print(a, "w{d} ", .{w});
    for (0..1200) |row| try index.set(testing.allocator, @intCast(row), try termsOf(a, &scratch, doc.items));

    const churned: u32 = 1200;
    for (0..std.math.maxInt(u16) + 10) |_| {
        try index.set(testing.allocator, churned, try termsOf(a, &scratch, "zz"));
    }
    const hits = try index.search(a, "zz", churned + 1, churned + 1, null, 10);
    try testing.expectEqual(@as(usize, 1), hits.len);
    try testing.expectEqual(churned, hits[0].row);

    var fresh: Index = .{};
    defer fresh.clear(testing.allocator);
    for (0..1200) |row| try fresh.set(testing.allocator, @intCast(row), try termsOf(a, &scratch, doc.items));
    try fresh.set(testing.allocator, churned, try termsOf(a, &scratch, "zz"));
    const want = try fresh.search(a, "zz", churned + 1, churned + 1, null, 10);
    try testing.expectEqual(want[0].score, hits[0].score);
}
