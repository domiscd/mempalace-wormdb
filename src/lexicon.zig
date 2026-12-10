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
    run: std.ArrayList(u21) = .empty,
    bytes: std.ArrayList(u8) = .empty,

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
    out: *std.ArrayList(u64),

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
    hashes: std.ArrayList(u64) = .empty,
    pairs: std.ArrayList(Terms.Pair) = .empty,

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

const BLOCK_SIZE: usize = 128;

/// Per-block exact upper bound summary (12 bytes per 128 postings).
/// Because BM25(tf, dl) is strictly increasing in `tf` and strictly decreasing in `dl`,
/// and a row's `dl` never changes without bumping its `gen`, `(max_tf, min_dl)` yields
/// a valid upper bound for any `avgdl` and `N`.
const BlockMax = struct {
    last_row: u32,
    min_dl: u32,
    max_tf: u16,
};

const TermList = struct {
    postings: std.ArrayList(Posting) = .empty,
    /// Multi-block skip table — ONLY heap-allocated when `postings.len > BLOCK_SIZE`
    /// (>95% of terms have <= 128 postings and use the inline `single` block with 0 extra mallocs!).
    blocks: std.ArrayList(BlockMax) = .empty,
    single: BlockMax = .{ .last_row = 0, .min_dl = std.math.maxInt(u32), .max_tf = 0 },
    /// True while `postings` is strictly ascending by `row` and `single`/`blocks` cover all postings.
    sorted: bool = true,

    fn deinit(self: *TermList, gpa: std.mem.Allocator) void {
        self.postings.deinit(gpa);
        self.blocks.deinit(gpa);
    }

    inline fn blockSlice(self: *const TermList) []const BlockMax {
        if (self.blocks.items.len > 0) return self.blocks.items;
        return if (self.postings.items.len > 0 and self.sorted) @as(*const [1]BlockMax, &self.single) else &.{};
    }

    fn appendPosting(self: *TermList, gpa: std.mem.Allocator, p: Posting, doc_len: u32) !void {
        const prev_len = self.postings.items.len;
        if (prev_len > 0 and p.row <= self.postings.items[prev_len - 1].row) {
            self.sorted = false;
            self.blocks.clearRetainingCapacity();
        }
        try self.postings.append(gpa, p);
        if (self.sorted) {
            if (prev_len < BLOCK_SIZE) {
                self.single.last_row = p.row;
                if (doc_len < self.single.min_dl) self.single.min_dl = doc_len;
                if (p.tf > self.single.max_tf) self.single.max_tf = p.tf;
            } else {
                if (self.blocks.items.len == 0) {
                    try self.blocks.append(gpa, self.single);
                }
                const blk_idx = prev_len / BLOCK_SIZE;
                if (blk_idx == self.blocks.items.len) {
                    try self.blocks.append(gpa, .{ .last_row = p.row, .min_dl = doc_len, .max_tf = p.tf });
                } else {
                    const blk = &self.blocks.items[blk_idx];
                    blk.last_row = p.row;
                    if (doc_len < blk.min_dl) blk.min_dl = doc_len;
                    if (p.tf > blk.max_tf) blk.max_tf = p.tf;
                }
            }
        }
    }

    fn rebuildBlocks(self: *TermList, gpa: std.mem.Allocator, rows: []const RowInfo) void {
        self.blocks.clearRetainingCapacity();
        self.single = .{ .last_row = 0, .min_dl = std.math.maxInt(u32), .max_tf = 0 };
        const items = self.postings.items;
        if (items.len == 0) {
            self.sorted = true;
            return;
        }
        if (!self.sorted) {
            std.sort.pdq(Posting, items, {}, struct {
                fn lessThan(_: void, a: Posting, b: Posting) bool {
                    return a.row < b.row;
                }
            }.lessThan);
            self.sorted = true;
        }
        if (items.len <= BLOCK_SIZE) {
            var max_tf: u16 = 0;
            var min_dl: u32 = std.math.maxInt(u32);
            for (items) |p| {
                if (p.tf > max_tf) max_tf = p.tf;
                const dl = rows[p.row].len;
                if (dl < min_dl) min_dl = dl;
            }
            self.single = .{
                .last_row = items[items.len - 1].row,
                .min_dl = min_dl,
                .max_tf = max_tf,
            };
            return;
        }
        const n_blocks = (items.len + BLOCK_SIZE - 1) / BLOCK_SIZE;
        self.blocks.ensureTotalCapacityPrecise(gpa, n_blocks) catch {
            self.sorted = false;
            return;
        };
        var i: usize = 0;
        while (i < items.len) : (i += BLOCK_SIZE) {
            const end = @min(i + BLOCK_SIZE, items.len);
            var max_tf: u16 = 0;
            var min_dl: u32 = std.math.maxInt(u32);
            for (items[i..end]) |p| {
                if (p.tf > max_tf) max_tf = p.tf;
                const dl = rows[p.row].len;
                if (dl < min_dl) min_dl = dl;
            }
            self.blocks.appendAssumeCapacity(.{
                .last_row = items[end - 1].row,
                .min_dl = min_dl,
                .max_tf = max_tf,
            });
        }
    }
};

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
    postings: std.ArrayList(TermList) = .empty,
};

const ScoredHeap = struct {
    items: []Scored,
    len: usize = 0,

    inline fn full(self: *const ScoredHeap) bool {
        return self.len == self.items.len;
    }

    inline fn threshold(self: *const ScoredHeap) f64 {
        return if (self.len == self.items.len) self.items[0].score else 0.0;
    }

    inline fn offer(self: *ScoredHeap, hit: Scored) void {
        const heap = self.items;
        if (self.len < heap.len) {
            var i = self.len;
            self.len += 1;
            while (i > 0) {
                const parent = (i - 1) / 2;
                if (!worse(hit, heap[parent])) break;
                heap[i] = heap[parent];
                i = parent;
            }
            heap[i] = hit;
            return;
        }
        if (heap.len == 0 or !worse(heap[0], hit)) return;
        var i: usize = 0;
        while (true) {
            const l = 2 * i + 1;
            if (l >= self.len) break;
            const r = l + 1;
            const child = if (r < self.len and worse(heap[r], heap[l])) r else l;
            if (!worse(heap[child], hit)) break;
            heap[i] = heap[child];
            i = child;
        }
        heap[i] = hit;
    }
};

inline fn bm25Score(idf_k1: f64, tf: u16, dl: u32, k1_1_minus_b: f64, k1_b_inv_avgdl: f64) f64 {
    const tf_f: f64 = @floatFromInt(tf);
    const dl_f: f64 = @floatFromInt(dl);
    return idf_k1 * tf_f / (tf_f + k1_1_minus_b + k1_b_inv_avgdl * dl_f);
}

pub const Index = struct {
    /// Built from the stored documents, in the background once a collection
    /// has loaded or by the first search that finds it missing; kept current
    /// by writes from then on.
    ready: bool = false,
    parts: [PARTS]Part = @splat(.{}),
    rows: std.ArrayList(RowInfo) = .empty,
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
                part.postings.appendAssumeCapacity(.{});
            }
            try part.postings.items[entry.value_ptr.*].appendPosting(
                gpa,
                .{ .row = row, .tf = pair.tf, .gen = info.gen },
                terms.tokens,
            );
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
        if (info.gen == 0 or (self.stale > 1024 and self.stale > self.live)) self.sweep(null, null);
    }

    /// Drop out-of-date postings. With `moved`, also give the rest their rows'
    /// new numbers. When `gpa` is given, also rebuilds compact BlockMax skip metadata.
    fn sweep(self: *Index, gpa: ?std.mem.Allocator, moved: ?[]const u32) void {
        const rows = self.rows.items;
        for (&self.parts) |*part| {
            for (part.postings.items) |*tl| {
                const list = &tl.postings;
                var kept: usize = 0;
                for (list.items) |p| {
                    if (rows[p.row].gen != p.gen or rows[p.row].terms == 0) continue;
                    list.items[kept] = if (moved) |m| .{ .row = m[p.row], .tf = p.tf, .gen = p.gen } else p;
                    kept += 1;
                }
                list.shrinkRetainingCapacity(kept);
                if (gpa) |alloc| {
                    if (moved == null) tl.rebuildBlocks(alloc, rows);
                } else {
                    tl.sorted = false;
                    tl.blocks.clearRetainingCapacity();
                }
            }
        }
        self.stale = 0;
    }

    /// The collection squeezed out its deleted rows, keeping the order of the
    /// rest: `moved[old]` is a surviving row's new number and `GONE` for a
    /// deleted one, `count` how many survive.
    pub fn renumber(self: *Index, gpa: std.mem.Allocator, moved: []const u32, count: usize) void {
        const rows = self.rows.items;
        for (rows, 0..) |info, old| {
            if (moved[old] == GONE and (info.terms != 0 or info.len != 0)) self.remove(@intCast(old));
        }
        self.sweep(null, moved[0..rows.len]);
        for (rows, 0..) |info, old| {
            if (moved[old] != GONE) rows[moved[old]] = info;
        }
        if (count < rows.len) self.rows.shrinkRetainingCapacity(count);
        for (&self.parts) |*part| {
            for (part.postings.items) |*tl| tl.rebuildBlocks(gpa, self.rows.items);
        }
    }

    pub fn bytes(self: *const Index) usize {
        var total: usize = self.rows.capacity * @sizeOf(RowInfo);
        for (&self.parts) |*part| {
            total += part.terms.capacity() * 12 + part.postings.capacity * @sizeOf(TermList);
            for (part.postings.items) |tl| {
                total += tl.postings.capacity * @sizeOf(Posting) + tl.blocks.capacity * @sizeOf(BlockMax);
            }
        }
        return total;
    }

    /// Exact pre-filter for `$contains` substring queries on unescaped documents:
    /// extracts ASCII word tokens strictly bounded on both sides by ASCII non-word
    /// bytes inside `needle` (mathematically guaranteed to appear as exact tokens
    /// in every matching document), and returns the ascending candidate row ids
    /// from the shortest posting list (or null if `needle` has no interior token).
    pub fn candidateRowsForNeedle(self: *const Index, a: std.mem.Allocator, needle: []const u8) !?[]const u32 {
        if (!self.ready or needle.len < 4) return null;
        // Extract interior tokens: [ascii non-word] [>=2 ascii word chars] [ascii non-word]
        var hashes: [16]u64 = undefined;
        var n_hashes: usize = 0;
        var lower_buf: [128]u8 = undefined;
        var i: usize = 0;
        while (i < needle.len and n_hashes < hashes.len) {
            // Find an ASCII non-word byte that can bound the left side of a token.
            if (needle[i] >= 0x80 or ascii_word[needle[i]] != 0) {
                i += 1;
                continue;
            }
            const start = i + 1;
            if (start >= needle.len) break;
            var end = start;
            while (end < needle.len and ascii_word[needle[end]] != 0) end += 1;
            if (end > start + 1 and end < needle.len and needle[end] < 0x80 and ascii_word[needle[end]] == 0) {
                const tok_len = end - start;
                if (tok_len <= lower_buf.len) {
                    for (needle[start..end], lower_buf[0..tok_len]) |c, *o| o.* = ascii_word[c];
                    hashes[n_hashes] = std.hash.Wyhash.hash(0, lower_buf[0..tok_len]);
                    n_hashes += 1;
                }
            }
            i = end;
        }
        if (n_hashes == 0) return null;

        var shortest: ?*const TermList = null;
        for (hashes[0..n_hashes]) |h| {
            const part = &self.parts[partOf(h)];
            const idx = part.terms.get(h) orelse return &.{};
            const tl = &part.postings.items[idx];
            if (tl.postings.items.len == 0) return &.{};
            if (shortest == null or tl.postings.items.len < shortest.?.postings.items.len) {
                shortest = tl;
            }
        }
        const best = shortest.?;
        const rows = self.rows.items;
        var out: std.ArrayList(u32) = .empty;
        try out.ensureTotalCapacity(a, best.postings.items.len);
        if (self.stale == 0) {
            for (best.postings.items) |p| out.appendAssumeCapacity(p.row);
        } else {
            for (best.postings.items) |p| {
                const info = rows[p.row];
                if (info.gen == p.gen and info.terms != 0) out.appendAssumeCapacity(p.row);
            }
        }
        if (!best.sorted) std.sort.pdq(u32, out.items, {}, std.sort.asc(u32));
        return out.items;
    }

    const Cursor = struct {
        postings: []const Posting,
        blocks: []const BlockMax,
        idf_k1: f64,
        max_score: f64,
        pos: usize = 0,
        blk: usize = 0,
        orig_idx: u8,

        inline fn done(self: *const Cursor) bool {
            return self.pos >= self.postings.len;
        }

        inline fn curRow(self: *const Cursor) u32 {
            return self.postings[self.pos].row;
        }

        /// Skip any postings excluded by `mask` in a tight loop so the outer WAND
        /// loop only ever visits matching rows.
        inline fn skipMasked(self: *Cursor, mask: ?[]const u8) void {
            const m = mask orelse return;
            var p = self.pos;
            const list = self.postings;
            while (p < list.len and m[list[p].row] == 0) : (p += 1) {}
            self.pos = p;
            if (p < list.len) self.blk = p / BLOCK_SIZE;
        }

        /// Advance `pos` to the first posting with `row >= target` (and `mask[row] != 0`) using BlockMax skip table.
        inline fn advanceTo(self: *Cursor, target: u32, mask: ?[]const u8) void {
            if (self.pos >= self.postings.len) return;
            if (self.postings[self.pos].row < target) {
                var b = self.blk;
                while (b < self.blocks.len and self.blocks[b].last_row < target) : (b += 1) {}
                if (b >= self.blocks.len) {
                    self.pos = self.postings.len;
                    self.blk = b;
                    return;
                }
                if (b > self.blk) {
                    self.blk = b;
                    self.pos = b * BLOCK_SIZE;
                }
                const end = @min((b + 1) * BLOCK_SIZE, self.postings.len);
                var lo = self.pos;
                var hi = end;
                while (lo < hi) {
                    const mid = lo + (hi - lo) / 2;
                    if (self.postings[mid].row < target) lo = mid + 1 else hi = mid;
                }
                self.pos = lo;
            }
            self.skipMasked(mask);
        }

        /// Move `blk` forward so `blocks[blk].last_row >= target`, returning the block's upper bound.
        inline fn blockUbAt(self: *Cursor, target: u32, k1_1_minus_b: f64, k1_b_inv_avgdl: f64) f64 {
            var b = self.blk;
            while (b < self.blocks.len and self.blocks[b].last_row < target) : (b += 1) {}
            if (b >= self.blocks.len) return 0.0;
            const bm = self.blocks[b];
            return bm25Score(self.idf_k1, bm.max_tf, bm.min_dl, k1_1_minus_b, k1_b_inv_avgdl);
        }

        inline fn blockEndAt(self: *const Cursor, target: u32) u32 {
            var b = self.blk;
            while (b < self.blocks.len and self.blocks[b].last_row < target) : (b += 1) {}
            if (b >= self.blocks.len) return std.math.maxInt(u32);
            return self.blocks[b].last_row;
        }
    };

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
        const k1_1_minus_b = K1 * (1.0 - B);
        const k1_b_inv_avgdl = K1 * B / avgdl;
        const rows = self.rows.items;
        const clean = self.stale == 0;

        // Gather active posting lists and check whether Block-Max WAND applies.
        const MAX_WAND_TERMS = 64;
        var cursors_buf: [MAX_WAND_TERMS]Cursor = undefined;
        var n_active: usize = 0;
        var all_sorted = terms.pairs.len <= MAX_WAND_TERMS;

        if (all_sorted) {
            for (terms.pairs) |pair| {
                const part = &self.parts[partOf(pair.hash)];
                const tl = &part.postings.items[part.terms.get(pair.hash) orelse continue];
                const list = tl.postings.items;
                if (list.len == 0) continue;
                const df: u64 = if (clean) list.len else blk: {
                    var cnt: u64 = 0;
                    for (list) |p| cnt += @intFromBool(rows[p.row].gen == p.gen and rows[p.row].terms != 0);
                    break :blk cnt;
                };
                if (df == 0) continue;
                const blks = tl.blockSlice();
                if (!tl.sorted or blks.len == 0) {
                    all_sorted = false;
                    break;
                }
                const d: f64 = @floatFromInt(df);
                const idf_k1 = @log((n - d + 0.5) / (d + 0.5) + 1.0) * (K1 + 1.0);
                var max_s: f64 = 0;
                for (blks) |bm| {
                    const s = bm25Score(idf_k1, bm.max_tf, bm.min_dl, k1_1_minus_b, k1_b_inv_avgdl);
                    if (s > max_s) max_s = s;
                }
                var cur = Cursor{
                    .postings = list,
                    .blocks = blks,
                    .idf_k1 = idf_k1,
                    .max_score = max_s,
                    .orig_idx = @intCast(n_active),
                };
                cur.skipMasked(mask);
                if (!cur.done()) {
                    cursors_buf[n_active] = cur;
                    n_active += 1;
                }
            }
        }

        // Fast path 1: zero matching terms.
        if (all_sorted and n_active == 0) return &.{};

        // Fast path 2: single matching term with Block-Max block skipping (0 bytes scores[]).
        if (all_sorted and n_active == 1) {
            const c = cursors_buf[0];
            const heap_buf = try a.alloc(Scored, @min(keep, c.postings.len));
            var heap = ScoredHeap{ .items = heap_buf };
            for (c.blocks, 0..) |bm, bi| {
                if (heap.full()) {
                    const blk_ub = bm25Score(c.idf_k1, bm.max_tf, bm.min_dl, k1_1_minus_b, k1_b_inv_avgdl);
                    // Rows visit strictly ascending: equal scores lose tie-break to rows already in heap.
                    if (blk_ub <= heap.threshold()) continue;
                }
                const lo = bi * BLOCK_SIZE;
                const hi = @min(lo + BLOCK_SIZE, c.postings.len);
                for (c.postings[lo..hi]) |p| {
                    const info = rows[p.row];
                    if (!clean and (info.gen != p.gen or info.terms == 0)) continue;
                    if (mask) |m| {
                        if (m[p.row] == 0) continue;
                    }
                    const s = bm25Score(c.idf_k1, p.tf, info.len, k1_1_minus_b, k1_b_inv_avgdl);
                    heap.offer(.{ .score = s, .row = p.row });
                }
            }
            const res = heap_buf[0..heap.len];
            std.sort.heap(Scored, res, {}, better);
            return res;
        }

        // Fast path 3: multi-term Exact Block-Max WAND (DAAT, 0 bytes scores[], bit-exact f64!).
        if (all_sorted) {
            const heap_buf = try a.alloc(Scored, @min(keep, row_count));
            var heap = ScoredHeap{ .items = heap_buf };
            var active = cursors_buf[0..n_active];
            const eps = 1.0 + 1e-12;
            var contribs: [MAX_WAND_TERMS]f64 = undefined;
            var ub_contribs: [MAX_WAND_TERMS]f64 = undefined;
            // Cache the last checked block boundary so we don't recompute block
            // upper bounds on every single doc inside an already-admitted block!
            var blk_checked_until: u32 = 0;
            var blk_checked_thresh: f64 = -1.0;

            while (active.len > 0) {
                // Insertion sort active cursors by curRow ascending (typically 2-6 elements).
                var si: usize = 1;
                while (si < active.len) : (si += 1) {
                    const cur = active[si];
                    const cur_r = cur.curRow();
                    var sj = si;
                    while (sj > 0 and active[sj - 1].curRow() > cur_r) : (sj -= 1) {
                        active[sj] = active[sj - 1];
                    }
                    active[sj] = cur;
                }

                const thresh = heap.threshold();
                const full = heap.full();

                // Exact global termination check in `orig_idx` sum order: because DAAT
                // visits rows strictly ascending and `bm25Score` is IEEE-754 monotone,
                // if all remaining active cursors combined cannot strictly exceed
                // `thresh`, no future row can ever enter the full heap.
                if (full) {
                    var all_mask: u64 = 0;
                    for (active) |*c| {
                        ub_contribs[c.orig_idx] = c.max_score;
                        all_mask |= @as(u64, 1) << @intCast(c.orig_idx);
                    }
                    var total_ub: f64 = 0;
                    var bits = all_mask;
                    while (bits != 0) : (bits &= bits - 1) total_ub += ub_contribs[@ctz(bits)];
                    if (total_ub <= thresh) break;
                }

                // Find pivot: earliest cursor where cumulative max_score > threshold.
                var pivot: usize = active.len;
                var ub: f64 = 0;
                for (active, 0..) |*c, ci| {
                    ub += c.max_score;
                    if (!full or ub * eps > thresh) {
                        pivot = ci;
                        break;
                    }
                }
                if (pivot == active.len) break;

                const pivot_row = active[pivot].curRow();
                while (pivot + 1 < active.len and active[pivot + 1].curRow() == pivot_row) : (pivot += 1) {}

                if (active[0].curRow() == pivot_row) {
                    // Check Block-Max upper bound in exact `orig_idx` order ONLY when entering
                    // a new block or when threshold rose! Exact monotonicity guarantees zero
                    // ULP drift, so `blk_ub <= thresh` safely skips tied-score blocks too.
                    if (full and (pivot_row > blk_checked_until or thresh > blk_checked_thresh)) {
                        var blk_mask: u64 = 0;
                        var next_target: u32 = std.math.maxInt(u32);
                        for (active) |*c| {
                            if (c.curRow() <= pivot_row) {
                                ub_contribs[c.orig_idx] = c.blockUbAt(pivot_row, k1_1_minus_b, k1_b_inv_avgdl);
                                blk_mask |= @as(u64, 1) << @intCast(c.orig_idx);
                                const bend = c.blockEndAt(pivot_row);
                                if (bend < next_target) next_target = bend;
                            } else {
                                if (c.curRow() - 1 < next_target) next_target = c.curRow() - 1;
                            }
                        }
                        var blk_ub: f64 = 0;
                        var bbits = blk_mask;
                        while (bbits != 0) : (bbits &= bbits - 1) blk_ub += ub_contribs[@ctz(bbits)];
                        if (blk_ub <= thresh) {
                            const jump_to = if (next_target == std.math.maxInt(u32)) std.math.maxInt(u32) else next_target + 1;
                            var wi: usize = 0;
                            for (active) |*c| {
                                if (c.curRow() <= pivot_row) {
                                    if (jump_to == std.math.maxInt(u32)) {
                                        c.pos = c.postings.len;
                                    } else {
                                        c.advanceTo(jump_to, mask);
                                    }
                                }
                                if (!c.done()) {
                                    active[wi] = c.*;
                                    wi += 1;
                                }
                            }
                            active = active[0..wi];
                            continue;
                        }
                        blk_checked_until = next_target;
                        blk_checked_thresh = thresh;
                    }

                    // Score pivot_row in exact original `terms.pairs` order (all cursors already satisfy `mask`).
                    const info = rows[pivot_row];
                    if (clean or info.terms != 0) {
                        var hit_mask: u64 = 0;
                        for (active[0 .. pivot + 1]) |c| {
                            const p = c.postings[c.pos];
                            if (clean or info.gen == p.gen) {
                                contribs[c.orig_idx] = bm25Score(c.idf_k1, p.tf, info.len, k1_1_minus_b, k1_b_inv_avgdl);
                                hit_mask |= @as(u64, 1) << @intCast(c.orig_idx);
                            }
                        }
                        if (hit_mask != 0) {
                            var total: f64 = 0;
                            var bits = hit_mask;
                            while (bits != 0) : (bits &= bits - 1) {
                                total += contribs[@ctz(bits)];
                            }
                            heap.offer(.{ .score = total, .row = pivot_row });
                        }
                    }

                    // Advance all cursors at pivot_row to next matching doc and compact exhausted cursors.
                    var wi: usize = 0;
                    for (active) |*c| {
                        if (c.curRow() == pivot_row) {
                            c.pos += 1;
                            if (c.pos < c.postings.len and c.pos >= (c.blk + 1) * BLOCK_SIZE) {
                                c.blk = c.pos / BLOCK_SIZE;
                            }
                            c.skipMasked(mask);
                        }
                        if (!c.done()) {
                            active[wi] = c.*;
                            wi += 1;
                        }
                    }
                    active = active[0..wi];
                } else {
                    var pick: usize = 0;
                    var best_len = active[0].postings.len;
                    for (1..pivot) |ci| {
                        if (active[ci].curRow() < pivot_row and active[ci].postings.len > best_len) {
                            best_len = active[ci].postings.len;
                            pick = ci;
                        }
                    }
                    active[pick].advanceTo(pivot_row, mask);
                    if (active[pick].done()) {
                        active[pick] = active[active.len - 1];
                        active = active[0 .. active.len - 1];
                    }
                }
            }

            const res = heap_buf[0..heap.len];
            std.sort.heap(Scored, res, {}, better);
            return res;
        }

        // Fallback path (unsorted dirty posting lists or >64 query terms): exact reference scan.
        const scores = try a.alloc(f64, row_count);
        @memset(scores, 0);
        var touched: std.ArrayList(u32) = .empty;

        for (terms.pairs) |pair| {
            const part = &self.parts[partOf(pair.hash)];
            const list = part.postings.items[part.terms.get(pair.hash) orelse continue].postings.items;
            const df: u64 = if (clean) list.len else blk: {
                var cnt: u64 = 0;
                for (list) |p| cnt += @intFromBool(rows[p.row].gen == p.gen and rows[p.row].terms != 0);
                break :blk cnt;
            };
            if (df == 0) continue;
            const d: f64 = @floatFromInt(df);
            const idf_k1 = @log((n - d + 0.5) / (d + 0.5) + 1.0) * (K1 + 1.0);
            for (list) |p| {
                const info = rows[p.row];
                if (!clean and (info.gen != p.gen or info.terms == 0)) continue;
                if (mask) |m| {
                    if (m[p.row] == 0) continue;
                }
                if (scores[p.row] == 0) try touched.append(a, p.row);
                scores[p.row] += bm25Score(idf_k1, p.tf, info.len, k1_1_minus_b, k1_b_inv_avgdl);
            }
        }

        const heap_buf = try a.alloc(Scored, @min(keep, touched.items.len));
        var heap = ScoredHeap{ .items = heap_buf };
        for (touched.items) |row| {
            heap.offer(.{ .score = scores[row], .row = row });
        }
        const res = heap_buf[0..heap.len];
        std.sort.heap(Scored, res, {}, better);
        return res;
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
        seen: [PARTS]std.ArrayList(Seen) = @splat(.empty),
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
            const len = j - i;
            var tl: TermList = .{};
            errdefer tl.deinit(gpa);
            try tl.postings.ensureTotalCapacityPrecise(gpa, len);
            if (len <= BLOCK_SIZE) {
                var max_tf: u16 = 0;
                var min_dl: u32 = std.math.maxInt(u32);
                for (all[i..j]) |seen| {
                    tl.postings.appendAssumeCapacity(.{ .row = seen.row, .tf = seen.tf, .gen = 0 });
                    if (seen.tf > max_tf) max_tf = seen.tf;
                    const dl = self.rows[seen.row].len;
                    if (dl < min_dl) min_dl = dl;
                }
                tl.single = .{
                    .last_row = all[j - 1].row,
                    .min_dl = min_dl,
                    .max_tf = max_tf,
                };
            } else {
                const n_blocks = (len + BLOCK_SIZE - 1) / BLOCK_SIZE;
                try tl.blocks.ensureTotalCapacityPrecise(gpa, n_blocks);
                var bi: usize = 0;
                while (bi < len) : (bi += BLOCK_SIZE) {
                    const bend = @min(bi + BLOCK_SIZE, len);
                    var max_tf: u16 = 0;
                    var min_dl: u32 = std.math.maxInt(u32);
                    for (all[i + bi .. i + bend]) |seen| {
                        tl.postings.appendAssumeCapacity(.{ .row = seen.row, .tf = seen.tf, .gen = 0 });
                        if (seen.tf > max_tf) max_tf = seen.tf;
                        const dl = self.rows[seen.row].len;
                        if (dl < min_dl) min_dl = dl;
                    }
                    tl.blocks.appendAssumeCapacity(.{
                        .last_row = all[i + bend - 1].row,
                        .min_dl = min_dl,
                        .max_tf = max_tf,
                    });
                }
            }
            part.terms.putAssumeCapacityNoClobber(all[i].hash, @intCast(part.postings.items.len));
            part.postings.appendAssumeCapacity(tl);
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
    out: std.ArrayList(u8) = .empty,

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
        var doc: std.ArrayList(u8) = .empty;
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
    index.renumber(testing.allocator, &moved, count);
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
        var text: std.ArrayList(u8) = .empty;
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
    var doc: std.ArrayList(u8) = .empty;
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

test "multi-term WAND advances past tied pivot_row cursors without looping" {
    // Regression test: when active[0].curRow() < pivot_row and another cursor
    // in active[1..pivot] already sits at curRow() == pivot_row with a longer
    // posting list than active[0], picking that cursor makes advanceTo(pivot_row)
    // a no-op and loops forever.
    var index: Index = .{};
    defer index.clear(testing.allocator);
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // Row 0 fills the keep=1 heap with a high score so rare1 alone cannot beat
    // thresh; row 1 puts rare1 strictly before pivot_row=2 while common (long
    // posting list) and rare2 both sit at row 2.
    try addDoc(&index, testing.allocator, 0, "rare1 rare2");
    try addDoc(&index, testing.allocator, 1, "rare1 filler1 filler2 filler3");
    try addDoc(&index, testing.allocator, 2, "common rare2");
    for (3..30) |row| {
        try addDoc(&index, testing.allocator, @intCast(row), "common");
    }

    const hits = try index.search(a, "rare1 common rare2", 30, 30, null, 1);
    try testing.expectEqual(@as(usize, 1), hits.len);
    try testing.expectEqual(@as(u32, 0), hits[0].row);
}
