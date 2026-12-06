//! What a metadata string says about time, for newest-first reads (`mp_recent`).
//!
//! MemPalace orders by `mempalace.timeutil.recency_key`: a parsed timestamp
//! ranks by its instant, an unparseable string below every parsed one, and a
//! missing, empty or non-string value last. Python's parser is the authority
//! on what parses, and a timestamp without an offset is local wall-clock time
//! in the reader's zone, which only the reader knows.
//!
//! So the server claims only what it can know for certain:
//!
//!   instant   the canonical stored form with an explicit offset; the instant
//!             is exact.
//!   naive     the same form without an offset; it is a timestamp for sure,
//!             and its instant is within a day of reading it as UTC.
//!   other     any other non-empty string; whether it parses, and to what, is
//!             the client's call.
//!
//! `mp_recent` uses the first two to bound which rows can be among the newest,
//! and hands the client every row it could not rank itself.

const std = @import("std");

pub const Kind = enum(u8) { none, instant, naive, other };

pub const Stamp = struct {
    kind: Kind = .none,
    /// Microseconds since 1970-01-01T00:00:00Z: exact for `instant`, the value
    /// read as if it were UTC for `naive`.
    micros: i64 = 0,
};

/// How far a naive value's instant can be from its as-if-UTC reading: a zone
/// offset is always less than a day.
pub const NAIVE_SLACK: i64 = 24 * 3600 * 1_000_000;

fn digits(text: []const u8) ?u32 {
    var n: u32 = 0;
    for (text) |c| {
        if (c < '0' or c > '9') return null;
        n = n * 10 + (c - '0');
    }
    return n;
}

fn daysInMonth(year: u32, month: u32) u32 {
    return switch (month) {
        1, 3, 5, 7, 8, 10, 12 => 31,
        4, 6, 9, 11 => 30,
        else => if ((year % 4 == 0 and year % 100 != 0) or year % 400 == 0) 29 else 28,
    };
}

/// Days from 1970-01-01 to a proleptic Gregorian date.
fn daysFromCivil(year: u32, month: u32, day: u32) i64 {
    const y: i64 = @as(i64, year) - @intFromBool(month <= 2);
    const era = @divFloor(y, 400);
    const yoe = y - era * 400;
    const m: i64 = month;
    const doy = @divFloor(153 * (m + (if (m > 2) @as(i64, -3) else 9)) + 2, 5) + @as(i64, day) - 1;
    const doe = yoe * 365 + @divFloor(yoe, 4) - @divFloor(yoe, 100) + doy;
    return era * 146097 + doe - 719468;
}

/// Classify one metadata string. Accepts exactly
///
///     YYYY-MM-DD
///     YYYY-MM-DD(T| )HH:MM:SS[.fff|.ffffff][Z|z|(+|-)HH:MM]
///
/// with every field in range, which every supported Python parses the same
/// way. Anything else that is not empty is `other`.
pub fn classify(text: []const u8) Stamp {
    if (text.len == 0) return .{};
    return parse(text) orelse .{ .kind = .other };
}

fn parse(text: []const u8) ?Stamp {
    if (text.len < 10 or text[4] != '-' or text[7] != '-') return null;
    const year = digits(text[0..4]) orelse return null;
    const month = digits(text[5..7]) orelse return null;
    const day = digits(text[8..10]) orelse return null;
    if (year == 0 or month == 0 or month > 12 or day == 0 or day > daysInMonth(year, month)) return null;
    var micros = daysFromCivil(year, month, day) * 86_400_000_000;
    if (text.len == 10) return .{ .kind = .naive, .micros = micros };

    if (text.len < 19 or (text[10] != 'T' and text[10] != ' ') or text[13] != ':' or text[16] != ':') return null;
    const hour = digits(text[11..13]) orelse return null;
    const minute = digits(text[14..16]) orelse return null;
    const second = digits(text[17..19]) orelse return null;
    if (hour > 23 or minute > 59 or second > 59) return null;
    micros += (@as(i64, hour) * 3600 + @as(i64, minute) * 60 + second) * 1_000_000;

    var rest = text[19..];
    if (rest.len > 0 and rest[0] == '.') {
        var n: usize = 1;
        while (n < rest.len and rest[n] >= '0' and rest[n] <= '9') n += 1;
        const fraction = digits(rest[1..n]).?;
        micros += switch (n - 1) {
            3 => @as(i64, fraction) * 1000,
            6 => fraction,
            else => return null,
        };
        rest = rest[n..];
    }
    if (rest.len == 0) return .{ .kind = .naive, .micros = micros };
    if (rest.len == 1 and (rest[0] == 'Z' or rest[0] == 'z')) return .{ .kind = .instant, .micros = micros };
    if (rest.len != 6 or (rest[0] != '+' and rest[0] != '-') or rest[3] != ':') return null;
    const off_hours = digits(rest[1..3]) orelse return null;
    const off_minutes = digits(rest[4..6]) orelse return null;
    if (off_hours > 23 or off_minutes > 59) return null;
    const offset = (@as(i64, off_hours) * 3600 + @as(i64, off_minutes) * 60) * 1_000_000;
    return .{ .kind = .instant, .micros = if (rest[0] == '+') micros - offset else micros + offset };
}

const testing = std.testing;

test "the stored forms give exact instants" {
    const epoch = classify("1970-01-01T00:00:00+00:00");
    try testing.expectEqual(Kind.instant, epoch.kind);
    try testing.expectEqual(@as(i64, 0), epoch.micros);

    // 2026-10-17T13:00:00.123456Z, checked against Python's timestamp().
    const utc = classify("2026-10-17T13:00:00.123456+00:00");
    try testing.expectEqual(Kind.instant, utc.kind);
    try testing.expectEqual(@as(i64, 1_792_242_000_123_456), utc.micros);
    try testing.expectEqual(utc.micros, classify("2026-10-17T13:00:00.123456Z").micros);
    try testing.expectEqual(utc.micros, classify("2026-10-17 15:00:00.123456+02:00").micros);
    try testing.expectEqual(utc.micros, classify("2026-10-17T07:30:00.123456-05:30").micros);
    try testing.expectEqual(utc.micros - 456, classify("2026-10-17T13:00:00.123z").micros);

    // Leap day, and a date before the epoch.
    try testing.expectEqual(@as(i64, 1_709_164_800_000_000), classify("2024-02-29T00:00:00Z").micros);
    try testing.expectEqual(@as(i64, -86_400_000_000), classify("1969-12-31T00:00:00Z").micros);
}

test "no offset is a timestamp whose instant the reader decides" {
    const naive = classify("2026-10-17T13:00:00.123456");
    try testing.expectEqual(Kind.naive, naive.kind);
    try testing.expectEqual(@as(i64, 1_792_242_000_123_456), naive.micros);
    try testing.expectEqual(Kind.naive, classify("2026-10-17").kind);
    try testing.expectEqual(Kind.naive, classify("2026-10-17 13:00:00").kind);
}

test "anything the grammar does not cover is left to the client" {
    try testing.expectEqual(Kind.none, classify("").kind);
    for ([_][]const u8{
        "yesterday",                         "2026-10-17T13:00",         "2026-10-17T13:00:00.1Z",
        "2026-02-30T00:00:00Z",              "2025-02-29",               "2026-13-01",
        "0000-01-01",                        "2026-10-17T24:00:00Z",     "2026-10-17T13:00:60Z",
        "2026-10-17T13:00:00+24:00",         "2026-10-17T13:00:00+0200", " 2026-10-17",
        "2026-10-17T13:00:00Z ",             "20261017T130000Z",         "2026-10-17t13:00:00Z",
        "2026-10-17T13:00:00.123456+00:00Z",
    }) |text| try testing.expectEqual(Kind.other, classify(text).kind);
}
