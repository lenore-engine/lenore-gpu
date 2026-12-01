const std = @import("std");
const gpu = @import("lenore-gpu");

const testing = std.testing;

test "each pass boundary of each frame gets a slot of its own" {
    // The whole of the layout. A collision here reads another pass's timestamp
    // and returns a plausible number rather than an error, so the property to
    // pin is that the map is injective over every frame and boundary.
    const frames = 3;
    // Taken from the layout rather than written out, so that a pass added to
    // the enum grows the expectation with it instead of failing here for a
    // reason that has nothing to do with the property being pinned.
    const per_frame = gpu.timing.slots_per_frame;
    var seen = std.AutoHashMap(u32, void).init(testing.allocator);
    defer seen.deinit();

    for (0..frames) |frame| {
        for (std.enums.values(gpu.timing.Pass)) |pass| {
            for ([_]gpu.timing.Edge{ .begin, .end }) |edge| {
                const index = gpu.timing.slot(frame, pass, edge);
                try testing.expect(index < frames * per_frame);
                try testing.expect(!seen.contains(index));
                try seen.put(index, {});
            }
        }
    }
    try testing.expectEqual(@as(usize, frames * per_frame), seen.count());
}

test "a frame's slots are one contiguous run" {
    // The reset and the read address the run by its first slot and a length, so
    // a layout that interleaved frames would clear another frame's results.
    const per_frame = gpu.timing.slots_per_frame;
    const passes = std.enums.values(gpu.timing.Pass);
    for (0..3) |frame| {
        const first = gpu.timing.slot(frame, passes[0], .begin);
        try testing.expectEqual(@as(u32, @intCast(frame * per_frame)), first);
        const last = gpu.timing.slot(frame, passes[passes.len - 1], .end);
        try testing.expectEqual(first + per_frame - 1, last);
    }
}

test "a duration is the masked difference in nanoseconds" {
    // One tick per nanosecond makes the arithmetic readable; the period is a
    // multiplier and is tested separately below.
    try testing.expectEqual(@as(u64, 100), gpu.timing.durationNs(1000, 1100, 64, 1.0));
    try testing.expectEqual(@as(u64, 0), gpu.timing.durationNs(1000, 1000, 64, 1.0));
}

test "the period scales ticks into nanoseconds" {
    // RADV reports one tick per nanosecond, but the specification does not
    // promise it, and a device reporting a different period would otherwise be
    // read as a different frame time.
    try testing.expectEqual(@as(u64, 200), gpu.timing.durationNs(0, 100, 64, 2.0));
    try testing.expectEqual(@as(u64, 50), gpu.timing.durationNs(0, 100, 64, 0.5));
}

test "a counter narrower than sixty-four bits wraps rather than going backwards" {
    // The bits above timestampValidBits are undefined, so both readings are
    // masked before they are subtracted. Across the wrap a plain difference
    // would be enormous, and a signed one negative.
    const bits = 36;
    const modulus: u64 = @as(u64, 1) << bits;
    const begin = modulus - 10;
    const end = 5;
    try testing.expectEqual(@as(u64, 15), gpu.timing.durationNs(begin, end, bits, 1.0));

    // And the undefined high bits are ignored rather than read as elapsed time.
    const noisy_begin = begin | (@as(u64, 0xABCD) << bits);
    const noisy_end = end | (@as(u64, 0x1234) << bits);
    try testing.expectEqual(@as(u64, 15), gpu.timing.durationNs(noisy_begin, noisy_end, bits, 1.0));
}

test "a frame with no pass recorded totals zero and names every pass" {
    const frame: gpu.timing.Frame = .{};
    try testing.expectEqual(@as(u64, 0), frame.total());
    for (std.enums.values(gpu.timing.Pass)) |pass|
        try testing.expectEqual(@as(u64, 0), frame.get(pass));
}

test "a frame's total is the sum of its passes" {
    var frame: gpu.timing.Frame = .{};
    frame.pass_ns[@backingInt(gpu.timing.Pass.shadow)] = 400_000;
    frame.pass_ns[@backingInt(gpu.timing.Pass.depth)] = 500_000;
    frame.pass_ns[@backingInt(gpu.timing.Pass.main)] = 2_000_000;
    frame.pass_ns[@backingInt(gpu.timing.Pass.bloom)] = 300_000;
    frame.pass_ns[@backingInt(gpu.timing.Pass.post)] = 100_000;
    try testing.expectEqual(@as(u64, 3_300_000), frame.total());
    try testing.expectEqual(@as(u64, 2_000_000), frame.get(.main));
}

test "support needs both a width and a period" {
    // A queue family reporting zero valid bits is the specification's way of
    // saying a timestamp cannot be written on it, and asking anyway is a wait
    // for a query nothing will fill.
    try testing.expect((gpu.timing.Support{ .valid_bits = 36, .period_ns = 1 }).available());
    try testing.expect(!(gpu.timing.Support{ .valid_bits = 0, .period_ns = 1 }).available());
    try testing.expect(!(gpu.timing.Support{ .valid_bits = 64, .period_ns = 0 }).available());
}

test "a pass left unwritten reads as zero and the written ones keep their time" {
    var results: [gpu.timing.slots_per_frame]gpu.timing.QueryResult = @splat(.{ 0, 0 });
    const main = @as(usize, @backingInt(gpu.timing.Pass.main));
    results[main * 2] = .{ 1_000, 1 };
    results[main * 2 + 1] = .{ 3_000, 1 };
    // Begun and never ended: the end's value is undefined.
    const depth = @as(usize, @backingInt(gpu.timing.Pass.depth));
    results[depth * 2] = .{ 5_000, 1 };
    results[depth * 2 + 1] = .{ 999_999, 0 };
    const frame = gpu.timing.frameOf(&results, .{ .valid_bits = 64, .period_ns = 1 });
    try testing.expectEqual(@as(u64, 2_000), frame.get(.main));
    try testing.expectEqual(@as(u64, 0), frame.get(.depth));
    try testing.expectEqual(@as(u64, 2_000), frame.total());
}
