const std = @import("std");
const gpu = @import("lenore-gpu");

const testing = std.testing;
const probes = gpu.probes;

// Measured against the compiler's reflection of probes.slang in the umbrella's
// shader_reflection.zig; restated here so a change fails without the shader.
test "the update's records are laid out as the shader reads them" {
    try testing.expectEqual(@as(usize, 32), @sizeOf(probes.GridParams));
    try testing.expectEqual(@as(usize, 48), @sizeOf(probes.Triangle));
    try testing.expectEqual(@as(usize, 96), @sizeOf(probes.PushConstants));
    try testing.expectEqual(@as(usize, 32), @offsetOf(probes.PushConstants, "sky"));
    try testing.expectEqual(@as(usize, 64), @offsetOf(probes.PushConstants, "rotation"));
    try testing.expectEqual(@as(usize, 88), @offsetOf(probes.PushConstants, "max_distance"));
    try testing.expectEqual(@as(usize, 92), @offsetOf(probes.PushConstants, "max_ray_radiance"));
}

test "update rotations are unit quaternions that do not repeat soon" {
    var previous: [4]f32 = .{ 0, 0, 0, 0 };
    for (0..64) |i| {
        const q = probes.rotationFor(@intCast(i));
        const length = @sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
        try testing.expectApproxEqAbs(@as(f32, 1), length, 1e-5);
        if (i > 0) {
            const dot = @abs(q[0] * previous[0] + q[1] * previous[1] + q[2] * previous[2] + q[3] * previous[3]);
            try testing.expect(dot < 0.9999);
        }
        previous = q;
    }
}

test "a grid with no probes is no field" {
    try testing.expectEqual(@as(u32, 0), probes.GridParams.none.probeCount());
    try testing.expectEqual(@as(u32, 0), probes.GridParams.none.enabled);
}

test "settling averages the first updates, then keeps a fixed share" {
    try testing.expectEqual(@as(f32, 0), probes.settleHysteresis(0, 0.98));
    try testing.expectApproxEqAbs(@as(f32, 0.5), probes.settleHysteresis(1, 0.98), 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.9), probes.settleHysteresis(9, 0.98), 1e-6);
    try testing.expectEqual(@as(f32, 0.98), probes.settleHysteresis(200, 0.98));
}

test "slices follow due work, cap probes, and cross update boundaries" {
    var slices = try probes.Slices.init(3, 10, 8, 0.8, 15);
    try testing.expectEqual(probes.Slice{ .update = 0, .first_probe = 8, .count = 2 }, slices.next().?);
    try testing.expectEqual(probes.Slice{ .update = 1, .first_probe = 0, .count = 10 }, slices.next().?);
    try testing.expectEqual(probes.Slice{ .update = 2, .first_probe = 0, .count = 3 }, slices.next().?);
    try testing.expectEqual(@as(?probes.Slice, null), slices.next());
    slices = try probes.Slices.init(3, 10, 23, 1, 15);
    try testing.expectEqual(probes.Slice{ .update = 2, .first_probe = 3, .count = 7 }, slices.next().?);
    try testing.expectEqual(@as(?probes.Slice, null), slices.next());
}

test "slices never undo recorded work or exceed total work" {
    for ([_]f32{ 0, 0.1, 0.5, 1 }) |share| {
        var slices = try probes.Slices.init(2, 10, 20, share, 1024);
        try testing.expectEqual(@as(?probes.Slice, null), slices.next());
    }
    var slices = try probes.Slices.init(2, 10, 12, 0.5, 1024);
    try testing.expectEqual(@as(?probes.Slice, null), slices.next());
    slices = try probes.Slices.init(2, 10, 0, 1, 0);
    try testing.expectEqual(@as(?probes.Slice, null), slices.next());
    slices = try probes.Slices.init(2, 0, 0, 1, 1024);
    try testing.expectEqual(@as(?probes.Slice, null), slices.next());
    for ([_]f32{ -0.1, 1.1, std.math.nan(f32), std.math.inf(f32) }) |share|
        try testing.expectError(error.InvalidProgress, probes.Slices.init(2, 10, 0, share, 1024));
}

test "every immutable update set names one distinct read write pair" {
    var seen: [12]bool = @splat(false);
    for (0..4) |read| {
        for (0..4) |write| {
            if (read == write) continue;
            const index = probes.Roles.setIndex(.{ .read = @intCast(read), .write = @intCast(write) });
            try testing.expect(index < seen.len);
            try testing.expect(!seen[index]);
            seen[index] = true;
        }
    }
    for (seen) |present| try testing.expect(present);
}

test "warm updates read the newest key then alternate only in workspace" {
    const roles: probes.Roles = .{};
    try testing.expectEqual(probes.Roles.Pair{ .read = 1, .write = 2 }, roles.pair(0));
    try testing.expectEqual(probes.Roles.Pair{ .read = 2, .write = 3 }, roles.pair(1));
    try testing.expectEqual(probes.Roles.Pair{ .read = 3, .write = 2 }, roles.pair(2));
    for (0..64) |i| {
        const pair = roles.pair(@intCast(i));
        try testing.expect(pair.write != roles.older and pair.write != roles.newer);
        try testing.expect(pair.read != pair.write);
    }
}

test "promotion and synchronous settles rotate keys without copying" {
    for ([_]u32{ 1, 2, 63, 64, 256 }) |updates| {
        var roles: probes.Roles = .{};
        for (0..8) |_| {
            const before = roles;
            const final = roles.pair(updates - 1).write;
            roles.promote(updates);
            try testing.expectEqual(before.newer, roles.older);
            try testing.expectEqual(final, roles.newer);
            try testing.expectEqual(before.older, roles.working[0]);
            var seen: [4]bool = @splat(false);
            for ([_]u2{ roles.older, roles.newer, roles.working[0], roles.working[1] }) |index| {
                try testing.expect(!seen[index]);
                seen[index] = true;
            }
            try testing.expectEqual(roles.newer, roles.pair(0).read);
        }
    }
}

test "cold settles start in cleared workspace and preserve the previous newest key" {
    const roles: probes.Roles = .{};
    try testing.expectEqual(probes.Roles.Pair{ .read = 3, .write = 2 }, roles.settlePair(0, .cold));
    try testing.expectEqual(roles.pair(0), roles.settlePair(0, .warm));
    for (1..256) |update| {
        try testing.expectEqual(roles.pair(@intCast(update)), roles.settlePair(@intCast(update), .cold));
    }
}

test "full progress finishes the integer total even beyond float integer precision" {
    const updates: u32 = 4_000_000_001;
    const count: u32 = 4_000_000_003;
    const total = @as(u64, updates) * count;
    var slices = try probes.Slices.init(updates, count, total - 1, 1, 1024);
    try testing.expectEqual(probes.Slice{ .update = updates - 1, .first_probe = count - 1, .count = 1 }, slices.next().?);
    try testing.expectEqual(@as(?probes.Slice, null), slices.next());
}

test "recorded work cannot be promoted before its frame completes" {
    // These methods operate only on host policy; no device is initialized.
    var field: gpu.probes.ProbeField = undefined;
    field.roles = .{};
    field.prepared_updates = 64;
    field.preparation = .recording;
    try testing.expect(!field.prepared());
    try testing.expectError(error.NotPrepared, field.promote());
    field.preparation = .submitted;
    try testing.expect(!field.prepared());
    try testing.expectError(error.NotPrepared, field.promote());
    field.complete();
    try testing.expect(field.prepared());
    try field.promote();
    try testing.expect(!field.prepared());
    try testing.expectEqual(@as(u2, 1), field.roles.older);
    try testing.expectEqual(@as(u2, 3), field.roles.newer);
    try testing.expect(field.moments_dirty);
    try testing.expect(!field.shown_alone);
    try testing.expectError(error.NotPrepared, field.promote());
}

test "abandon discards preparation without rotating the settled keys" {
    inline for (.{ .recording, .submitted, .ready, .idle }) |state| {
        var field: gpu.probes.ProbeField = undefined;
        field.roles = .{};
        const before = field.roles;
        field.preparation = state;
        field.abandon();
        field.complete();
        try testing.expectEqual(.idle, field.preparation);
        try testing.expectEqual(before, field.roles);
        try testing.expectError(error.NotPrepared, field.promote());
    }
}
