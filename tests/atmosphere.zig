const std = @import("std");
const gpu = @import("lenore-gpu");
const testing = std.testing;

test "Vulkan cube face centres and all corners" {
    const centres = [_][3]f32{ .{ 1, 0, 0 }, .{ -1, 0, 0 }, .{ 0, 1, 0 }, .{ 0, -1, 0 }, .{ 0, 0, 1 }, .{ 0, 0, -1 } };
    // Independent inverse checks against the Vulkan coordinate selection table:
    // (sc,tc) = (-z,-y), (z,-y), (x,z), (x,-z), (x,-y), (-x,-y).
    for (centres, 0..) |centre, face| {
        const d = try gpu.atmosphere.cubeDirection(@intCast(face), .{ 0.5, 0.5 });
        for (0..3) |c| try testing.expectApproxEqAbs(centre[c], d[c], 0.000001);
        for ([_]f32{ 0, 1 }) |u| for ([_]f32{ 0, 1 }) |v| {
            const corner = try gpu.atmosphere.cubeDirection(@intCast(face), .{ u, v });
            const sc: f32 = switch (face) {
                0 => -corner[2],
                1 => corner[2],
                2, 3, 4 => corner[0],
                else => -corner[0],
            };
            const tc: f32 = switch (face) {
                2 => corner[2],
                3 => -corner[2],
                else => -corner[1],
            };
            const major = @abs(corner[face / 2]);
            try testing.expectApproxEqAbs(2 * u - 1, sc / major, 0.000001);
            try testing.expectApproxEqAbs(2 * v - 1, tc / major, 0.000001);
        };
    }
    try testing.expectError(error.InvalidCubeCoordinate, gpu.atmosphere.cubeDirection(6, .{ 0.5, 0.5 }));
    try testing.expectError(error.InvalidCubeCoordinate, gpu.atmosphere.cubeDirection(0, .{ std.math.nan(f32), 0 }));
}

test "ambient keeps the shader block offsets and enables reflected ambient by default" {
    try testing.expectEqual(@as(usize, 32), @sizeOf(gpu.uniforms.Ambient));
    try testing.expectEqual(@as(usize, 16), @alignOf(gpu.uniforms.Ambient));
    try testing.expectEqual(@as(usize, 0), @offsetOf(gpu.uniforms.Ambient, "sky"));
    try testing.expectEqual(@as(usize, 12), @offsetOf(gpu.uniforms.Ambient, "reflected"));
    try testing.expectEqual(@as(usize, 16), @offsetOf(gpu.uniforms.Ambient, "ground"));
    try testing.expectEqual(@as(usize, 28), @offsetOf(gpu.uniforms.Ambient, "padding_1"));
    const ambient: gpu.uniforms.Ambient = .{};
    try testing.expectEqual(@as(f32, 1), ambient.reflected);
    try testing.expectEqual(@as(usize, 160), @sizeOf(gpu.atmosphere.Parameters));
    try testing.expectEqual(@as(usize, 16), @sizeOf(gpu.atmosphere.Sun));
}

test "airglow push layout and validation preserve pending values on error" {
    try testing.expectEqual(@as(usize, 48), @sizeOf(gpu.atmosphere.Push));
    try testing.expectEqual(@as(usize, 0), @offsetOf(gpu.atmosphere.Push, "toward_sun"));
    try testing.expectEqual(@as(usize, 12), @offsetOf(gpu.atmosphere.Push, "top"));
    try testing.expectEqual(@as(usize, 32), @offsetOf(gpu.atmosphere.Push, "airglow"));
    try testing.expectEqual(@as(usize, 44), @offsetOf(gpu.atmosphere.Push, "pad"));
    var pass: gpu.atmosphere.AtmospherePass = undefined;
    pass.airglow = .{ 0, 0, 0 };
    pass.dirty = false;
    const zenith: [3]f32 = .{ 0.0012, 0.0020, 0.0014 };
    try pass.setAirglow(zenith);
    try testing.expect(pass.dirty);
    pass.dirty = false;
    for ([_]f32{ -1, std.math.inf(f32), std.math.nan(f32) }) |value| {
        try testing.expectError(error.InvalidAirglow, pass.setAirglow(.{ 0, value, 0 }));
        try testing.expectEqual(zenith, pass.airglow);
        try testing.expect(!pass.dirty);
    }
}

test "moon relight normalises, accepts zero, preserves state on invalid input" {
    var pass: gpu.atmosphere.AtmospherePass = undefined;
    pass.dirty = false;
    try pass.relightMoon(.{ .toward_sun = .{ 0, 2, 0 }, .top = 1 });
    try testing.expectEqual([3]f32{ 0, 1, 0 }, pass.moon.toward_sun);
    try testing.expect(pass.dirty);
    try pass.relightMoon(.{ .toward_sun = .{ 0, 1, 0 }, .top = 0 });
    pass.dirty = false;
    const before = pass.moon;
    for ([_]gpu.atmosphere.Sun{
        .{ .toward_sun = .{ 0, 0, 0 }, .top = 1 },
        .{ .toward_sun = .{ 0, 1, 0 }, .top = -1 },
        .{ .toward_sun = .{ std.math.nan(f32), 1, 0 }, .top = 1 },
        .{ .toward_sun = .{ 0, 1, 0 }, .top = std.math.inf(f32) },
    }) |invalid| {
        try testing.expectError(error.InvalidSun, pass.relightMoon(invalid));
        try testing.expectEqualDeep(before, pass.moon);
        try testing.expect(!pass.dirty);
    }
    try testing.expectEqual(@as(usize, 16), @offsetOf(gpu.atmosphere.Push, "toward_moon"));
    try testing.expectEqual(@as(usize, 28), @offsetOf(gpu.atmosphere.Push, "moon_top"));
}
