const std = @import("std");
const gpu = @import("lenore-gpu");
const testing = std.testing;
const Output = gpu.Frame3D.Output;

test "the 3D fog device bodies compile" {
    _ = &gpu.Frame3D.Fog.init;
    _ = &gpu.Frame3D.Fog.deinit;
    _ = &gpu.Frame3D.Fog.rebind;
    _ = &gpu.Frame3D.Fog.record;
}

test "fog push block is the shader's matrix and three rows" {
    const Push = gpu.Frame3D.FogPushConstants;
    try testing.expectEqual(@as(usize, 112), @sizeOf(Push));
    try testing.expectEqual(@as(usize, 64), @offsetOf(Push, "scatter"));
    try testing.expectEqual(@as(usize, 80), @offsetOf(Push, "march"));
    try testing.expectEqual(@as(usize, 96), @offsetOf(Push, "pattern"));
}

test "the 3D sky and output device bodies compile" {
    _ = &gpu.Frame3D.Sky.init;
    _ = &gpu.Frame3D.Sky.deinit;
    _ = &gpu.Frame3D.Sky.record;
    _ = &Output.init;
    _ = &Output.deinit;
    _ = &Output.rebind;
    _ = &Output.setTexture;
    _ = &Output.resolve;
    _ = &Output.begin;
    _ = &Output.record;
    _ = &Output.end;
}

test "output push block is the exposure's row, two rows and the style's" {
    try testing.expectEqual(@as(usize, 112), @sizeOf(Output.PushConstants));
    try testing.expectEqual(@as(usize, 0), @offsetOf(Output.PushConstants, "exposure"));
    try testing.expectEqual(@as(usize, 16), @offsetOf(Output.PushConstants, "pixel"));
    try testing.expectEqual(@as(usize, 32), @offsetOf(Output.PushConstants, "pattern"));
    try testing.expectEqual(@as(usize, 48), @offsetOf(Output.PushConstants, "compose"));

    const rows: [gpu.Frame3D.compose_rows][4]f32 = .{ .{ 32, 4, 0, 0.15 }, @splat(0), @splat(0), .{ 1, 2, 3, 4 } };
    const constants = try Output.pushConstants(2.5, null, .{}, rows);
    try testing.expectEqualSlices(f32, &.{ 2.5, 0, 0, 0 }, &constants.exposure);
    try testing.expectEqualSlices(f32, &.{ 0, 0, 0, 0 }, &constants.pixel);
    try testing.expectEqualSlices(f32, &.{ 0, 0, 0, 0 }, &constants.pattern);
    try testing.expectEqual(rows, constants.compose);
}

const no_rows: [gpu.Frame3D.compose_rows][4]f32 = @splat(@splat(0));

test "output exposure accepts black and rejects invalid look data" {
    try testing.expectEqual(@as(f32, 0), (try Output.pushConstants(0, null, .{}, no_rows)).exposure[0]);
    try testing.expectEqual(std.math.floatMax(f32), (try Output.pushConstants(std.math.floatMax(f32), null, .{}, no_rows)).exposure[0]);
    for ([_]f32{ -1, std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |bad|
        try testing.expectError(error.InvalidExposure, Output.pushConstants(bad, null, .{}, no_rows));
}

test "output enlargement packs its scale, margin and shift, and refuses what reads past the margin" {
    const constants = try Output.pushConstants(1, .{ .scale = 5, .margin = 1, .shift = .{ 0.25, -0.5 } }, .{}, no_rows);
    try testing.expectEqualSlices(f32, &.{ 5, 1, 0.25, -0.5 }, &constants.pixel);

    try testing.expectError(error.InvalidPixel, Output.pushConstants(1, .{ .scale = 0, .margin = 1, .shift = .{ 0, 0 } }, .{}, no_rows));
    for ([_][2]f32{ .{ 1.5, 0 }, .{ 0, -1.01 }, .{ std.math.nan(f32), 0 }, .{ 0, std.math.inf(f32) } }) |shift|
        try testing.expectError(error.InvalidPixel, Output.pushConstants(1, .{ .scale = 3, .margin = 1, .shift = shift }, .{}, no_rows));
}

test "output pattern packs its offset and refuses one that is not finite" {
    const constants = try Output.pushConstants(1, null, .{ .offset = .{ 3, 1 } }, no_rows);
    try testing.expectEqualSlices(f32, &.{ 3, 1, 0, 0 }, &constants.pattern);
    try testing.expectError(error.InvalidPattern, Output.pushConstants(1, null, .{ .offset = .{ std.math.inf(f32), 0 } }, no_rows));
}

test "the style's rows are refused when not finite" {
    var rows = no_rows;
    rows[2][1] = std.math.nan(f32);
    try testing.expectError(error.InvalidCompose, Output.pushConstants(1, null, .{}, rows));
}
