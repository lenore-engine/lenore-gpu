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
    _ = &Output.setPalette;
    _ = &Output.resolve;
    _ = &Output.begin;
    _ = &Output.record;
    _ = &Output.end;
}

test "output push block matches the shader's four scalars and three vectors" {
    try testing.expectEqual(@as(usize, 64), @sizeOf(Output.PushConstants));
    try testing.expectEqual(@as(usize, 4), @alignOf(Output.PushConstants));
    try testing.expectEqual(@as(usize, 0), @offsetOf(Output.PushConstants, "exposure"));
    try testing.expectEqual(@as(usize, 12), @offsetOf(Output.PushConstants, "contrast"));
    // A float4 after four floats starts on 16 in the shader's block.
    try testing.expectEqual(@as(usize, 16), @offsetOf(Output.PushConstants, "pixel"));
    try testing.expectEqual(@as(usize, 32), @offsetOf(Output.PushConstants, "palette"));
    try testing.expectEqual(@as(usize, 48), @offsetOf(Output.PushConstants, "pattern"));

    const constants = try Output.pushConstants(2.5, .{}, null, null, .{});
    try testing.expectEqual(@as(f32, 2.5), constants.exposure);
    try testing.expectEqualSlices(f32, &.{ 0, 0, 0, 0 }, &constants.pixel);
    // No palette: no colours, and the chroma weight's neutral one.
    try testing.expectEqualSlices(f32, &.{ 0, 1, 0, 0 }, &constants.palette);
    try testing.expectEqualSlices(f32, &.{ 0, 0, 0, 0 }, &constants.pattern);
}

test "output exposure accepts black and rejects invalid look data" {
    try testing.expectEqual(@as(f32, 0), (try Output.pushConstants(0, .{}, null, null, .{})).exposure);
    try testing.expectEqual(std.math.floatMax(f32), (try Output.pushConstants(std.math.floatMax(f32), .{}, null, null, .{})).exposure);
    for ([_]f32{ -1, std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |bad|
        try testing.expectError(error.InvalidExposure, Output.pushConstants(bad, .{}, null, null, .{}));
    try testing.expectError(error.InvalidGrade, Output.pushConstants(1, .{ .contrast = -1 }, null, null, .{}));
}

test "output enlargement packs its scale, margin and shift, and refuses what reads past the margin" {
    const constants = try Output.pushConstants(1, .{}, .{ .scale = 5, .margin = 1, .shift = .{ 0.25, -0.5 } }, null, .{});
    try testing.expectEqualSlices(f32, &.{ 5, 1, 0.25, -0.5 }, &constants.pixel);

    try testing.expectError(error.InvalidPixel, Output.pushConstants(1, .{}, .{ .scale = 0, .margin = 1, .shift = .{ 0, 0 } }, null, .{}));
    for ([_][2]f32{ .{ 1.5, 0 }, .{ 0, -1.01 }, .{ std.math.nan(f32), 0 }, .{ 0, std.math.inf(f32) } }) |shift|
        try testing.expectError(error.InvalidPixel, Output.pushConstants(1, .{}, .{ .scale = 3, .margin = 1, .shift = shift }, null, .{}));
}

test "output palette packs its count and chroma weight, and refuses what it cannot map" {
    const constants = try Output.pushConstants(1, .{}, null, .{ .count = 32, .chroma_weight = 4 }, .{});
    try testing.expectEqualSlices(f32, &.{ 32, 4, 0, 0 }, &constants.palette);
    const with_fog = try Output.pushConstants(1, .{}, null, .{ .count = 32, .chroma_weight = 4, .fog = true }, .{});
    try testing.expectEqualSlices(f32, &.{ 32, 4, 1, 0 }, &with_fog.palette);
    const dithered = try Output.pushConstants(1, .{}, null, .{ .count = 32, .chroma_weight = 4, .dither = 0.15 }, .{});
    try testing.expectEqualSlices(f32, &.{ 32, 4, 0, 0.15 }, &dithered.palette);

    for ([_]u32{ 0, gpu.Frame3D.palette_capacity + 1 }) |count|
        try testing.expectError(error.InvalidPalette, Output.pushConstants(1, .{}, null, .{ .count = count }, .{}));
    for ([_]f32{ 0, -1, std.math.nan(f32), std.math.inf(f32) }) |weight|
        try testing.expectError(error.InvalidPalette, Output.pushConstants(1, .{}, null, .{ .count = 8, .chroma_weight = weight }, .{}));
    for ([_]f32{ -0.01, 0.51, std.math.nan(f32) }) |dither|
        try testing.expectError(error.InvalidPalette, Output.pushConstants(1, .{}, null, .{ .count = 8, .dither = dither }, .{}));
}

test "output pattern packs its offset and refuses one that is not finite" {
    const constants = try Output.pushConstants(1, .{}, null, null, .{ .offset = .{ 3, 1 } });
    try testing.expectEqualSlices(f32, &.{ 3, 1, 0, 0 }, &constants.pattern);
    try testing.expectError(error.InvalidPattern, Output.pushConstants(1, .{}, null, null, .{ .offset = .{ std.math.inf(f32), 0 } }));
}
