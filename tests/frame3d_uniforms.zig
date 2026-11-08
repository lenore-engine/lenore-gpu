const std = @import("std");
const gpu = @import("lenore-gpu");
const zm = @import("zmath");

const Camera = gpu.Frame3D.Camera;
const Light = gpu.Frame3D.Light;
const mat4 = gpu.Frame3D.mat4;
const testing = std.testing;

// Every field begins on a sixteen-byte row and the block holds nothing but its
// fields: no member is padded, so the shader's rows and these are the same
// rows. Measured on the declarations; the sizes beside them are what the
// compiler reported.
fn expectRows(comptime T: type) !void {
    const info = @typeInfo(T).@"struct";
    var total: usize = 0;
    inline for (info.field_names, info.field_types) |name, field_type| {
        try testing.expectEqual(@as(usize, 0), @offsetOf(T, name) % 16);
        try testing.expectEqual(total, @offsetOf(T, name));
        total += @sizeOf(field_type);
    }
    try testing.expectEqual(total, @sizeOf(T));
}

test "the camera and light blocks are whole rows with no padding" {
    try expectRows(Camera);
    try expectRows(Light);
    try testing.expectEqual(@as(usize, 128), @sizeOf(Camera));
    try testing.expectEqual(@as(usize, 1936), @sizeOf(Light));
}

test "the framebuffer camera flips the matrix's y column and the ray basis's up together" {
    const camera: Camera = .{
        .view_projection = mat4(zm.identity()),
        .position = .{ 1, 2, 3, 0 },
        .ray_right = .{ 1, 0, 0, 0 },
        .ray_up = .{ 0, 1, 0, 0 },
        .ray_front = .{ 0, 0, 1, 0 },
    };
    const flipped = camera.framebuffer();
    try testing.expectEqual(@as(f32, -1), flipped.view_projection[1][1]);
    try testing.expectEqual(@as(f32, 1), flipped.view_projection[0][0]);
    try testing.expectEqual([4]f32{ 0, -1, 0, 0 }, flipped.ray_up);
    try testing.expectEqual(camera.ray_right, flipped.ray_right);
    try testing.expectEqual(camera.position, flipped.position);
}
