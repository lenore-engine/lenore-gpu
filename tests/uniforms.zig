const std = @import("std");
const gpu = @import("lenore-gpu");
const zm = @import("zmath");

const testing = std.testing;

test "a light kind fills only the lanes it owns" {
    // The whole reason the record is not the reference's four tagged vec4s. A
    // directional light has no position and no range, so reading either has to
    // give zero rather than whatever the last light of another kind left there.
    const sun = gpu.uniforms.Light.directional(.{ 1, 0.9, 0.8 }, 3, .{ 0, -1, 0 });
    try testing.expectEqual(gpu.uniforms.Light.Kind.directional, sun.kind);
    try testing.expectEqual([3]f32{ 0, 0, 0 }, sun.position);
    try testing.expectEqual(@as(f32, 0), sun.range);
    try testing.expectEqual(@as(f32, 0), sun.cos_inner);
    try testing.expectEqual(@as(f32, 0), sun.cos_outer);

    const bulb = gpu.uniforms.Light.point(.{ 1, 1, 1 }, 12, .{ 2, 3, 4 }, 10);
    try testing.expectEqual(gpu.uniforms.Light.Kind.point, bulb.kind);
    try testing.expectEqual([3]f32{ 0, 0, 0 }, bulb.direction);
    try testing.expectEqual(@as(f32, 0), bulb.cos_outer);

    const torch = gpu.uniforms.Light.spot(.{ 1, 1, 1 }, 12, .{
        .position = .{ 2, 3, 4 },
        .direction = .{ 0, 0, -1 },
        .range = 10,
        .cos_inner = 0.9,
        .cos_outer = 0.7,
    });
    try testing.expectEqual(gpu.uniforms.Light.Kind.spot, torch.kind);
    try testing.expect(torch.cos_inner > torch.cos_outer);
    try testing.expectEqual([3]f32{ 0, 0, 0 }, torch.half_edge);
    try testing.expectEqual(@as(f32, 0), torch.half_extent);

    const panel = gpu.uniforms.Light.rect(.{ 1, 1, 1 }, 4, .{
        .centre = .{ 0, 3, 0 },
        .direction = .{ 0, -1, 0 },
        .half_edge = .{ 1.5, 0, 0 },
        .half_extent = 0.75,
        .range = 12,
    });
    try testing.expectEqual(gpu.uniforms.Light.Kind.rect, panel.kind);
    try testing.expectEqual(@as(f32, 0), panel.cos_inner);
    try testing.expectEqual(@as(f32, 0), panel.cos_outer);
    try testing.expectEqual([3]f32{ 1.5, 0, 0 }, panel.half_edge);
}

test "a rectangle's second edge follows from its first and the face it emits from" {
    // The record stores one edge and a length, so the shader reconstructs the
    // other edge. That reconstruction is the contract, and it is stated here
    // rather than only in the shader, where nothing on this side could check it.
    const panel = gpu.uniforms.Light.rect(.{ 1, 1, 1 }, 1, .{
        .centre = .{ 0, 3, 0 },
        .direction = .{ 0, -1, 0 },
        .half_edge = .{ 1.5, 0, 0 },
        .half_extent = 0.75,
        .range = 0,
    });

    const perpendicular = zm.normalize3(zm.cross3(
        zm.loadArr3(panel.direction),
        zm.loadArr3(panel.half_edge),
    )) * zm.f32x4s(panel.half_extent);

    // A panel in a ceiling, facing down: its edges span the horizontal plane and
    // neither of them leaves it.
    try testing.expectApproxEqAbs(@as(f32, 0), perpendicular[1], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.75), @abs(perpendicular[2]), 1e-6);

    // And the two edges are perpendicular, which is what makes the four corners
    // a rectangle rather than a parallelogram.
    try testing.expectApproxEqAbs(
        @as(f32, 0),
        zm.dot3(zm.loadArr3(panel.half_edge), perpendicular)[0],
        1e-6,
    );
}

test "the light record is laid out as the shader's array steps through it" {
    // Measured against the compiler's reflection in `tests/shader_reflection.zig`; this is
    // the same statement without the shader, so a change to the record fails
    // here even when the shaders are not rebuilt.
    try testing.expectEqual(@as(usize, 128), @sizeOf(gpu.uniforms.Light));
    try testing.expectEqual(@as(usize, 16), @alignOf(gpu.uniforms.Light));
    try testing.expectEqual(@as(usize, 12), @offsetOf(gpu.uniforms.Light, "kind"));
    try testing.expectEqual(@as(usize, 28), @offsetOf(gpu.uniforms.Light, "intensity"));
    try testing.expectEqual(@as(usize, 44), @offsetOf(gpu.uniforms.Light, "range"));
    try testing.expectEqual(@as(usize, 64), @offsetOf(gpu.uniforms.Light, "half_edge"));
    try testing.expectEqual(@as(usize, 56), @offsetOf(gpu.uniforms.Light, "shadow_layer"));
    try testing.expectEqual(@as(usize, 60), @offsetOf(gpu.uniforms.Light, "shadow_texel_slope"));
    try testing.expectEqual(@as(usize, 76), @offsetOf(gpu.uniforms.Light, "half_extent"));
    try testing.expectEqual(@as(usize, 80), @offsetOf(gpu.uniforms.Light, "shadow_near"));
    try testing.expectEqual(@as(usize, 84), @offsetOf(gpu.uniforms.Light, "clip_enabled"));
    try testing.expectEqual(@as(usize, 96), @offsetOf(gpu.uniforms.Light, "clip_min"));
    try testing.expectEqual(@as(usize, 112), @offsetOf(gpu.uniforms.Light, "clip_max"));
    try testing.expectEqual(@as(u32, 0), gpu.uniforms.Light.point(.{ 1, 1, 1 }, 1, .{ 0, 0, 0 }, 5).clip_enabled);
    try testing.expectEqual(@as(f32, 0.025), gpu.uniforms.Light.point(.{ 1, 1, 1 }, 1, .{ 0, 0, 0 }, 5).shadow_near);
}

test "the lights block begins its array where the shader's does" {
    // A count occupying four bytes and an array wanting sixteen is exactly the
    // case a hand-written mirror gets wrong, and the array then reads one
    // light's worth of the previous one's tail.
    try testing.expectEqual(@as(usize, 16), @offsetOf(gpu.uniforms.Lights, "lights"));
    const shadow_settings = 16 + gpu.uniforms.max_lights * @sizeOf(gpu.uniforms.Light);
    try testing.expectEqual(shadow_settings, @offsetOf(gpu.uniforms.Lights, "local_shadow"));
    try testing.expectEqual(shadow_settings + 16, @offsetOf(gpu.uniforms.Lights, "shadow_view_projection"));
    const ambient = shadow_settings + 16 + gpu.uniforms.max_shadow_layers * 64;
    try testing.expectEqual(ambient, @offsetOf(gpu.uniforms.Lights, "ambient"));
    try testing.expectEqual(ambient + 32, @offsetOf(gpu.uniforms.Lights, "probe_grid"));
    try testing.expectEqual(ambient + 64, @offsetOf(gpu.uniforms.Lights, "debug"));
    try testing.expectEqual(ambient + 80, @offsetOf(gpu.uniforms.Lights, "halo"));
    try testing.expectEqual(ambient + 96, @offsetOf(gpu.uniforms.Lights, "clouds"));
    try testing.expectEqual(ambient + 224, @offsetOf(gpu.uniforms.Lights, "high_clouds"));
    try testing.expectEqual(ambient + 624, @offsetOf(gpu.uniforms.Lights, "box_occlusion"));
    try testing.expectEqual(ambient + 640, @offsetOf(gpu.uniforms.Lights, "occluders"));
    try testing.expectEqual(@as(usize, ambient + 640 + gpu.uniforms.max_occluders * 32 + @sizeOf(gpu.uniforms.Stars) + @sizeOf(gpu.uniforms.Moon)), @sizeOf(gpu.uniforms.Lights));
    // Vulkan specification, Limits: maxUniformBufferRange is at least 16384.
    try testing.expect(@sizeOf(gpu.uniforms.Lights) <= 16384);
}

test "a light casts no local shadow unless it is given a layer" {
    const lamp = gpu.uniforms.Light.point(.{ 1, 1, 1 }, 5, .{ 1, 2, 3 }, 8);
    try testing.expectEqual(gpu.uniforms.no_shadow_layer, lamp.shadow_layer);
    try testing.expectEqual(@as(f32, 0), lamp.shadow_texel_slope);
}

test "filling the block states how much of it is live and leaves the rest alone" {
    var block: gpu.uniforms.Lights = undefined;
    const sun = gpu.uniforms.Light.directional(.{ 1, 1, 1 }, 3, .{ 0, -1, 0 });
    const lamp = gpu.uniforms.Light.point(.{ 0, 1, 0 }, 5, .{ 1, 2, 3 }, 8);

    block.fill(&.{ sun, lamp });
    try testing.expectEqual(@as(u32, 2), block.count[0]);
    try testing.expectEqual(sun, block.lights[0]);
    try testing.expectEqual(lamp, block.lights[1]);

    // A shorter frame after a longer one: the count is what the shader stops
    // at, so the light left behind at index one has to become unreachable
    // rather than be cleared.
    block.fill(&.{lamp});
    try testing.expectEqual(@as(u32, 1), block.count[0]);
    try testing.expectEqual(lamp, block.lights[0]);
    try testing.expectEqual(lamp, block.lights[1]);

    block.fill(&.{});
    try testing.expectEqual(@as(u32, 0), block.count[0]);
}

test "the block's kind values are the ones the shader branches on" {
    // The shader compares against literal 0 to 3, which is what a uint tag
    // reduces to. Reordering the enum here would re-aim every light.
    try testing.expectEqual(@as(u32, 0), @backingInt(gpu.uniforms.Light.Kind.directional));
    try testing.expectEqual(@as(u32, 1), @backingInt(gpu.uniforms.Light.Kind.point));
    try testing.expectEqual(@as(u32, 2), @backingInt(gpu.uniforms.Light.Kind.spot));
    try testing.expectEqual(@as(u32, 3), @backingInt(gpu.uniforms.Light.Kind.rect));
}

test "the flip negates the whole second column, not one entry" {
    // A view-projection is a product, so its second column is not the sparse
    // one a bare perspective matrix has. Negating only the diagonal would leave
    // the other three terms carrying the old sign.
    const matrix: zm.Mat = .{
        zm.f32x4(1, 2, 3, 4),
        zm.f32x4(5, 6, 7, 8),
        zm.f32x4(9, 10, 11, 12),
        zm.f32x4(13, 14, 15, 16),
    };
    const flipped = gpu.uniforms.vulkanClip(matrix);

    inline for (0..4) |row| {
        inline for (0..4) |column| {
            const expected = if (column == 1) -matrix[row][column] else matrix[row][column];
            try testing.expectEqual(expected, flipped[row][column]);
        }
    }
}

test "flipping twice is the identity" {
    const matrix = zm.perspectiveFovRh(std.math.pi / 4.0, 1.7778, 0.1, 100);
    const twice = gpu.uniforms.vulkanClip(gpu.uniforms.vulkanClip(matrix));
    inline for (0..4) |row| {
        inline for (0..4) |column| {
            try testing.expectEqual(matrix[row][column], twice[row][column]);
        }
    }
}

test "a point above the eye lands below the centre of the framebuffer" {
    // The whole point of the flip, stated as the thing it changes. zmath's
    // right-handed builders put the eye at the origin looking down -Z, so a
    // point at +Y is above it.
    const view = zm.lookToRh(zm.f32x4(0, 0, 0, 1), zm.f32x4(0, 0, -1, 0), zm.f32x4(0, 1, 0, 0));
    const projection = zm.perspectiveFovRh(std.math.pi / 4.0, 1, 0.1, 100);
    const view_projection = zm.mul(view, projection);
    const above = zm.f32x4(0, 1, -5, 1);

    const unflipped = zm.mul(above, view_projection);
    try testing.expect(unflipped[1] / unflipped[3] > 0);

    // Device y grows downward once flipped, so the same point is negative,
    // which is the upper half of the window.
    const flipped = zm.mul(above, gpu.uniforms.vulkanClip(view_projection));
    try testing.expect(flipped[1] / flipped[3] < 0);

    // Nothing else moves: x and depth are untouched.
    try testing.expectEqual(unflipped[0], flipped[0]);
    try testing.expectEqual(unflipped[2], flipped[2]);
    try testing.expectEqual(unflipped[3], flipped[3]);
}

test "the camera flip turns the ray basis over with the matrix" {
    // One axis, two representations. A background reconstructing its ray from a
    // basis that was not flipped draws the environment upside down behind a
    // scene that was, and both halves are one call for that reason.
    const camera: gpu.uniforms.Camera = .{
        .view_projection = gpu.mat4(zm.perspectiveFovRh(std.math.pi / 4.0, 1.7778, 0.1, 100)),
        .position = .{ 1, 2, 3, 0 },
        .ray_right = .{ 0.5, 0, 0, 0 },
        .ray_up = .{ 0, 0.3, 0, 0 },
        .ray_front = .{ 0, 0, -1, 0 },
        .previous_view_projection = gpu.mat4(zm.perspectiveFovRh(std.math.pi / 3.0, 1.7778, 0.1, 100)),
    };
    const flipped = gpu.uniforms.vulkanClipCamera(camera);

    inline for (0..4) |row| {
        inline for (0..4) |column| {
            const expected = if (column == 1)
                -camera.view_projection[row][column]
            else
                camera.view_projection[row][column];
            try testing.expectEqual(expected, flipped.block.view_projection[row][column]);
        }
    }

    inline for (0..3) |axis| try testing.expectEqual(-camera.ray_up[axis], flipped.block.ray_up[axis]);

    // Last frame's matrix lives in the same device coordinates as this
    // frame's, or the motion between them carries the flip itself.
    inline for (0..4) |row| {
        inline for (0..4) |column| {
            const expected = if (column == 1)
                -camera.previous_view_projection[row][column]
            else
                camera.previous_view_projection[row][column];
            try testing.expectEqual(expected, flipped.block.previous_view_projection[row][column]);
        }
    }

    // Nothing else is touched. Device x runs the same way on both sides, and
    // the centre ray is on neither axis the flip names.
    try testing.expectEqual(camera.ray_right, flipped.block.ray_right);
    try testing.expectEqual(camera.ray_front, flipped.block.ray_front);
    try testing.expectEqual(camera.position, flipped.block.position);
}

test "the ray a device coordinate names survives the flip" {
    // The property the pair has to hold: a ray built from the flipped basis at
    // a device coordinate lands on that same coordinate under the flipped
    // matrix. Stated against both flipped values at once, because either one
    // alone is consistent with itself.
    const view = zm.lookToRh(zm.f32x4(0, 0, 0, 1), zm.f32x4(0, 0, -1, 0), zm.f32x4(0, 1, 0, 0));
    const half_height = @tan(std.math.pi / 8.0);
    const camera: gpu.uniforms.Camera = .{
        .view_projection = gpu.mat4(zm.mul(view, zm.perspectiveFovRh(std.math.pi / 4.0, 1, 0.1, 100))),
        .position = .{ 0, 0, 0, 0 },
        .ray_right = .{ half_height, 0, 0, 0 },
        .ray_up = .{ 0, half_height, 0, 0 },
        .ray_front = .{ 0, 0, -1, 0 },
        .previous_view_projection = gpu.mat4(zm.identity()),
    };
    const flipped = gpu.uniforms.vulkanClipCamera(camera);

    const device: [2]f32 = .{ 0.4, -0.6 };
    var point = zm.f32x4(0, 0, 0, 1);
    inline for (0..3) |axis| {
        point[axis] = flipped.block.ray_front[axis] +
            flipped.block.ray_right[axis] * device[0] +
            flipped.block.ray_up[axis] * device[1];
    }

    const vp = flipped.block.view_projection;
    const clip = zm.mul(point, zm.Mat{ vp[0], vp[1], vp[2], vp[3] });
    try testing.expectApproxEqAbs(device[0], clip[0] / clip[3], 1e-5);
    try testing.expectApproxEqAbs(device[1], clip[1] / clip[3], 1e-5);
}

// The property the temporal pass relies on: every point, near or far, lands
// exactly the offset away in device coordinates, so a sample pattern means the
// same thing across the whole depth range.
test "a jittered projection moves every point by the offset in device coordinates" {
    const projection = gpu.mat4(zm.perspectiveFovRh(std.math.pi / 3.0, 1.6, 0.1, 100));
    const offset: [2]f32 = .{ 0.0013, -0.0021 };
    const moved = gpu.uniforms.jitterClip(projection, offset);
    for ([_]f32{ -0.2, -3, -40 }) |depth| {
        const point = zm.f32x4(0.3, -0.1, depth, 1);
        const before = zm.mul(point, zm.Mat{ projection[0], projection[1], projection[2], projection[3] });
        const after = zm.mul(point, zm.Mat{ moved[0], moved[1], moved[2], moved[3] });
        try testing.expectApproxEqAbs(before[0] / before[3] + offset[0], after[0] / after[3], 1e-6);
        try testing.expectApproxEqAbs(before[1] / before[3] + offset[1], after[1] / after[3], 1e-6);
        try testing.expectApproxEqAbs(before[2] / before[3], after[2] / after[3], 1e-6);
    }
}

test "the high cloud sheet occupies twenty-five sixteen-byte rows" {
    try testing.expectEqual(@as(usize, 400), @sizeOf(gpu.uniforms.HighClouds));
    try testing.expectEqual(@as(usize, 16), @alignOf(gpu.uniforms.HighClouds));
    const names = .{ "offset", "period", "cover", "altitude", "cirrus_depth", "sheet_depth", "sheet", "wind", "macro_period", "planet_radius", "sun", "padding_sun", "haze", "padding_haze", "fibre_period", "fibre_contrast", "padding_fibres", "bend", "toward_sun", "padding_direction" };
    const offsets = .{ 0, 8, 12, 16, 20, 24, 28, 32, 40, 44, 48, 60, 64, 76, 80, 88, 92, 96, 384, 396 };
    inline for (names, offsets) |name, offset| try testing.expectEqual(@as(usize, offset), @offsetOf(gpu.uniforms.HighClouds, name));
}

test "occluder packing states the count and radius and preserves unused entries" {
    const box: gpu.uniforms.OccluderBox = .{ .min = .{ -1, 0, -2 }, .max = .{ 1, 0.75, 2 } };
    var block: gpu.uniforms.Lights = undefined;
    block.occluders[1] = box;
    block.fillOccluders(.{ .boxes = &.{box}, .radius = 1.25 });
    try testing.expectEqual(@as(u32, 1), block.box_occlusion.count);
    try testing.expectEqual(@as(f32, 1.25), block.box_occlusion.radius);
    try testing.expectEqualDeep(box, block.occluders[0]);
    try testing.expectEqualDeep(box, block.occluders[1]);
    block.fillOccluders(.{});
    try testing.expectEqual(@as(u32, 0), block.box_occlusion.count);
    try testing.expectEqual(@as(usize, 32), @sizeOf(gpu.uniforms.OccluderBox));
    try testing.expectEqual(@as(usize, 16), @offsetOf(gpu.uniforms.OccluderBox, "max"));
}

test "stars uniform rows and disabled defaults" {
    try testing.expectEqual(@as(usize, 80), @sizeOf(gpu.uniforms.Stars));
    try testing.expectEqual(@as(usize, 48), @offsetOf(gpu.uniforms.Stars, "zenith_transmittance"));
    try testing.expectEqual(@as(usize, 64), @offsetOf(gpu.uniforms.Stars, "map_gain"));
    try testing.expectEqual(@as(usize, 76), @offsetOf(gpu.uniforms.Stars, "count"));
    try testing.expectEqual(@as(u32, 0), (gpu.uniforms.Stars{}).count);
}

test "moon std140 layout and absent default" {
    try testing.expectEqual(@as(usize, 64), @sizeOf(gpu.uniforms.Moon));
    try testing.expectEqual(@as(usize, 12), @offsetOf(gpu.uniforms.Moon, "light_index"));
    try testing.expectEqual(@as(usize, 16), @offsetOf(gpu.uniforms.Moon, "toward_sun"));
    try testing.expectEqual(@as(usize, 28), @offsetOf(gpu.uniforms.Moon, "earthshine"));
    try testing.expectEqual(@as(usize, 32), @offsetOf(gpu.uniforms.Moon, "north"));
    try testing.expectEqual(@as(usize, 44), @offsetOf(gpu.uniforms.Moon, "albedo_mean"));
    try testing.expectEqual(@as(usize, 48), @offsetOf(gpu.uniforms.Moon, "radiance"));
    try testing.expectEqual(@as(usize, 60), @offsetOf(gpu.uniforms.Moon, "sin_radius"));
    try testing.expectEqual(@as(u32, 0xffffffff), (gpu.uniforms.Moon{}).light_index);
}
