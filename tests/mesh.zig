const std = @import("std");
const gpu = @import("lenore-gpu");
const res = @import("lenore-resources");

const testing = std.testing;

const box: res.Aabb = .{ .min = .{ -40, -2, 10 }, .max = .{ 60, 30, 210 } };

fn request(vertex_capacity: u32, index_capacity: u32, bounds: res.Aabb) gpu.mesh.HostWritten {
    return .{
        .vertex_capacity = vertex_capacity,
        .index_capacity = index_capacity,
        .colour = true,
        .bounds = bounds,
    };
}

// The distance from the centre to the box's farthest corner, measured as a
// culling test would measure a point against the sphere.
fn farthestCorner(corners: res.Aabb, centre: res.Vec3) f32 {
    var farthest: f32 = 0;
    for (0..8) |corner| {
        const point: res.Vec3 = .{
            if (corner & 1 == 0) corners.min[0] else corners.max[0],
            if (corner & 2 == 0) corners.min[1] else corners.max[1],
            if (corner & 4 == 0) corners.min[2] else corners.max[2],
        };
        const offset = point - centre;
        farthest = @max(farthest, @sqrt(@reduce(.Add, offset * offset)));
    }
    return farthest;
}

test "a host-written mesh has room for a vertex and for an index" {
    try testing.expectError(error.EmptyMesh, gpu.mesh.validateHostWritten(request(0, 6, box)));
    try testing.expectError(error.EmptyMesh, gpu.mesh.validateHostWritten(request(4, 0, box)));
    _ = try gpu.mesh.validateHostWritten(request(1, 1, box));
}

test "a host-written mesh's box is finite and not inverted" {
    const nan = std.math.nan(f32);
    const inf = std.math.inf(f32);
    const refused = [_]res.Aabb{
        .{ .min = .{ nan, 0, 0 }, .max = .{ 1, 1, 1 } },
        .{ .min = .{ 0, -inf, 0 }, .max = .{ 1, 1, 1 } },
        .{ .min = .{ 0, 0, 0 }, .max = .{ 1, 1, inf } },
        .{ .min = .{ 0, 0, 0 }, .max = .{ 1, nan, 1 } },
        .{ .min = .{ 2, 0, 0 }, .max = .{ 1, 1, 1 } },
        .{ .min = .{ 0, 0, 2 }, .max = .{ 1, 1, 1 } },
        // Finite corners, but the span overflows.
        .{ .min = @splat(-3e38), .max = @splat(3e38) },
        // A finite span on every axis, but the sum of the squares does not fit.
        .{ .min = @splat(0), .max = @splat(3e38) },
        // A finite span and a finite sum of the half-spans, but one square
        // overflows: the radius is what has to be finite, not merely the span.
        .{ .min = .{ 0, 0, 0 }, .max = .{ 1e20, 0, 0 } },
    };
    for (refused) |bounds| {
        try testing.expectError(error.InvalidBounds, gpu.mesh.validateHostWritten(request(4, 6, bounds)));
    }

    // A point is a box with nothing inside it but itself.
    const point: res.Aabb = .{ .min = .{ 4, 5, 6 }, .max = .{ 4, 5, 6 } };
    const bounds = try gpu.mesh.validateHostWritten(request(4, 6, point));
    try testing.expectEqual(point.min, bounds.sphere.centre);
    try testing.expectEqual(@as(f32, 0), bounds.sphere.radius);
}

test "a host-written mesh's sphere holds the box it was given" {
    const bounds = try gpu.mesh.validateHostWritten(request(4, 6, box));
    try testing.expectEqual(box.min, bounds.box.min);
    try testing.expectEqual(box.max, bounds.box.max);
    try testing.expectEqual(res.Vec3{ 10, 14, 110 }, bounds.sphere.centre);

    // Every corner is inside, and the farthest is on it, so the sphere is the
    // box's circumscribed one and not merely some sphere around it.
    const farthest = farthestCorner(box, bounds.sphere.centre);
    try testing.expect(farthest <= bounds.sphere.radius);
    try testing.expectApproxEqRel(farthest, bounds.sphere.radius, 1e-6);
}

test "a host-written mesh's sphere holds its box when the centre is rounded" {
    // Spans of a few units in the last place at a million, where the midpoint
    // lies between two floats and the stored centre is not it. A radius taken
    // from the exact midpoint leaves the far corners outside by up to half of
    // that unit on each axis.
    const rounded = [_]res.Aabb{
        .{ .min = .{ 1e6, 0, 0 }, .max = .{ 1000000.0625, 0, 0 } },
        .{ .min = @splat(1e6), .max = @splat(1000000.1875) },
    };
    for (rounded) |corners| {
        const bounds = try gpu.mesh.validateHostWritten(request(4, 6, corners));
        try testing.expect(farthestCorner(corners, bounds.sphere.centre) <= bounds.sphere.radius);
    }
}
