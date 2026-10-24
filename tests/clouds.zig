const std = @import("std");
const vk = @import("vulkan");
const gpu = @import("lenore-gpu");

const testing = std.testing;
const clouds = gpu.CloudPass;

test "the march is one texel per 4x4 block, rounding up, never empty" {
    try testing.expectEqual(vk.Extent2D{ .width = 480, .height = 300 }, clouds.marchExtent(.{ .width = 1920, .height = 1200 }));
    try testing.expectEqual(vk.Extent2D{ .width = 321, .height = 1 }, clouds.marchExtent(.{ .width = 1281, .height = 1 }));
}

test "sixteen frames march every pixel of a block once" {
    var seen: [16]bool = @splat(false);
    for (0..16) |frame| {
        const at = clouds.refreshOffset(frame);
        try testing.expect(at[0] < clouds.block and at[1] < clouds.block);
        const index = at[1] * clouds.block + at[0];
        try testing.expect(!seen[index]);
        seen[index] = true;
    }
    try testing.expectEqual(clouds.refreshOffset(3), clouds.refreshOffset(3 + 16 * 1000));
}

test "every four frames take one pixel from each quarter of the block" {
    for (0..4) |run| {
        var quarters: [4]bool = @splat(false);
        for (0..4) |within| {
            const at = clouds.refreshOffset(run * 4 + within);
            const quarter = (at[1] / 2) * 2 + at[0] / 2;
            try testing.expect(!quarters[quarter]);
            quarters[quarter] = true;
        }
    }
}
