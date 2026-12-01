// The 3D frame's colour and depth at the render extent: the opaque, sky and
// transparent passes draw into them, and the output pass reads the colour.
// Beside the colour the style target, which only opaque surfaces write: what
// a game's style says of each texel beyond its light, for the output to read.
// Beside them the fog pass's light and transmittance, at half the extent, which
// the output pass lays over the colour, and the glaze, the application's
// translucent draws, which it lays over both.
//
// No prepass and no history, so these are the only frame-sized images the
// frame owns. Depth stays sampled because the application's after-main hooks
// read it, as they do on the reference renderer (`renderer.zig`).
//
// The formats are `attachment.zig`'s choice, the same as the reference renderer's:
// a pipeline built against one frame's targets builds against the other's.

const vk = @import("vulkan");
const Context = @import("../device/context.zig").Context;
const image = @import("../object/image.zig");
const memory = @import("../memory/allocator.zig");
const attachment = @import("../pass/attachment.zig");
const pipeline = @import("../binding/pipeline.zig");

pub const CreateError = attachment.CreateError;

// Half floats, not the colour target's packed 11-bit format: a fog's light
// and transmittance change by fractions of a percent from texel to texel, and
// the output pass tells a gradient from a flat surface by that change.
pub const fog_format: vk.Format = .r16g16b16a16_sfloat;

// Half floats for the glaze too: it holds light in the colour target's scale,
// which the output pass tone-maps as it does the surfaces', and a premultiplied
// colour over coverage.
pub const glaze_format: vk.Format = .r16g16b16a16_sfloat;

// Four channels of eight bits, cleared to zero, which is what the sky and a
// texel no surface covers read as. What they mean is the style's
// (`assets/shaders/style/surface.slang` writes them, `frame3d_output.slang`
// reads them); the engine's own style writes zeros.
pub const style_format: vk.Format = .r8g8b8a8_unorm;

// The output's display colour at the render extent, already encoded as the
// swapchain takes it, for the enlarging draw to read texel by texel.
pub const display_format: vk.Format = .r8g8b8a8_unorm;

// The fog at half the render extent each way, rounded up so its last texel
// still covers the colour's last. A fog is smooth over the picture, and its
// march, two octaves of noise per volume at every step, was most of a frame
// inside a room-sized volume (5.84 ms of 7.33 at 643x403 on a Radeon 780M). The output
// pass brings it back to the colour's extent, weighing each fog texel by how
// near its depth is to the texel it lands on, so a figure standing in the fog
// does not pick up the fog behind it at its edge.
pub fn fogExtent(extent: vk.Extent2D) vk.Extent2D {
    return .{ .width = @divCeil(extent.width, 2), .height = @divCeil(extent.height, 2) };
}

pub const Targets = struct {
    colour: image.Image,
    depth: image.Image,
    // rgb the light the fog scatters toward the eye, a what it lets through,
    // at `fog_extent`.
    fog: image.Image,
    // rgb light already multiplied by its coverage, a the coverage, at the
    // render extent.
    glaze: image.Image,
    // At the render extent, beside the colour.
    style: image.Image,
    display: image.Image,
    extent: vk.Extent2D,
    fog_extent: vk.Extent2D,

    pub fn init(context: *const Context, memory_allocator: *memory.MemoryAllocator, extent: vk.Extent2D) CreateError!Targets {
        var colour = try attachment.createHdr(context, memory_allocator, extent);
        errdefer colour.deinit();
        var depth = try attachment.createDepth(context, memory_allocator, extent);
        errdefer depth.deinit();
        const fog_extent = fogExtent(extent);
        var fog = try image.Image.init(context, memory_allocator, .{
            .width = fog_extent.width,
            .height = fog_extent.height,
            .format = fog_format,
            .usage = .{ .color_attachment_bit = true, .sampled_bit = true },
        });
        errdefer fog.deinit();
        var glaze = try image.Image.init(context, memory_allocator, .{
            .width = extent.width,
            .height = extent.height,
            .format = glaze_format,
            .usage = .{ .color_attachment_bit = true, .sampled_bit = true },
        });
        errdefer glaze.deinit();
        var style = try image.Image.init(context, memory_allocator, .{
            .width = extent.width,
            .height = extent.height,
            .format = style_format,
            .usage = .{ .color_attachment_bit = true, .sampled_bit = true },
        });
        errdefer style.deinit();
        const display = try image.Image.init(context, memory_allocator, .{
            .width = extent.width,
            .height = extent.height,
            .format = display_format,
            .usage = .{ .color_attachment_bit = true, .sampled_bit = true },
        });
        return .{ .colour = colour, .depth = depth, .fog = fog, .glaze = glaze, .style = style, .display = display, .extent = extent, .fog_extent = fog_extent };
    }

    pub fn deinit(self: *Targets) void {
        self.display.deinit();
        self.style.deinit();
        self.glaze.deinit();
        self.fog.deinit();
        self.depth.deinit();
        self.colour.deinit();
        self.* = undefined;
    }

    // Every image again at `extent`. The new set is made before the old is
    // released, so a failure leaves the old set as it was. The caller drains
    // the device first: a frame in flight may still be writing the old ones.
    pub fn resize(self: *Targets, context: *const Context, memory_allocator: *memory.MemoryAllocator, extent: vk.Extent2D) CreateError!void {
        const next = try init(context, memory_allocator, extent);
        self.deinit();
        self.* = next;
    }

    pub fn colourFormat(self: *const Targets) vk.Format {
        return self.colour.format;
    }

    pub fn depthFormat(self: *const Targets) vk.Format {
        return self.depth.format;
    }

    pub fn glazeFormat(self: *const Targets) vk.Format {
        return self.glaze.format;
    }

    // What a pipeline drawn inside the main rendering declares: the colour,
    // the style target after it and the depth.
    pub fn mainFormats(self: *const Targets) pipeline.Formats {
        return .{ .colour = self.colour.format, .extra = self.style.format, .depth = self.depth.format };
    }
};
