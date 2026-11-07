// The 3D frame's colour and depth at the render extent: the opaque, sky and
// transparent passes draw into them, and the output pass reads the colour.
// Beside them the fog pass's light and transmittance, which the output pass
// lays over the colour.
//
// No prepass and no history, so these are the only frame-sized images the
// frame owns. Depth stays sampled because the application's after-main hooks
// read it, as they do on the stage-6 frame.
//
// The formats are `attachment.zig`'s choice, the same as the stage-6 frame's:
// a pipeline built against one frame's targets builds against the other's.

const vk = @import("vulkan");
const Context = @import("../device/context.zig").Context;
const image = @import("../object/image.zig");
const memory = @import("../memory/allocator.zig");
const attachment = @import("../pass/attachment.zig");

pub const CreateError = attachment.CreateError;

// Half floats, not the colour target's packed 11-bit format: a fog's light
// and transmittance change by fractions of a percent from texel to texel, and
// the output pass tells a gradient from a flat surface by that change.
pub const fog_format: vk.Format = .r16g16b16a16_sfloat;

// The output's display colour at the render extent, already encoded as the
// swapchain takes it, for the enlarging draw to read texel by texel.
pub const display_format: vk.Format = .r8g8b8a8_unorm;

pub const Targets = struct {
    colour: image.Image,
    depth: image.Image,
    // rgb the light the fog scatters toward the eye, a what it lets through.
    fog: image.Image,
    display: image.Image,
    extent: vk.Extent2D,

    pub fn init(context: *const Context, memory_allocator: *memory.MemoryAllocator, extent: vk.Extent2D) CreateError!Targets {
        var colour = try attachment.createHdr(context, memory_allocator, extent);
        errdefer colour.deinit();
        var depth = try attachment.createDepth(context, memory_allocator, extent);
        errdefer depth.deinit();
        var fog = try image.Image.init(context, memory_allocator, .{
            .width = extent.width,
            .height = extent.height,
            .format = fog_format,
            .usage = .{ .color_attachment_bit = true, .sampled_bit = true },
        });
        errdefer fog.deinit();
        const display = try image.Image.init(context, memory_allocator, .{
            .width = extent.width,
            .height = extent.height,
            .format = display_format,
            .usage = .{ .color_attachment_bit = true, .sampled_bit = true },
        });
        return .{ .colour = colour, .depth = depth, .fog = fog, .display = display, .extent = extent };
    }

    pub fn deinit(self: *Targets) void {
        self.display.deinit();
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
};
