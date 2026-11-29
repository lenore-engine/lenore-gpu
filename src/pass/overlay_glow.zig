const std = @import("std");
const vk = @import("vulkan");

const Context = @import("../device/context.zig").Context;
const bloom = @import("bloom.zig");
const image = @import("../object/image.zig");
const memory = @import("../memory/allocator.zig");
const pass = @import("scene.zig");
const pipeline = @import("../binding/pipeline.zig");
const post = @import("post.zig");

const Allocator = std.mem.Allocator;

// Glow over a two-dimensional application's picture: the overlay is drawn into
// an image of its own instead of the presentable one, the bloom chain is run
// over that image, and one covering triangle writes the picture with the chain
// added into the presentable image.
//
// What the overlay draws is display colour with premultiplied alpha, so the
// chain's input is not radiance and nothing here exposes or tone maps it. The
// threshold in `bloom.Settings` is then a statement about display colour, where
// one is white: a look that is meant to light everything bright asks for a
// threshold below one or for a `minimum` above zero.
//
// The target is one image rather than one per frame in flight, as the
// renderer's HDR target is. Every use of it is on the one queue, and the
// barrier that opens the next frame's overlay waits for the colour output of
// everything before it, which by the rule that a source stage includes every
// logically earlier stage (Vulkan specification, Pipeline Stages) covers the
// previous frame's samples of it as well.

// Half floats with alpha. The renderer's first HDR candidate has no alpha
// channel, and the overlay's coverage is what the composite hands the
// compositor; eight bits per channel would band where the chain's levels are
// summed.
pub const target_format: vk.Format = .r16g16b16a16_sfloat;

const target_usage: vk.ImageUsageFlags = .{ .color_attachment_bit = true, .sampled_bit = true };

// What the composite needs from the shader words. The vertex stage and the two
// bindings are the post pass's, so the words are the post pass's too, with a
// third fragment stage that writes display colour.
pub const Shader = struct {
    spirv: []const u32,
    vertex_entry: [*:0]const u8,
    fragment_entry: [*:0]const u8,
};

// Dark rows across the whole picture, glow included, as a screen with visible
// lines has them: one in every `period` pixels of the presentable image keeps
// `1 - depth` of its light. In pixels and not in an application's units, so
// that each line is one whole row however the surface is scaled. A period
// below two draws none.
pub const Scanlines = struct {
    period: u32 = 0,
    depth: f32 = 0,
};

pub const Settings = struct {
    bloom: bloom.Settings = .{},
    scanlines: Scanlines = .{},
};

// The picture as worn tape on a curved tube shows it, for one frame: the
// composite bends it about the middle by `curve` (the share by which a corner
// is pulled toward the middle; outside the bent picture is opaque black),
// splits red and blue `chroma` pixels apart, and with `noise` from zero to
// one shakes rows sideways and lays grain and a rolling band over it, moving
// with `time` in seconds. `tear` throws chunks of rows sideways by up to that
// many pixels, new chunks twenty times a second. All zero but `time` draws the
// picture as it is. Read by the
// composite where an application's post bytes would be, since no
// application owns that push block.
pub const Tape = extern struct {
    curve: f32 = 0,
    chroma: f32 = 0,
    noise: f32 = 0,
    time: f32 = 0,
    tear: f32 = 0,
};

pub const InitError = image.InitError ||
    bloom.InitError ||
    bloom.SettingsError ||
    pipeline.CreateError ||
    // A depth outside zero to one, or not a number.
    error{InvalidScanlines};

pub const OverlayGlow = struct {
    context: *const Context,
    memory_allocator: *memory.MemoryAllocator,
    allocator: Allocator,

    target: image.Image,
    chain: bloom.BloomPass,
    settings: Settings,
    look: bloom.Look,

    module: vk.ShaderModule,
    layout: vk.PipelineLayout,
    composite: vk.Pipeline,
    sets: post.Sets,

    pub fn init(
        context: *const Context,
        memory_allocator: *memory.MemoryAllocator,
        allocator: Allocator,
        extent: vk.Extent2D,
        // The presentable image's, which the composite writes.
        present_format: vk.Format,
        settings: Settings,
        chain_shader: bloom.Shader,
        composite_shader: Shader,
    ) InitError!OverlayGlow {
        var target = try createTarget(context, memory_allocator, extent);
        errdefer target.deinit();

        var chain = try bloom.BloomPass.init(
            context,
            memory_allocator,
            allocator,
            extent,
            target_format,
            target.view,
            chain_shader,
        );
        errdefer chain.deinit();
        if (!(settings.scanlines.depth >= 0 and settings.scanlines.depth <= 1)) return error.InvalidScanlines;
        const look = try bloom.resolve(settings.bloom, chain.levelCount());

        const module = try pipeline.createModule(context, composite_shader.spirv);
        errdefer context.device.destroyShaderModule(module, null);

        var sets = try post.Sets.init(context, allocator, 1);
        errdefer sets.deinit(context, allocator);

        const layout = try pipeline.createLayout(context, .{
            .descriptor_sets = &.{sets.layout},
            .push_constants = &.{post.push_constant_range},
        });
        errdefer context.device.destroyPipelineLayout(layout, null);

        const composite = try pipeline.create(context, post.config(
            layout,
            module,
            composite_shader.vertex_entry,
            composite_shader.fragment_entry,
            present_format,
        ));
        errdefer context.device.destroyPipeline(composite, null);

        var self: OverlayGlow = .{
            .context = context,
            .memory_allocator = memory_allocator,
            .allocator = allocator,
            .target = target,
            .chain = chain,
            .settings = settings,
            .look = look,
            .module = module,
            .layout = layout,
            .composite = composite,
            .sets = sets,
        };
        self.writeSources();
        return self;
    }

    // Vulkan specification, vkDestroyPipeline and the rest: every submission
    // naming any of these must have completed. The caller drains the device.
    pub fn deinit(self: *OverlayGlow) void {
        const device = self.context.device;
        device.destroyPipeline(self.composite, null);
        device.destroyPipelineLayout(self.layout, null);
        self.sets.deinit(self.context, self.allocator);
        device.destroyShaderModule(self.module, null);
        self.chain.deinit();
        self.target.deinit();
        self.* = undefined;
    }

    // A new size: a new target and chain, and the set rewritten to name them.
    // The caller drains the device first, as for `deinit`.
    //
    // Candidate first: the old target is destroyed only once the new one
    // exists, so a resize that cannot be honoured leaves a glow that draws.
    // The look is resolved again because the chain's depth follows the size
    // and the composite's weight follows the depth.
    pub fn recreate(self: *OverlayGlow, extent: vk.Extent2D) InitError!void {
        var target = try createTarget(self.context, self.memory_allocator, extent);
        errdefer target.deinit();
        try self.chain.recreate(extent, target.view);
        self.target.deinit();
        self.target = target;
        self.look = try bloom.resolve(self.settings.bloom, self.chain.levelCount());
        self.writeSources();
    }

    pub fn targetExtent(self: *const OverlayGlow) vk.Extent2D {
        return .{ .width = self.target.width, .height = self.target.height };
    }

    // Opens the rendering the overlay draws into, cleared to `colour`.
    //
    // The post pass's opening serves: its barrier discards what the image
    // held, which a clear replaces anyway, and waits on colour output, which
    // is what the paragraph at the top of the file needs.
    pub fn begin(self: *const OverlayGlow, command_buffer: vk.CommandBuffer, colour: [4]f32) void {
        post.beginCleared(self.context, command_buffer, self.asTarget(), colour);
    }

    // Closes the overlay's rendering, runs the chain over it and writes the
    // composite into `present`, leaving that image ready to be presented.
    // `quiet` are rectangles of the picture, in its pixels, that give no glow
    // (`bloom.BloomPass.record`); `tape` is how this frame is played.
    pub fn end(self: *const OverlayGlow, command_buffer: vk.CommandBuffer, present: post.Target, quiet: []const vk.Rect2D, tape: Tape) void {
        const device = self.context.device;
        device.cmdEndRendering(command_buffer);

        const barriers = [_]vk.ImageMemoryBarrier2{sampledBarrier(self.target.handle)};
        device.cmdPipelineBarrier2(command_buffer, &.{
            .image_memory_barrier_count = barriers.len,
            .p_image_memory_barriers = &barriers,
        });

        // One, because the picture is display colour and has no exposure.
        self.chain.record(command_buffer, self.look, 1, quiet);

        post.begin(self.context, command_buffer, present);
        device.cmdBindPipeline(command_buffer, .graphics, self.composite);
        device.cmdBindDescriptorSets(command_buffer, .graphics, self.layout, 0, &.{self.sets.set(0)}, &.{});
        // Infallible: an exposure of one is valid, and the look came from
        // `bloom.resolve`.
        var constants = post.pushConstants(.{ .application = .of(tape) }, self.look) catch unreachable;
        constants.scanline_period = @floatFromInt(self.settings.scanlines.period);
        constants.scanline_depth = self.settings.scanlines.depth;
        device.cmdPushConstants(
            command_buffer,
            self.layout,
            post.push_constant_range.stage_flags,
            post.push_constant_range.offset,
            post.push_constant_range.size,
            @ptrCast(&constants),
        );
        device.cmdDraw(command_buffer, post.vertex_count, 1, 0, 0);
        post.end(self.context, command_buffer, present);
    }

    fn asTarget(self: *const OverlayGlow) post.Target {
        return .{ .image = self.target.handle, .view = self.target.view, .extent = self.targetExtent() };
    }

    // The picture is read one texel to a pixel, so the chain's filtering
    // sampler reads it exactly at texel centres and a second sampler would buy
    // nothing.
    fn writeSources(self: *OverlayGlow) void {
        post.write(self.context, &self.sets, .{
            .view = self.target.view,
            .sampler = self.chain.compositeSampler(),
            .bloom_view = self.chain.compositeView(),
            .bloom_sampler = self.chain.compositeSampler(),
            .depth_view = null,
        });
    }
};

fn createTarget(
    context: *const Context,
    memory_allocator: *memory.MemoryAllocator,
    extent: vk.Extent2D,
) image.InitError!image.Image {
    return image.Image.init(context, memory_allocator, .{
        .width = extent.width,
        .height = extent.height,
        .format = target_format,
        .usage = target_usage,
        .kind = .colour,
    });
}

// The overlay's writes made visible to the chain's first step, which samples
// the target in the layout the post pass's set declares for it.
fn sampledBarrier(handle: vk.Image) vk.ImageMemoryBarrier2 {
    return .{
        .src_stage_mask = .{ .color_attachment_output_bit = true },
        .src_access_mask = .{ .color_attachment_write_bit = true },
        .dst_stage_mask = .{ .fragment_shader_bit = true },
        .dst_access_mask = .{ .shader_read_bit = true },
        .old_layout = .color_attachment_optimal,
        .new_layout = pass.sampled_layout,
        .src_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
        .dst_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
        .image = handle,
        .subresource_range = .{
            .aspect_mask = .{ .color_bit = true },
            .base_mip_level = 0,
            .level_count = 1,
            .base_array_layer = 0,
            .layer_count = 1,
        },
    };
}
