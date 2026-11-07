const std = @import("std");
const vk = @import("vulkan");
const Context = @import("../device/context.zig").Context;
const descriptors = @import("../binding/descriptors.zig");
const pipeline = @import("../binding/pipeline.zig");
const star_field = @import("../object/star_field.zig");
const Bound = @import("../object/texture_cache.zig").Bound;
const SamplerConfig = @import("lenore-resources").SamplerConfig;
const FrameSet = @import("frame_set.zig").FrameSet;
const Targets = @import("targets.zig").Targets;

const Allocator = std.mem.Allocator;

// Set 1 of the background alone: the stars baked into a cube in the
// catalogue's frame (`lenore-scene` `star_sky`), the moon's albedo map and its
// baked glow (`moon_glow`), a volume. The engine writes black or white
// fallbacks into all three before any frame records.
const bindings = [_]descriptors.Binding{
    .{ .slot = 0, .name = "star_sky", .kind = .combined_image_sampler, .stages = .{ .fragment_bit = true } },
    .{ .slot = 1, .name = "moon_map", .kind = .combined_image_sampler, .stages = .{ .fragment_bit = true } },
    .{ .slot = 2, .name = "moon_glow", .kind = .combined_image_sampler, .stages = .{ .fragment_bit = true } },
};
const Sets = descriptors.Sets(&bindings);

// One level, so no mip filtering; clamped, so a face's edge texel does not
// blend with the opposite edge.
pub const star_sky_sampler: SamplerConfig = .{
    .mipmap_mode = .nearest,
    .address_mode_u = .clamp_to_edge,
    .address_mode_v = .clamp_to_edge,
    .address_mode_w = .clamp_to_edge,
    .anisotropic = false,
};

// Clamped on every axis: the table's last angle is its fade to nothing and
// its azimuth and phase run edge to edge.
pub const moon_glow_sampler = star_sky_sampler;

pub const Shader = struct {
    spirv: []const u32,
    vertex_entry: [*:0]const u8,
    fragment_entry: [*:0]const u8,
};

pub const Sky = struct {
    context: *const Context,
    sets: Sets,
    layout: vk.PipelineLayout,
    pipeline: vk.Pipeline,

    pub const InitError = descriptors.InitError || pipeline.CreateError;

    pub fn init(context: *const Context, allocator: Allocator, frame_set: *const FrameSet, targets: *const Targets, shader: Shader) InitError!Sky {
        var sets = try Sets.init(context, allocator, 1);
        errdefer sets.deinit(context, allocator);
        const layout = try pipeline.createLayout(context, .{ .descriptor_sets = &.{ frame_set.layout(), sets.layout } });
        errdefer context.device.destroyPipelineLayout(layout, null);
        const module = try pipeline.createModule(context, shader.spirv);
        defer context.device.destroyShaderModule(module, null);
        const background = try pipeline.create(context, .{
            .mode = .background,
            .depth_direction = .reversed,
            .vertex_input = .none,
            .culling = .{ .fixed = .{} },
            .formats = .{ .colour = targets.colourFormat(), .depth = targets.depthFormat() },
            .layout = layout,
            .stages = .{
                .vertex = .{ .module = module, .entry_point = shader.vertex_entry },
                .fragment = .{ .module = module, .entry_point = shader.fragment_entry },
            },
        });
        return .{ .context = context, .sets = sets, .layout = layout, .pipeline = background };
    }

    // The caller waits for submitted work using this pipeline before release.
    pub fn deinit(self: *Sky, allocator: Allocator) void {
        self.context.device.destroyPipeline(self.pipeline, null);
        self.context.device.destroyPipelineLayout(self.layout, null);
        self.sets.deinit(self.context, allocator);
        self.* = undefined;
    }

    // Cold paths: the device is idle, and what they name stays alive until it
    // is idle again after the next replacement.
    pub fn setStarSky(self: *const Sky, cube: Bound) void {
        star_field.writeImage(self.context, self.sets.set(0), cube, bindings[0].slot);
    }

    pub fn setMoonMap(self: *const Sky, map: Bound) void {
        star_field.writeImage(self.context, self.sets.set(0), map, bindings[1].slot);
    }

    pub fn setMoonGlow(self: *const Sky, table: Bound) void {
        star_field.writeImage(self.context, self.sets.set(0), table, bindings[2].slot);
    }

    // Inside opaque rendering after its draws, with its viewport and scissor.
    pub fn record(self: *const Sky, command_buffer: vk.CommandBuffer, frame_set: *const FrameSet, frame: usize) void {
        const device = self.context.device;
        device.cmdBindPipeline(command_buffer, .graphics, self.pipeline);
        frame_set.bind(self.context, command_buffer, self.layout, frame);
        device.cmdBindDescriptorSets(command_buffer, .graphics, self.layout, 1, &.{self.sets.set(0)}, &.{});
        device.cmdDraw(command_buffer, 3, 1, 0, 0);
    }
};
