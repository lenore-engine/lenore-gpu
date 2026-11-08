// Local fog: one screen-covering triangle into the targets' fog image, after
// the main pass, at half the render extent each way. Each pixel marches its
// view ray through the level's fog volumes, from the near plane to the nearest
// surface of the four colour texels it covers, and writes the light they
// scatter toward the eye and the share of the surface they let through. The
// output pass brings that back to the colour's extent and lays it over, and
// the glaze's draws, recorded after it, take the part in front of them.
//
// A fragment pass rather than compute: it reads the frame's camera and light
// from set 0 and the sun's map from the shadow pass's set, both of which are
// declared to the fragment stage, and writes a colour attachment at the
// fog extent.
//
// Set 1 is this pass's: the surface depth; set 2 the shadow map's and set 3
// the overhead map's, which an application's fog shader may read for a medium
// lying on the ground and the engine's does not. The volumes ride in the frame's
// light block (`Light.fog_volumes`), where every pixel of a wave reads the
// same rows: a uniform read that is all but free, where a texture fetch per
// row at every step and every tap was most of the pass's cost.

const std = @import("std");
const vk = @import("vulkan");
const Context = @import("../device/context.zig").Context;
const descriptors = @import("../binding/descriptors.zig");
const pipeline = @import("../binding/pipeline.zig");
const FrameSet = @import("frame_set.zig").FrameSet;
const ShadowMap = @import("shadow.zig").ShadowMap;
const targets_module = @import("targets.zig");
const uniforms = @import("uniforms.zig");

const Allocator = std.mem.Allocator;
const Targets = targets_module.Targets;

const bindings = [_]descriptors.Binding{
    .{ .slot = 0, .name = "depth", .kind = .combined_image_sampler, .stages = .{ .fragment_bit = true } },
};
const Sets = descriptors.Sets(&bindings);

pub const PushConstants = extern struct {
    // From the framebuffer's device coordinates and depth back to the world:
    // the inverse of the camera block's view-projection, Y flip included.
    inverse_view_projection: uniforms.Mat4 align(16),
    // rgb the share of light the medium scatters rather than absorbs; w the
    // Henyey-Greenstein anisotropy, positive scattering forward.
    scatter: [4]f32 align(16),
    // x the volumes, y the clock in seconds, z steps along each ray, w the
    // share of the ambient light the medium takes.
    march: [4]f32 align(16),
    // xy where the ordered pattern that offsets each ray's steps starts, in
    // texels; z what the fog's own shadow is multiplied by, zero leaving it
    // unshadowed; w how far that shadow's taps reach, in metres.
    pattern: [4]f32 align(16),
};
const push_range: vk.PushConstantRange = .{
    .stage_flags = .{ .fragment_bit = true },
    .offset = 0,
    .size = @sizeOf(PushConstants),
};

pub const Shader = struct {
    spirv: []const u32,
    vertex_entry: [*:0]const u8,
    fragment_entry: [*:0]const u8,
};

pub const Fog = struct {
    context: *const Context,
    sets: Sets,
    layout: vk.PipelineLayout,
    pipeline: vk.Pipeline,
    depth_sampler: vk.Sampler,

    pub const InitError = descriptors.InitError || pipeline.CreateError || vk.DeviceWrapper.CreateSamplerError;

    pub fn init(
        context: *const Context,
        allocator: Allocator,
        frame_set: *const FrameSet,
        shadow: *const ShadowMap,
        overhead: *const ShadowMap,
        targets: *const Targets,
        shader: Shader,
    ) InitError!Fog {
        var sets = try Sets.init(context, allocator, 1);
        errdefer sets.deinit(context, allocator);
        const layout = try pipeline.createLayout(context, .{
            .descriptor_sets = &.{ frame_set.layout(), sets.layout, shadow.setLayout(), overhead.setLayout() },
            .push_constants = &.{push_range},
        });
        errdefer context.device.destroyPipelineLayout(layout, null);
        const module = try pipeline.createModule(context, shader.spirv);
        defer context.device.destroyShaderModule(module, null);
        const fog_pipeline = try pipeline.create(context, .{
            // Every pixel written, nothing blended.
            .mode = .solid,
            .vertex_input = .none,
            .culling = .{ .fixed = .{} },
            .formats = .{ .colour = targets_module.fog_format },
            .layout = layout,
            .stages = .{
                .vertex = .{ .module = module, .entry_point = shader.vertex_entry },
                .fragment = .{ .module = module, .entry_point = shader.fragment_entry },
            },
        });
        errdefer context.device.destroyPipeline(fog_pipeline, null);
        // Depth is read texel by texel: a blend of two depths across an edge is
        // a distance belonging to neither surface.
        const depth_sampler = try context.device.createSampler(&.{
            .mag_filter = .nearest,
            .min_filter = .nearest,
            .mipmap_mode = .nearest,
            .address_mode_u = .clamp_to_edge,
            .address_mode_v = .clamp_to_edge,
            .address_mode_w = .clamp_to_edge,
            .mip_lod_bias = 0,
            .anisotropy_enable = .false,
            .max_anisotropy = 1,
            .compare_enable = .false,
            .compare_op = .always,
            .min_lod = 0,
            .max_lod = 0,
            .border_color = .float_transparent_black,
            .unnormalized_coordinates = .false,
        }, null);
        var fog: Fog = .{
            .context = context,
            .sets = sets,
            .layout = layout,
            .pipeline = fog_pipeline,
            .depth_sampler = depth_sampler,
        };
        fog.rebind(targets);
        return fog;
    }

    // Submitted work using the pass must have completed.
    pub fn deinit(self: *Fog, allocator: Allocator) void {
        const device = self.context.device;
        device.destroySampler(self.depth_sampler, null);
        device.destroyPipeline(self.pipeline, null);
        device.destroyPipelineLayout(self.layout, null);
        self.sets.deinit(self.context, allocator);
        self.* = undefined;
    }

    // After a drained resize, before recording against the replacement depth.
    pub fn rebind(self: *const Fog, targets: *const Targets) void {
        self.write(bindings[0].slot, targets.depth.view, self.depth_sampler);
    }

    fn write(self: *const Fog, slot: u32, view: vk.ImageView, sampler: vk.Sampler) void {
        const info: vk.DescriptorImageInfo = .{ .sampler = sampler, .image_view = view, .image_layout = .shader_read_only_optimal };
        self.context.device.updateDescriptorSets(&.{.{
            .dst_set = self.sets.set(0),
            .dst_binding = slot,
            .dst_array_element = 0,
            .descriptor_count = 1,
            .descriptor_type = .combined_image_sampler,
            .p_image_info = @ptrCast(&info),
            .p_buffer_info = &.{},
            .p_texel_buffer_view = &.{},
        }}, null);
    }

    // After the main pass has closed and left depth sampled. Leaves the fog
    // image sampled for the fragment stages of the glaze's draws and the
    // output.
    pub fn record(
        self: *const Fog,
        command_buffer: vk.CommandBuffer,
        frame_set: *const FrameSet,
        frame: usize,
        shadow: *const ShadowMap,
        overhead: *const ShadowMap,
        targets: *const Targets,
        constants: PushConstants,
    ) void {
        const device = self.context.device;
        device.cmdPipelineBarrier2(command_buffer, &.{ .image_memory_barrier_count = 1, .p_image_memory_barriers = &.{fogBarrier(targets.fog.handle, .to_attachment)} });
        const attachment: vk.RenderingAttachmentInfo = .{
            .image_view = targets.fog.view,
            .image_layout = .color_attachment_optimal,
            .resolve_mode = .{},
            .resolve_image_layout = .undefined,
            // The triangle writes every pixel.
            .load_op = .dont_care,
            .store_op = .store,
            .clear_value = .{ .color = .{ .float_32 = .{ 0, 0, 0, 1 } } },
        };
        // At the fog image's own extent, half the colour's (`fogExtent`).
        const extent = targets.fog_extent;
        device.cmdBeginRendering(command_buffer, &.{
            .render_area = .{ .offset = .{ .x = 0, .y = 0 }, .extent = extent },
            .layer_count = 1,
            .view_mask = 0,
            .color_attachment_count = 1,
            .p_color_attachments = @ptrCast(&attachment),
        });
        device.cmdSetViewport(command_buffer, 0, &.{.{
            .x = 0,
            .y = 0,
            .width = @floatFromInt(extent.width),
            .height = @floatFromInt(extent.height),
            .min_depth = 0,
            .max_depth = 1,
        }});
        device.cmdSetScissor(command_buffer, 0, &.{.{ .offset = .{ .x = 0, .y = 0 }, .extent = extent }});
        device.cmdBindPipeline(command_buffer, .graphics, self.pipeline);
        frame_set.bind(self.context, command_buffer, self.layout, frame);
        device.cmdBindDescriptorSets(command_buffer, .graphics, self.layout, 1, &.{ self.sets.set(0), shadow.set(), overhead.set() }, &.{});
        device.cmdPushConstants(command_buffer, self.layout, push_range.stage_flags, push_range.offset, push_range.size, @ptrCast(&constants));
        device.cmdDraw(command_buffer, 3, 1, 0, 0);
        device.cmdEndRendering(command_buffer);
        device.cmdPipelineBarrier2(command_buffer, &.{ .image_memory_barrier_count = 1, .p_image_memory_barriers = &.{fogBarrier(targets.fog.handle, .to_sampled)} });
    }
};

const Transition = enum { to_attachment, to_sampled };

// Into the attachment, its contents replaced whole, after last frame's reads
// by the glaze's draws and the output, all in fragment stages; out of it for
// this frame's.
fn fogBarrier(handle: vk.Image, transition: Transition) vk.ImageMemoryBarrier2 {
    const range: vk.ImageSubresourceRange = .{ .aspect_mask = .{ .color_bit = true }, .base_mip_level = 0, .level_count = 1, .base_array_layer = 0, .layer_count = 1 };
    return switch (transition) {
        .to_attachment => .{
            .src_stage_mask = .{ .fragment_shader_bit = true },
            .src_access_mask = .{},
            .dst_stage_mask = .{ .color_attachment_output_bit = true },
            .dst_access_mask = .{ .color_attachment_write_bit = true },
            .old_layout = .undefined,
            .new_layout = .color_attachment_optimal,
            .src_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
            .dst_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
            .image = handle,
            .subresource_range = range,
        },
        .to_sampled => .{
            .src_stage_mask = .{ .color_attachment_output_bit = true },
            .src_access_mask = .{ .color_attachment_write_bit = true },
            .dst_stage_mask = .{ .fragment_shader_bit = true },
            .dst_access_mask = .{ .shader_sampled_read_bit = true },
            .old_layout = .color_attachment_optimal,
            .new_layout = .shader_read_only_optimal,
            .src_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
            .dst_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
            .image = handle,
            .subresource_range = range,
        },
    };
}
