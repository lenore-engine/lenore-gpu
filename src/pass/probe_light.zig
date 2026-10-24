const std = @import("std");
const vk = @import("vulkan");

const Buffer = @import("../object/buffer.zig").Buffer;
const Context = @import("../device/context.zig").Context;
const ao = @import("ao.zig");
const descriptors = @import("../binding/descriptors.zig");
const FrameSet = @import("../binding/frame_set.zig").FrameSet;
const image = @import("../object/image.zig");
const memory = @import("../memory/allocator.zig");
const pass = @import("scene.zig");
const pipeline = @import("../binding/pipeline.zig");
const probes = @import("probes.zig");
const uniforms = @import("../binding/uniforms.zig");

const Allocator = std.mem.Allocator;

// The probe field's light at half the target's resolution, between the depth
// prepass and the shaded pass. Reading eight probes per pixel cost the main
// pass 1.8 ms of its 4.7 on Reclaim's base at 1920x1200 (measured
// 2026-10-20); the field's light is smooth, so a quarter of the pixels look
// it up and the main pass upsamples by distance.
//
// This owns the two half-resolution images, a sampler, one descriptor set and
// the pipeline. The set holds the camera depth at slot 0 and the field's two
// buffers at the slots the scene set gives them, so `probes.writeScene`
// writes either. The frame set is bound at set 0 for the light block.

// Both images: three channels of light and one of either a share or a
// distance. Half floats hold the light's range; the distance is compared
// relative to itself, so its eleven bits of mantissa are enough. Vulkan
// specification, Required Format Support: R16G16B16A16_SFLOAT must be
// rendered to and sampled.
pub const format: vk.Format = .r16g16b16a16_sfloat;

const usage: vk.ImageUsageFlags = .{ .color_attachment_bit = true, .sampled_bit = true };

// Mirrors `ProbeLightPush` in probe_light.slang.
pub const PushConstants = extern struct {
    inverse_view_projection: uniforms.Mat4 align(16),
    eye: [4]f32,
    extent: [2]f32,
    padding: [2]f32 = .{ 0, 0 },
};

pub const push_constant_range: vk.PushConstantRange = .{
    .stage_flags = .{ .fragment_bit = true },
    .offset = 0,
    .size = @sizeOf(PushConstants),
};

pub const bindings = [_]descriptors.Binding{
    .{ .slot = 0, .name = "depth_map", .kind = .combined_image_sampler, .stages = .{ .fragment_bit = true } },
} ++ probes.scene_bindings;

pub const Sets = descriptors.Sets(&bindings);

// The results' slots in the scene set, which the renderer joins with the
// others there.
pub const scene_bindings = [_]descriptors.Binding{
    .{ .slot = 10, .name = "probe_light", .kind = .combined_image_sampler, .stages = .{ .fragment_bit = true } },
    .{ .slot = 11, .name = "probe_light_along", .kind = .combined_image_sampler, .stages = .{ .fragment_bit = true } },
};

pub const Shader = struct {
    spirv: []const u32,
    vertex_entry: [*:0]const u8,
    fragment_entry: [*:0]const u8,
};

pub const InitError = image.InitError ||
    descriptors.InitError ||
    pipeline.CreateError ||
    vk.DeviceWrapper.CreateSamplerError;

// What a frame gives the pass: the camera block's matrix, inverted, and the
// eye.
pub const Frame = struct {
    inverse_view_projection: uniforms.Mat4,
    eye: [3]f32,
};

pub const ProbeLightPass = struct {
    context: *const Context,
    memory_allocator: *memory.MemoryAllocator,
    allocator: Allocator,

    sampler: vk.Sampler,
    module: vk.ShaderModule,
    layout: vk.PipelineLayout,
    pipeline: vk.Pipeline,
    sets: Sets,

    // Replaced by a resize.
    irradiance: image.Image,
    along: image.Image,
    target: vk.Extent2D,

    pub fn init(
        context: *const Context,
        memory_allocator: *memory.MemoryAllocator,
        allocator: Allocator,
        target: vk.Extent2D,
        depth_view: vk.ImageView,
        frame_layout: vk.DescriptorSetLayout,
        shader: Shader,
    ) InitError!ProbeLightPass {
        const sampler = try createSampler(context);
        errdefer context.device.destroySampler(sampler, null);
        const module = try pipeline.createModule(context, shader.spirv);
        errdefer context.device.destroyShaderModule(module, null);
        var sets = try Sets.init(context, allocator, 1);
        errdefer sets.deinit(context, allocator);

        const layout = try pipeline.createLayout(context, .{
            .descriptor_sets = &.{ frame_layout, sets.layout },
            .push_constants = &.{push_constant_range},
        });
        errdefer context.device.destroyPipelineLayout(layout, null);

        const built = try pipeline.create(context, .{
            .mode = .solid,
            .vertex_input = .none,
            .culling = .{ .fixed = .{} },
            .formats = .{ .colour = format, .colour_count = 2 },
            .layout = layout,
            .stages = .{
                .vertex = .{ .module = module, .entry_point = shader.vertex_entry },
                .fragment = .{ .module = module, .entry_point = shader.fragment_entry },
            },
        });
        errdefer context.device.destroyPipeline(built, null);

        var self: ProbeLightPass = .{
            .context = context,
            .memory_allocator = memory_allocator,
            .allocator = allocator,
            .sampler = sampler,
            .module = module,
            .layout = layout,
            .pipeline = built,
            .sets = sets,
            .irradiance = undefined,
            .along = undefined,
            .target = target,
        };
        try self.createImages(target, depth_view);
        return self;
    }

    // Vulkan specification, vkDestroyPipeline and the rest: every submission
    // naming any of these must have completed. The caller drains the device.
    pub fn deinit(self: *ProbeLightPass) void {
        const device = self.context.device;
        self.destroyImages();
        device.destroyPipeline(self.pipeline, null);
        device.destroyPipelineLayout(self.layout, null);
        self.sets.deinit(self.context, self.allocator);
        device.destroyShaderModule(self.module, null);
        device.destroySampler(self.sampler, null);
        self.* = undefined;
    }

    // Candidate first, as `AoPass.recreate` is: a resize that cannot be
    // honoured leaves a pass that still draws.
    pub fn recreate(self: *ProbeLightPass, target: vk.Extent2D, depth_view: vk.ImageView) InitError!void {
        const previous = self.*;
        self.createImages(target, depth_view) catch |err| {
            self.* = previous;
            return err;
        };
        var old = previous;
        old.destroyImages();
    }

    fn createImages(self: *ProbeLightPass, target: vk.Extent2D, depth_view: vk.ImageView) InitError!void {
        const half = ao.halfExtent(target);
        var irradiance = try image.Image.init(self.context, self.memory_allocator, .{
            .width = half.width,
            .height = half.height,
            .format = format,
            .usage = usage,
        });
        errdefer irradiance.deinit();
        const along = try image.Image.init(self.context, self.memory_allocator, .{
            .width = half.width,
            .height = half.height,
            .format = format,
            .usage = usage,
        });
        self.irradiance = irradiance;
        self.along = along;
        self.target = target;
        self.writeDepth(depth_view);
    }

    fn destroyImages(self: *ProbeLightPass) void {
        self.along.deinit();
        self.irradiance.deinit();
    }

    fn writeDepth(self: *const ProbeLightPass, depth_view: vk.ImageView) void {
        const info = vk.DescriptorImageInfo{ .sampler = self.sampler, .image_view = depth_view, .image_layout = ao.depth_read_layout };
        const writes = [_]vk.WriteDescriptorSet{.{
            .dst_set = self.sets.set(0),
            .dst_binding = bindings[0].slot,
            .dst_array_element = 0,
            .descriptor_count = 1,
            .descriptor_type = bindings[0].kind,
            .p_image_info = @ptrCast(&info),
            .p_buffer_info = &no_buffers,
            .p_texel_buffer_view = &no_texel_buffers,
        }};
        self.context.device.updateDescriptorSets(&writes, null);
    }

    // Points the pass's set at a field's buffers, as `probes.writeScene` does
    // the scene set's. When no frame is in flight.
    pub fn setField(self: *const ProbeLightPass, sh_buffer: *const Buffer, moment_buffer: *const Buffer) void {
        probes.writeScene(self.context, self.sets.set(0), sh_buffer, moment_buffer);
    }

    // Points the scene set's two slots at the results. At init and at each
    // resize, when no frame is in flight. Read texel by texel, so the sampler
    // filters nothing.
    pub fn writeResults(self: *const ProbeLightPass, scene_set: vk.DescriptorSet) void {
        const infos = [scene_bindings.len]vk.DescriptorImageInfo{
            .{ .sampler = self.sampler, .image_view = self.irradiance.view, .image_layout = pass.sampled_layout },
            .{ .sampler = self.sampler, .image_view = self.along.view, .image_layout = pass.sampled_layout },
        };
        var writes: [scene_bindings.len]vk.WriteDescriptorSet = undefined;
        for (&writes, scene_bindings, &infos) |*write, binding, *info| {
            write.* = .{
                .dst_set = scene_set,
                .dst_binding = binding.slot,
                .dst_array_element = 0,
                .descriptor_count = 1,
                .descriptor_type = binding.kind,
                .p_image_info = @ptrCast(info),
                .p_buffer_info = &no_buffers,
                .p_texel_buffer_view = &no_texel_buffers,
            };
        }
        self.context.device.updateDescriptorSets(&writes, null);
    }

    fn extent(self: *const ProbeLightPass) vk.Extent2D {
        return .{ .width = self.irradiance.width, .height = self.irradiance.height };
    }

    // Between the prepass and the shaded pass. On entry the camera depth is
    // the prepass's attachment, and on exit it is that attachment again; both
    // results are left sampled for the main pass. The frame set is bound at
    // `frame_index`'s offsets for the light block.
    pub fn record(
        self: *const ProbeLightPass,
        command_buffer: vk.CommandBuffer,
        depth_image: vk.Image,
        frame_set: *const FrameSet,
        frame_index: usize,
        frame: Frame,
    ) void {
        const device = self.context.device;
        const half = self.extent();
        const opening = [_]vk.ImageMemoryBarrier2{
            ao.depthToRead(depth_image),
            ao.colourBarrier(self.irradiance.handle, .discard_to_attachment),
            ao.colourBarrier(self.along.handle, .discard_to_attachment),
        };
        device.cmdPipelineBarrier2(command_buffer, &.{
            .image_memory_barrier_count = opening.len,
            .p_image_memory_barriers = &opening,
        });

        const colours = [_]vk.RenderingAttachmentInfo{ attachment(self.irradiance.view), attachment(self.along.view) };
        device.cmdBeginRendering(command_buffer, &.{
            .render_area = .{ .offset = .{ .x = 0, .y = 0 }, .extent = half },
            .layer_count = 1,
            .view_mask = 0,
            .color_attachment_count = colours.len,
            .p_color_attachments = &colours,
        });
        device.cmdSetViewport(command_buffer, 0, &.{pass.viewport(half)});
        device.cmdSetScissor(command_buffer, 0, &.{pass.scissor(half)});
        device.cmdBindPipeline(command_buffer, .graphics, self.pipeline);
        frame_set.bind(self.context, command_buffer, self.layout, frame_index);
        device.cmdBindDescriptorSets(command_buffer, .graphics, self.layout, 1, &.{self.sets.set(0)}, &.{});
        var block: PushConstants = .{
            .inverse_view_projection = frame.inverse_view_projection,
            .eye = .{ frame.eye[0], frame.eye[1], frame.eye[2], 1 },
            .extent = .{ @floatFromInt(self.target.width), @floatFromInt(self.target.height) },
        };
        device.cmdPushConstants(
            command_buffer,
            self.layout,
            push_constant_range.stage_flags,
            push_constant_range.offset,
            push_constant_range.size,
            @ptrCast(&block),
        );
        device.cmdDraw(command_buffer, ao.vertex_count, 1, 0, 0);
        device.cmdEndRendering(command_buffer);

        const closing = [_]vk.ImageMemoryBarrier2{
            ao.depthToAttachment(depth_image),
            ao.colourBarrier(self.irradiance.handle, .attachment_to_sampled),
            ao.colourBarrier(self.along.handle, .attachment_to_sampled),
        };
        device.cmdPipelineBarrier2(command_buffer, &.{
            .image_memory_barrier_count = closing.len,
            .p_image_memory_barriers = &closing,
        });
    }

    // With no field the results are never read, but the main pass's
    // descriptors name them, so they are moved into the sampled layout once.
    pub fn recordClear(self: *const ProbeLightPass, command_buffer: vk.CommandBuffer) void {
        const device = self.context.device;
        const opening = [_]vk.ImageMemoryBarrier2{
            ao.colourBarrier(self.irradiance.handle, .discard_to_attachment),
            ao.colourBarrier(self.along.handle, .discard_to_attachment),
        };
        device.cmdPipelineBarrier2(command_buffer, &.{
            .image_memory_barrier_count = opening.len,
            .p_image_memory_barriers = &opening,
        });
        var colours = [_]vk.RenderingAttachmentInfo{ attachment(self.irradiance.view), attachment(self.along.view) };
        for (&colours) |*colour| {
            colour.load_op = .clear;
            colour.clear_value = .{ .color = .{ .float_32 = .{ 0, 0, 0, 0 } } };
        }
        device.cmdBeginRendering(command_buffer, &.{
            .render_area = .{ .offset = .{ .x = 0, .y = 0 }, .extent = self.extent() },
            .layer_count = 1,
            .view_mask = 0,
            .color_attachment_count = colours.len,
            .p_color_attachments = &colours,
        });
        device.cmdEndRendering(command_buffer);
        const closing = [_]vk.ImageMemoryBarrier2{
            ao.colourBarrier(self.irradiance.handle, .attachment_to_sampled),
            ao.colourBarrier(self.along.handle, .attachment_to_sampled),
        };
        device.cmdPipelineBarrier2(command_buffer, &.{
            .image_memory_barrier_count = closing.len,
            .p_image_memory_barriers = &closing,
        });
    }
};

fn attachment(view: vk.ImageView) vk.RenderingAttachmentInfo {
    return .{
        .image_view = view,
        .image_layout = .color_attachment_optimal,
        .resolve_mode = .{},
        .resolve_image_layout = .undefined,
        // Every texel is written by the covering triangle.
        .load_op = .dont_care,
        .store_op = .store,
        .clear_value = undefined,
    };
}

fn createSampler(context: *const Context) vk.DeviceWrapper.CreateSamplerError!vk.Sampler {
    return context.device.createSampler(&.{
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
        .border_color = .float_opaque_white,
        .unnormalized_coordinates = .false,
    }, null);
}

// Vulkan specification, VkWriteDescriptorSet: the members not selected by
// descriptorType are ignored, but the pointers are not optional.
const no_buffers = [_]vk.DescriptorBufferInfo{};
const no_texel_buffers = [_]vk.BufferView{};
