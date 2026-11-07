const std = @import("std");
const vk = @import("vulkan");
const Context = @import("../device/context.zig").Context;
const descriptors = @import("../binding/descriptors.zig");
const image = @import("../object/image.zig");
const memory = @import("../memory/allocator.zig");
const pipeline = @import("../binding/pipeline.zig");
const ao = @import("ao.zig");
const sampled_layout = @import("scene.zig").sampled_layout;

pub const format: vk.Format = .r8_unorm;
pub const bindings = [_]descriptors.Binding{
    .{ .slot = 0, .name = "depth_map", .kind = .combined_image_sampler, .stages = .{ .compute_bit = true } },
    .{ .slot = 1, .name = "shadow_output", .kind = .storage_image, .stages = .{ .compute_bit = true } },
};
const Sets = descriptors.Sets(&bindings);
pub const scene_bindings = [_]descriptors.Binding{
    .{ .slot = 24, .name = "screen_shadow", .kind = .combined_image_sampler, .stages = .{ .fragment_bit = true } },
};

pub const PushConstants = extern struct {
    light_coordinate: [4]f32 align(16),
    wave_offset: [2]i32,
    inverse_extent: [2]f32,
    surface_thickness: f32,
    bilinear_threshold: f32,
    contrast: f32,
    ignore_edges: u32,
};
pub const push_constant_range: vk.PushConstantRange = .{
    .stage_flags = .{ .compute_bit = true },
    .offset = 0,
    .size = @sizeOf(PushConstants),
};
pub const Dispatch = struct {
    wave_count: [3]u32,
    wave_offset: [2]i32,
};
pub const Frame = struct {
    light_coordinate: [4]f32,
    dispatches: [8]Dispatch,
    count: usize,
    surface_thickness: f32,
    bilinear_threshold: f32,
    contrast: f32,
    ignore_edges: bool,
};
pub const Shader = struct {
    spirv: []const u32,
    compute_entry: [*:0]const u8,
};
pub const InitError = image.InitError || descriptors.InitError || pipeline.CreateError || vk.DeviceWrapper.CreateSamplerError;

// The renderer owns the camera depth. This pass borrows it only between the
// prepass and AO, restoring its attachment layout before returning. Resize and
// destruction require the renderer to have drained all frames in flight.
pub const ScreenShadowPass = struct {
    context: *const Context,
    memory_allocator: *memory.MemoryAllocator,
    allocator: std.mem.Allocator,
    sampler: vk.Sampler,
    module: vk.ShaderModule,
    layout: vk.PipelineLayout,
    compute: vk.Pipeline,
    sets: Sets,
    result: image.Image,

    pub fn init(context: *const Context, memory_allocator: *memory.MemoryAllocator, allocator: std.mem.Allocator, target: vk.Extent2D, depth_view: vk.ImageView, shader: Shader) InitError!ScreenShadowPass {
        const sampler = try context.device.createSampler(&sampler_info, null);
        errdefer context.device.destroySampler(sampler, null);
        const module = try pipeline.createModule(context, shader.spirv);
        errdefer context.device.destroyShaderModule(module, null);
        var sets = try Sets.init(context, allocator, 1);
        errdefer sets.deinit(context, allocator);
        const layout = try pipeline.createLayout(context, .{ .descriptor_sets = &.{sets.layout}, .push_constants = &.{push_constant_range} });
        errdefer context.device.destroyPipelineLayout(layout, null);
        const compute = try pipeline.createCompute(context, .{ .layout = layout, .stage = .{ .module = module, .entry_point = shader.compute_entry } });
        errdefer context.device.destroyPipeline(compute, null);
        const result = try createImage(context, memory_allocator, target);
        var self: ScreenShadowPass = .{ .context = context, .memory_allocator = memory_allocator, .allocator = allocator, .sampler = sampler, .module = module, .layout = layout, .compute = compute, .sets = sets, .result = result };
        self.writeSets(depth_view);
        return self;
    }

    pub fn deinit(self: *ScreenShadowPass) void {
        const device = self.context.device;
        self.result.deinit();
        device.destroyPipeline(self.compute, null);
        device.destroyPipelineLayout(self.layout, null);
        self.sets.deinit(self.context, self.allocator);
        device.destroyShaderModule(self.module, null);
        device.destroySampler(self.sampler, null);
        self.* = undefined;
    }

    pub fn recreate(self: *ScreenShadowPass, target: vk.Extent2D, depth_view: vk.ImageView) InitError!void {
        const candidate = try createImage(self.context, self.memory_allocator, target);
        self.result.deinit();
        self.result = candidate;
        self.writeSets(depth_view);
    }

    fn writeSets(self: *const ScreenShadowPass, depth_view: vk.ImageView) void {
        const infos = [_]vk.DescriptorImageInfo{
            .{ .sampler = self.sampler, .image_view = depth_view, .image_layout = ao.depth_read_layout },
            .{ .sampler = .null_handle, .image_view = self.result.view, .image_layout = .general },
        };
        var writes: [bindings.len]vk.WriteDescriptorSet = undefined;
        for (bindings, 0..) |binding, i| writes[i] = imageWrite(self.sets.set(0), binding, &infos[i]);
        self.context.device.updateDescriptorSets(&writes, null);
    }

    pub fn writeResult(self: *const ScreenShadowPass, scene_set: vk.DescriptorSet) void {
        const info: vk.DescriptorImageInfo = .{ .sampler = self.sampler, .image_view = self.result.view, .image_layout = sampled_layout };
        self.context.device.updateDescriptorSets(&.{imageWrite(scene_set, scene_bindings[0], &info)}, null);
    }

    // Null clears once when disabled, under the renderer's cleared flag. When
    // enabled, every frame starts white so a missed pixel remains unshadowed.
    // Dispatches do not depend on one another; one closing barrier publishes all
    // their writes to the main pass's fragment loads.
    pub fn record(self: *const ScreenShadowPass, command: vk.CommandBuffer, depth: vk.Image, frame: ?Frame) void {
        const device = self.context.device;
        device.cmdPipelineBarrier2(command, &.{ .image_memory_barrier_count = 1, .p_image_memory_barriers = &.{resultBarrier(self.result.handle, .discard_to_clear)} });
        device.cmdClearColorImage(command, self.result.handle, .general, &.{ .float_32 = .{ 1, 1, 1, 1 } }, &.{colour_range});
        if (frame) |values| {
            device.cmdPipelineBarrier2(command, &.{ .image_memory_barrier_count = 2, .p_image_memory_barriers = &.{ resultBarrier(self.result.handle, .clear_to_compute), depthToRead(depth) } });
            device.cmdBindPipeline(command, .compute, self.compute);
            device.cmdBindDescriptorSets(command, .compute, self.layout, 0, &.{self.sets.set(0)}, &.{});
            for (values.dispatches[0..values.count]) |dispatch| {
                const push: PushConstants = .{
                    .light_coordinate = values.light_coordinate,
                    .wave_offset = dispatch.wave_offset,
                    .inverse_extent = .{ 1 / @as(f32, @floatFromInt(self.result.width)), 1 / @as(f32, @floatFromInt(self.result.height)) },
                    .surface_thickness = values.surface_thickness,
                    .bilinear_threshold = values.bilinear_threshold,
                    .contrast = values.contrast,
                    .ignore_edges = @intFromBool(values.ignore_edges),
                };
                device.cmdPushConstants(command, self.layout, .{ .compute_bit = true }, 0, @sizeOf(PushConstants), @ptrCast(&push));
                device.cmdDispatch(command, dispatch.wave_count[0], dispatch.wave_count[1], dispatch.wave_count[2]);
            }
            device.cmdPipelineBarrier2(command, &.{ .image_memory_barrier_count = 1, .p_image_memory_barriers = &.{depthToAttachment(depth)} });
        }
        device.cmdPipelineBarrier2(command, &.{ .image_memory_barrier_count = 1, .p_image_memory_barriers = &.{resultBarrier(self.result.handle, .to_sampled)} });
    }
};

fn createImage(context: *const Context, allocator: *memory.MemoryAllocator, target: vk.Extent2D) image.InitError!image.Image {
    return image.Image.init(context, allocator, .{ .width = target.width, .height = target.height, .format = format, .usage = .{ .storage_bit = true, .sampled_bit = true, .transfer_dst_bit = true } });
}

fn imageWrite(set: vk.DescriptorSet, binding: descriptors.Binding, info: *const vk.DescriptorImageInfo) vk.WriteDescriptorSet {
    return .{ .dst_set = set, .dst_binding = binding.slot, .dst_array_element = 0, .descriptor_count = 1, .descriptor_type = binding.kind, .p_image_info = @ptrCast(info), .p_buffer_info = &.{}, .p_texel_buffer_view = &.{} };
}

pub const sampler_info: vk.SamplerCreateInfo = .{
    .mag_filter = .nearest,
    .min_filter = .nearest,
    .mipmap_mode = .nearest,
    .address_mode_u = .clamp_to_border,
    .address_mode_v = .clamp_to_border,
    .address_mode_w = .clamp_to_border,
    .mip_lod_bias = 0,
    .anisotropy_enable = .false,
    .max_anisotropy = 1,
    .compare_enable = .false,
    .compare_op = .always,
    .min_lod = 0,
    .max_lod = 0,
    .border_color = .float_transparent_black,
    .unnormalized_coordinates = .false,
};
const colour_range: vk.ImageSubresourceRange = .{ .aspect_mask = .{ .color_bit = true }, .base_mip_level = 0, .level_count = 1, .base_array_layer = 0, .layer_count = 1 };

pub fn depthToRead(handle: vk.Image) vk.ImageMemoryBarrier2 {
    var barrier = ao.depthToRead(handle);
    barrier.dst_stage_mask.compute_shader_bit = true;
    return barrier;
}
pub fn depthToAttachment(handle: vk.Image) vk.ImageMemoryBarrier2 {
    var barrier = ao.depthToAttachment(handle);
    barrier.src_stage_mask.compute_shader_bit = true;
    return barrier;
}

pub const Transition = enum { discard_to_clear, clear_to_compute, to_sampled };
pub fn resultBarrier(handle: vk.Image, transition: Transition) vk.ImageMemoryBarrier2 {
    var barrier: vk.ImageMemoryBarrier2 = .{
        .src_stage_mask = .{},
        .src_access_mask = .{},
        .dst_stage_mask = .{},
        .dst_access_mask = .{},
        .old_layout = .general,
        .new_layout = .general,
        .src_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
        .dst_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
        .image = handle,
        .subresource_range = colour_range,
    };
    switch (transition) {
        .discard_to_clear => {
            barrier.src_stage_mask = .{ .fragment_shader_bit = true };
            barrier.src_access_mask = .{ .shader_sampled_read_bit = true };
            barrier.dst_stage_mask = .{ .clear_bit = true };
            barrier.dst_access_mask = .{ .transfer_write_bit = true };
            barrier.old_layout = .undefined;
        },
        .clear_to_compute => {
            barrier.src_stage_mask = .{ .clear_bit = true };
            barrier.src_access_mask = .{ .transfer_write_bit = true };
            barrier.dst_stage_mask = .{ .compute_shader_bit = true };
            barrier.dst_access_mask = .{ .shader_storage_write_bit = true };
        },
        .to_sampled => {
            barrier.src_stage_mask = .{ .clear_bit = true, .compute_shader_bit = true };
            barrier.src_access_mask = .{ .transfer_write_bit = true, .shader_storage_write_bit = true };
            barrier.dst_stage_mask = .{ .fragment_shader_bit = true };
            barrier.dst_access_mask = .{ .shader_sampled_read_bit = true };
            barrier.new_layout = sampled_layout;
        },
    }
    return barrier;
}
