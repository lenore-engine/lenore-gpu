const std = @import("std");
const vk = @import("vulkan");

const Context = @import("../device/context.zig").Context;
const ao = @import("ao.zig");
const attachments = @import("attachment.zig");
const descriptors = @import("../binding/descriptors.zig");
const FrameSet = @import("../binding/frame_set.zig").FrameSet;
const image = @import("../object/image.zig");
const memory = @import("../memory/allocator.zig");
const pass = @import("scene.zig");
const pipeline = @import("../binding/pipeline.zig");

const Allocator = std.mem.Allocator;

// The low cloud layer, between the depth prepass and the shaded pass: marched
// at one pixel of every 4x4 block a frame and carried between frames by
// reprojection, after Guerrilla's clouds in Horizon Zero Dawn (Schneider,
// SIGGRAPH 2015). The background reads the result through the scene set, one
// texel per pixel. Marched per pixel inside the background it cost the main
// pass about 4 ms of its 6 with the sky on screen (Reclaim, 780M, 1920x1200,
// 2026-10-22).
//
// This owns the march's two block-sized images, two histories and the result
// at the target's size, a sampler, two descriptor sets and two pipelines. The
// frame set is bound at set 0 for the camera and the light block, the scene
// set at 1 for the environment and the cloud textures; their layouts are the
// renderer's, so both bind as they stand.
//
// Two draws. The march writes `marched` and `marched_distance`; the resolve
// reads them and `histories[read]` and writes `layer` and
// `histories[1 - read]` with the same value. `layer` is separate from the
// histories so the scene set names one image for the life of the target.

// Every image. The light needs a half float's range; the transmittance, a
// factor, does not need more; the distance is stored in kilometres. Vulkan
// specification, Required Format Support, table "Mandatory Format Support:
// 16-bit Components": R16G16B16A16_SFLOAT must be rendered to, sampled and
// filtered linearly. One format for all of them because the
// pipeline's attachments share one (`pipeline.Formats`).
pub const format: vk.Format = .r16g16b16a16_sfloat;

const usage: vk.ImageUsageFlags = .{ .color_attachment_bit = true, .sampled_bit = true };

// The side of the block one march texel serves.
pub const block: u32 = 4;

pub const shadow_extent: vk.Extent2D = .{ .width = 512, .height = 512 };
pub const shadow_format: vk.Format = .r16g16_sfloat;
pub const ShadowPushConstants = extern struct { light: u32 };

// The march's size: one texel per block, rounding up so a partial block at
// the right or bottom edge still has one.
pub fn marchExtent(target: vk.Extent2D) vk.Extent2D {
    return .{
        .width = @max(1, (target.width + block - 1) / block),
        .height = @max(1, (target.height + block - 1) / block),
    };
}

// The 4x4 ordered-dither matrix, listed as where each count lands: frame n
// marches the pixel holding n. Each run of four frames takes one pixel from
// every 2x2 quarter of the block, so no part of a block waits long for its
// next march.
const refresh_order = [block * block][2]u32{
    .{ 0, 0 }, .{ 2, 2 }, .{ 2, 0 }, .{ 0, 2 },
    .{ 1, 1 }, .{ 3, 3 }, .{ 3, 1 }, .{ 1, 3 },
    .{ 1, 0 }, .{ 3, 2 }, .{ 3, 0 }, .{ 1, 2 },
    .{ 0, 1 }, .{ 2, 3 }, .{ 2, 1 }, .{ 0, 3 },
};

// Which pixel of each block, as (x, y) from its corner, the march takes on
// frame `frame`.
pub fn refreshOffset(frame: u64) [2]u32 {
    return refresh_order[@intCast(frame % refresh_order.len)];
}

// Mirrors `CloudPushConstants` in cloud_march.slang. Both draws read it whole.
pub const PushConstants = extern struct {
    extent: [2]u32,
    refresh: [2]u32,
    march_size: [2]f32,
    shift: [2]f32,
    history_valid: u32,
    padding: u32 = 0,
};

pub const push_constant_range: vk.PushConstantRange = .{
    .stage_flags = .{ .fragment_bit = true },
    .offset = 0,
    .size = @sizeOf(PushConstants),
};

// What a frame gives the pass.
pub const Frame = struct {
    // Counts frames, for which pixel of each block is marched.
    frame: u64,
    // How far the layer moved over the ground since last frame, in metres
    // along x and z: this frame's `uniforms.Clouds.offset` less last frame's.
    shift: [2]f32,
    // Whether the camera has no last frame to move from (the first frame, or
    // one after a cut), so that the history is dropped rather than carried.
    reset: bool = false,
};

pub const bindings = [_]descriptors.Binding{
    .{ .slot = 0, .name = "marched", .kind = .combined_image_sampler, .stages = .{ .fragment_bit = true } },
    .{ .slot = 1, .name = "marched_distance", .kind = .combined_image_sampler, .stages = .{ .fragment_bit = true } },
    .{ .slot = 2, .name = "history", .kind = .combined_image_sampler, .stages = .{ .fragment_bit = true } },
    // The camera depth after the prepass: a block or pixel with no background
    // in it has no sky to put a cloud on, so it is skipped (indoors, all of
    // them).
    .{ .slot = 3, .name = "scene_depth", .kind = .combined_image_sampler, .stages = .{ .fragment_bit = true } },
};

pub const Sets = descriptors.Sets(&bindings);

// The pass's own set's index in its layout, after the frame and scene sets.
const own_set_index: u32 = 2;

// The result's slot in the scene set, which the renderer joins with the
// others there.
pub const scene_bindings = [_]descriptors.Binding{
    .{ .slot = 16, .name = "cloud_layer", .kind = .combined_image_sampler, .stages = .{ .fragment_bit = true } },
};

// Apart from `scene_bindings` because the scene set's list runs in slot order
// and this slot comes after the stars' and the moon's.
pub const shadow_bindings = [_]descriptors.Binding{
    .{ .slot = 23, .name = "cloud_shadow", .kind = .combined_image_sampler, .stages = .{ .fragment_bit = true } },
};

pub const Shader = struct {
    spirv: []const u32,
    vertex_entry: [*:0]const u8,
    march_entry: [*:0]const u8,
    resolve_entry: [*:0]const u8,
    shadow_spirv: []const u32,
    shadow_vertex_entry: [*:0]const u8,
    shadow_entry: [*:0]const u8,
};

pub const InitError = attachments.FormatError || image.InitError ||
    descriptors.InitError ||
    pipeline.CreateError ||
    vk.DeviceWrapper.CreateSamplerError;

pub const CloudPass = struct {
    context: *const Context,
    memory_allocator: *memory.MemoryAllocator,
    allocator: Allocator,

    sampler: vk.Sampler,
    // Nearest: the depth is fetched by texel, and a depth format need not
    // support linear filtering.
    depth_sampler: vk.Sampler,
    module: vk.ShaderModule,
    layout: vk.PipelineLayout,
    march_pipeline: vk.Pipeline,
    resolve_pipeline: vk.Pipeline,
    shadow_module: vk.ShaderModule,
    shadow_pipeline: vk.Pipeline,
    shadow: image.Image,
    shadow_cleared: bool,
    // Set k reads `histories[k]`.
    sets: Sets,

    // Replaced by a resize.
    marched: image.Image,
    marched_distance: image.Image,
    histories: [2]image.Image,
    layer: image.Image,
    target: vk.Extent2D,
    // The renderer's, named by both sets.
    depth_view: vk.ImageView,

    // Which history the next resolve reads, and whether it holds last frame's
    // result. False at init, after a resize and after `recordClear`.
    read: u1,
    history_valid: bool,

    pub fn init(
        context: *const Context,
        memory_allocator: *memory.MemoryAllocator,
        allocator: Allocator,
        target: vk.Extent2D,
        depth_view: vk.ImageView,
        frame_layout: vk.DescriptorSetLayout,
        scene_layout: vk.DescriptorSetLayout,
        shader: Shader,
    ) InitError!CloudPass {
        const sampler = try createSampler(context, .linear);
        errdefer context.device.destroySampler(sampler, null);
        const depth_sampler = try createSampler(context, .nearest);
        errdefer context.device.destroySampler(depth_sampler, null);
        const module = try pipeline.createModule(context, shader.spirv);
        errdefer context.device.destroyShaderModule(module, null);
        var sets = try Sets.init(context, allocator, 2);
        errdefer sets.deinit(context, allocator);

        const layout = try pipeline.createLayout(context, .{
            .descriptor_sets = &.{ frame_layout, scene_layout, sets.layout },
            .push_constants = &.{push_constant_range},
        });
        errdefer context.device.destroyPipelineLayout(layout, null);

        const march_pipeline = try pipeline.create(context, config(layout, module, shader.vertex_entry, shader.march_entry));
        errdefer context.device.destroyPipeline(march_pipeline, null);
        var resolve_config = config(layout, module, shader.vertex_entry, shader.resolve_entry);
        resolve_config.mode = .background;
        resolve_config.formats.depth = try attachments.depthFormat(context);
        const resolve_pipeline = try pipeline.create(context, resolve_config);
        errdefer context.device.destroyPipeline(resolve_pipeline, null);

        const shadow_module = try pipeline.createModule(context, shader.shadow_spirv);
        errdefer context.device.destroyShaderModule(shadow_module, null);
        var shadow_config = config(layout, shadow_module, shader.shadow_vertex_entry, shader.shadow_entry);
        shadow_config.formats = .{ .colour = shadow_format, .colour_count = 1 };
        const shadow_pipeline = try pipeline.create(context, shadow_config);
        errdefer context.device.destroyPipeline(shadow_pipeline, null);
        var shadow = try image.Image.init(context, memory_allocator, .{
            .width = shadow_extent.width,
            .height = shadow_extent.height,
            .format = shadow_format,
            .usage = usage,
        });
        errdefer shadow.deinit();

        var self: CloudPass = .{
            .context = context,
            .memory_allocator = memory_allocator,
            .allocator = allocator,
            .sampler = sampler,
            .depth_sampler = depth_sampler,
            .module = module,
            .layout = layout,
            .march_pipeline = march_pipeline,
            .resolve_pipeline = resolve_pipeline,
            .shadow_module = shadow_module,
            .shadow_pipeline = shadow_pipeline,
            .shadow = shadow,
            .shadow_cleared = false,
            .sets = sets,
            .marched = undefined,
            .marched_distance = undefined,
            .histories = undefined,
            .layer = undefined,
            .target = target,
            .depth_view = depth_view,
            .read = 0,
            .history_valid = false,
        };
        try self.createImages(target, depth_view);
        return self;
    }

    // Vulkan specification, vkDestroyPipeline and the rest: every submission
    // naming any of these must have completed. The caller drains the device.
    pub fn deinit(self: *CloudPass) void {
        const device = self.context.device;
        self.destroyImages();
        self.shadow.deinit();
        device.destroyPipeline(self.shadow_pipeline, null);
        device.destroyShaderModule(self.shadow_module, null);
        device.destroyPipeline(self.resolve_pipeline, null);
        device.destroyPipeline(self.march_pipeline, null);
        device.destroyPipelineLayout(self.layout, null);
        self.sets.deinit(self.context, self.allocator);
        device.destroyShaderModule(self.module, null);
        device.destroySampler(self.depth_sampler, null);
        device.destroySampler(self.sampler, null);
        self.* = undefined;
    }

    // Candidate first, as `AoPass.recreate` is: a resize that cannot be
    // honoured leaves a pass that still draws.
    pub fn recreate(self: *CloudPass, target: vk.Extent2D, depth_view: vk.ImageView) InitError!void {
        const previous = self.*;
        self.createImages(target, depth_view) catch |err| {
            self.* = previous;
            return err;
        };
        var old = previous;
        old.destroyImages();
    }

    fn createImages(self: *CloudPass, target: vk.Extent2D, depth_view: vk.ImageView) InitError!void {
        const march = marchExtent(target);
        var marched = try self.createImage(march);
        errdefer marched.deinit();
        var marched_distance = try self.createImage(march);
        errdefer marched_distance.deinit();
        var first = try self.createImage(target);
        errdefer first.deinit();
        var second = try self.createImage(target);
        errdefer second.deinit();
        const layer = try self.createImage(target);

        self.marched = marched;
        self.marched_distance = marched_distance;
        self.histories = .{ first, second };
        self.layer = layer;
        self.target = target;
        self.depth_view = depth_view;
        self.read = 0;
        self.history_valid = false;
        self.writeSets();
    }

    fn createImage(self: *const CloudPass, extent: vk.Extent2D) image.InitError!image.Image {
        return image.Image.init(self.context, self.memory_allocator, .{
            .width = extent.width,
            .height = extent.height,
            .format = format,
            .usage = usage,
        });
    }

    fn destroyImages(self: *CloudPass) void {
        self.layer.deinit();
        self.histories[1].deinit();
        self.histories[0].deinit();
        self.marched_distance.deinit();
        self.marched.deinit();
    }

    // When no frame is in flight, which is where images are built.
    fn writeSets(self: *const CloudPass) void {
        var infos: [2 * bindings.len]vk.DescriptorImageInfo = undefined;
        var writes: [2 * bindings.len]vk.WriteDescriptorSet = undefined;
        for (0..2) |set| {
            const views = [bindings.len]vk.ImageView{ self.marched.view, self.marched_distance.view, self.histories[set].view, self.depth_view };
            for (bindings, views, 0..) |binding, view, index| {
                const at = set * bindings.len + index;
                const is_depth = index == bindings.len - 1;
                infos[at] = .{
                    .sampler = if (is_depth) self.depth_sampler else self.sampler,
                    .image_view = view,
                    .image_layout = if (is_depth) ao.depth_read_layout else pass.sampled_layout,
                };
                writes[at] = .{
                    .dst_set = self.sets.set(@intCast(set)),
                    .dst_binding = binding.slot,
                    .dst_array_element = 0,
                    .descriptor_count = 1,
                    .descriptor_type = binding.kind,
                    .p_image_info = @ptrCast(&infos[at]),
                    .p_buffer_info = &no_buffers,
                    .p_texel_buffer_view = &no_texel_buffers,
                };
            }
        }
        self.context.device.updateDescriptorSets(&writes, null);
    }

    // Points the scene set's slot at the result. At init and at each resize,
    // when no frame is in flight.
    pub fn writeResult(self: *const CloudPass, scene_set: vk.DescriptorSet) void {
        writeLayer(self.context, scene_set, self.layer.view, self.sampler);
        writeShadow(self.context, scene_set, self.shadow.view, self.sampler);
    }

    // The fixed map survives target resizes. With no layer, clear once and
    // leave it sampled; subsequent off frames record no commands.
    pub fn recordShadow(self: *CloudPass, command_buffer: vk.CommandBuffer, frame_set: *const FrameSet, frame_index: usize, scene_set: vk.DescriptorSet, light: ?u32) void {
        if (light == null and self.shadow_cleared) return;
        const device = self.context.device;
        const opening = ao.colourBarrier(self.shadow.handle, .discard_to_attachment);
        device.cmdPipelineBarrier2(command_buffer, &.{
            .image_memory_barrier_count = 1,
            .p_image_memory_barriers = @ptrCast(&opening),
        });
        var colour = attachment(self.shadow.view);
        if (light == null) {
            colour.load_op = .clear;
            colour.clear_value = .{ .color = .{ .float_32 = .{ 1, 0, 0, 0 } } };
        }
        device.cmdBeginRendering(command_buffer, &.{
            .render_area = .{ .offset = .{ .x = 0, .y = 0 }, .extent = shadow_extent },
            .layer_count = 1,
            .view_mask = 0,
            .color_attachment_count = 1,
            .p_color_attachments = @ptrCast(&colour),
        });
        if (light) |index| {
            frame_set.bind(self.context, command_buffer, self.layout, frame_index);
            device.cmdBindDescriptorSets(command_buffer, .graphics, self.layout, 1, &.{scene_set}, &.{});
            device.cmdSetViewport(command_buffer, 0, &.{pass.viewport(shadow_extent)});
            device.cmdSetScissor(command_buffer, 0, &.{pass.scissor(shadow_extent)});
            device.cmdBindPipeline(command_buffer, .graphics, self.shadow_pipeline);
            var push: ShadowPushConstants = .{ .light = index };
            device.cmdPushConstants(command_buffer, self.layout, push_constant_range.stage_flags, 0, @sizeOf(ShadowPushConstants), @ptrCast(&push));
            device.cmdDraw(command_buffer, ao.vertex_count, 1, 0, 0);
        }
        device.cmdEndRendering(command_buffer);
        const closing = ao.colourBarrier(self.shadow.handle, .attachment_to_sampled);
        device.cmdPipelineBarrier2(command_buffer, &.{
            .image_memory_barrier_count = 1,
            .p_image_memory_barriers = @ptrCast(&closing),
        });
        self.shadow_cleared = light == null;
    }

    fn pushFor(self: *const CloudPass, frame: Frame) PushConstants {
        const march = marchExtent(self.target);
        return .{
            .extent = .{ self.target.width, self.target.height },
            .refresh = refreshOffset(frame.frame),
            .march_size = .{ @floatFromInt(march.width), @floatFromInt(march.height) },
            .shift = frame.shift,
            .history_valid = @intFromBool(self.history_valid and !frame.reset),
        };
    }

    // The march, after the prepass and before the shaded pass. `scene_set` is
    // the renderer's, bound at set 1. On exit both march images are sampled
    // for `recordResolve`, and `depth` is left in the read layout for it.
    pub fn recordMarch(
        self: *const CloudPass,
        command_buffer: vk.CommandBuffer,
        depth: vk.Image,
        frame_set: *const FrameSet,
        frame_index: usize,
        scene_set: vk.DescriptorSet,
        frame: Frame,
    ) void {
        const device = self.context.device;
        const opening = [_]vk.ImageMemoryBarrier2{
            ao.colourBarrier(self.marched.handle, .discard_to_attachment),
            ao.colourBarrier(self.marched_distance.handle, .discard_to_attachment),
            ao.depthToRead(depth),
        };
        device.cmdPipelineBarrier2(command_buffer, &.{
            .image_memory_barrier_count = opening.len,
            .p_image_memory_barriers = &opening,
        });
        frame_set.bind(self.context, command_buffer, self.layout, frame_index);
        device.cmdBindDescriptorSets(command_buffer, .graphics, self.layout, 1, &.{scene_set}, &.{});
        // For the depth; either set names the same one.
        device.cmdBindDescriptorSets(command_buffer, .graphics, self.layout, own_set_index, &.{self.sets.set(self.read)}, &.{});
        self.draw(
            command_buffer,
            self.march_pipeline,
            .{ attachment(self.marched.view), attachment(self.marched_distance.view) },
            null,
            marchExtent(self.target),
            self.pushFor(frame),
        );
        const closing = [_]vk.ImageMemoryBarrier2{
            ao.colourBarrier(self.marched.handle, .attachment_to_sampled),
            ao.colourBarrier(self.marched_distance.handle, .attachment_to_sampled),
        };
        device.cmdPipelineBarrier2(command_buffer, &.{
            .image_memory_barrier_count = closing.len,
            .p_image_memory_barriers = &closing,
        });
    }

    // The resolve, after `recordMarch` with the same frame and with the frame
    // and scene sets it bound still bound. On exit `layer` is sampled for the
    // main pass, the history just written is next frame's to read, and
    // `depth` is the attachment again.
    pub fn recordResolve(self: *CloudPass, command_buffer: vk.CommandBuffer, depth: vk.Image, frame: Frame) void {
        const device = self.context.device;
        const write = 1 - self.read;
        var opening = [_]vk.ImageMemoryBarrier2{
            ao.colourBarrier(self.layer.handle, .discard_to_attachment),
            ao.colourBarrier(self.histories[write].handle, .discard_to_attachment),
            undefined,
        };
        var count: u32 = 2;
        // The descriptor names the history in the sampled layout whether or
        // not the shader reads it, and a history with nothing in it may never
        // have been moved there.
        if (!self.history_valid) {
            opening[2] = discardToSampled(self.histories[self.read].handle);
            count = 3;
        }
        device.cmdPipelineBarrier2(command_buffer, &.{
            .image_memory_barrier_count = count,
            .p_image_memory_barriers = &opening,
        });
        device.cmdBindDescriptorSets(command_buffer, .graphics, self.layout, own_set_index, &.{self.sets.set(self.read)}, &.{});
        var history = attachment(self.histories[write].view);
        // Sky pixels overwrite the marker; hidden ones keep it so the next
        // resolve can tell which pixels were sky.
        history.load_op = .clear;
        history.clear_value = .{ .color = .{ .float_32 = .{ 0, 0, 0, -1024 } } };
        // Reject non-sky pixels before shading: no depth fetch or colour writes.
        // The background loads the layer only at sky pixels, all written here.
        const depth_attachment: vk.RenderingAttachmentInfo = .{
            .image_view = self.depth_view,
            .image_layout = ao.depth_read_layout,
            .resolve_mode = .{},
            .resolve_image_layout = .undefined,
            .load_op = .load,
            // Core Vulkan 1.3: preserve read-only depth without a store access.
            .store_op = .none,
            .clear_value = undefined,
        };
        self.draw(
            command_buffer,
            self.resolve_pipeline,
            .{ attachment(self.layer.view), history },
            &depth_attachment,
            self.target,
            self.pushFor(frame),
        );
        const closing = [_]vk.ImageMemoryBarrier2{
            ao.colourBarrier(self.layer.handle, .attachment_to_sampled),
            ao.colourBarrier(self.histories[write].handle, .attachment_to_sampled),
            ao.depthToAttachment(depth),
        };
        device.cmdPipelineBarrier2(command_buffer, &.{
            .image_memory_barrier_count = closing.len,
            .p_image_memory_barriers = &closing,
        });
        self.read = write;
        self.history_valid = true;
    }

    // With the layer off the background still reads the result: cleared to
    // no light and full transmittance, the sky as it is, and left sampled.
    // The history is dropped, so the first frame after starts from the march.
    pub fn recordClear(self: *CloudPass, command_buffer: vk.CommandBuffer) void {
        const device = self.context.device;
        const opening = ao.colourBarrier(self.layer.handle, .discard_to_attachment);
        device.cmdPipelineBarrier2(command_buffer, &.{
            .image_memory_barrier_count = 1,
            .p_image_memory_barriers = @ptrCast(&opening),
        });
        var colour = attachment(self.layer.view);
        colour.load_op = .clear;
        colour.clear_value = .{ .color = .{ .float_32 = .{ 0, 0, 0, 1 } } };
        device.cmdBeginRendering(command_buffer, &.{
            .render_area = .{ .offset = .{ .x = 0, .y = 0 }, .extent = self.target },
            .layer_count = 1,
            .view_mask = 0,
            .color_attachment_count = 1,
            .p_color_attachments = @ptrCast(&colour),
        });
        device.cmdEndRendering(command_buffer);
        const closing = ao.colourBarrier(self.layer.handle, .attachment_to_sampled);
        device.cmdPipelineBarrier2(command_buffer, &.{
            .image_memory_barrier_count = 1,
            .p_image_memory_barriers = @ptrCast(&closing),
        });
        self.history_valid = false;
    }

    fn draw(
        self: *const CloudPass,
        command_buffer: vk.CommandBuffer,
        selected: vk.Pipeline,
        colours: [2]vk.RenderingAttachmentInfo,
        depth: ?*const vk.RenderingAttachmentInfo,
        area: vk.Extent2D,
        push: PushConstants,
    ) void {
        const device = self.context.device;
        device.cmdBeginRendering(command_buffer, &.{
            .render_area = .{ .offset = .{ .x = 0, .y = 0 }, .extent = area },
            .layer_count = 1,
            .view_mask = 0,
            .color_attachment_count = colours.len,
            .p_color_attachments = &colours,
            .p_depth_attachment = depth,
        });
        device.cmdSetViewport(command_buffer, 0, &.{pass.viewport(area)});
        device.cmdSetScissor(command_buffer, 0, &.{pass.scissor(area)});
        device.cmdBindPipeline(command_buffer, .graphics, selected);
        var block_ = push;
        device.cmdPushConstants(
            command_buffer,
            self.layout,
            push_constant_range.stage_flags,
            push_constant_range.offset,
            push_constant_range.size,
            @ptrCast(&block_),
        );
        device.cmdDraw(command_buffer, ao.vertex_count, 1, 0, 0);
        device.cmdEndRendering(command_buffer);
    }
};

// Points the scene set's slot at an image the background reads as the cloud
// layer: the pass's result, or on a renderer without the pass a texture of
// (0, 0, 0, 1). When no frame is in flight.
pub fn writeLayer(context: *const Context, scene_set: vk.DescriptorSet, view: vk.ImageView, sampler: vk.Sampler) void {
    writeSceneImage(context, scene_set, view, sampler, scene_bindings[0]);
}

pub fn writeShadow(context: *const Context, scene_set: vk.DescriptorSet, view: vk.ImageView, sampler: vk.Sampler) void {
    writeSceneImage(context, scene_set, view, sampler, shadow_bindings[0]);
}

fn writeSceneImage(context: *const Context, scene_set: vk.DescriptorSet, view: vk.ImageView, sampler: vk.Sampler, binding: descriptors.Binding) void {
    const info = vk.DescriptorImageInfo{ .sampler = sampler, .image_view = view, .image_layout = pass.sampled_layout };
    const writes = [_]vk.WriteDescriptorSet{.{
        .dst_set = scene_set,
        .dst_binding = binding.slot,
        .dst_array_element = 0,
        .descriptor_count = 1,
        .descriptor_type = binding.kind,
        .p_image_info = @ptrCast(&info),
        .p_buffer_info = &no_buffers,
        .p_texel_buffer_view = &no_texel_buffers,
    }};
    context.device.updateDescriptorSets(&writes, null);
}

fn config(layout: vk.PipelineLayout, module: vk.ShaderModule, vertex_entry: [*:0]const u8, fragment_entry: [*:0]const u8) pipeline.Config {
    return .{
        .mode = .solid,
        .vertex_input = .none,
        .culling = .{ .fixed = .{} },
        .formats = .{ .colour = format, .colour_count = 2 },
        .layout = layout,
        .stages = .{
            .vertex = .{ .module = module, .entry_point = vertex_entry },
            .fragment = .{ .module = module, .entry_point = fragment_entry },
        },
    };
}

fn attachment(view: vk.ImageView) vk.RenderingAttachmentInfo {
    return .{
        .image_view = view,
        .image_layout = .color_attachment_optimal,
        .resolve_mode = .{},
        .resolve_image_layout = .undefined,
        // March writes every texel; the layer is read only where resolve writes.
        .load_op = .dont_care,
        .store_op = .store,
        .clear_value = undefined,
    };
}

// An image whose contents are not wanted, moved into the layout a descriptor
// names. The source scope is the previous frame's write, as the history's
// last access was.
fn discardToSampled(handle: vk.Image) vk.ImageMemoryBarrier2 {
    var barrier = ao.colourBarrier(handle, .attachment_to_sampled);
    barrier.old_layout = .undefined;
    return barrier;
}

// Linear, for the reprojected history and the march filtered where there is
// none; clamped, so a read at the border repeats it.
fn createSampler(context: *const Context, filter: vk.Filter) vk.DeviceWrapper.CreateSamplerError!vk.Sampler {
    return context.device.createSampler(&.{
        .mag_filter = filter,
        .min_filter = filter,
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
