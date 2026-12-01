// The 3D frame's opaque pass: forward, colour, the style target and depth
// cleared and written in one rendering, no prepass. Solid materials and masked ones (which discard
// below their cutoff) share the depth-writing pipeline state; blended ones are
// left to the transparent pass.
//
// The rendering is this pass's to open and close, and the sky and the
// transparent pass record inside it between `record` and `end`: the
// background at the far plane after every surface, then what blends.
//
// One pipeline per combination of the optional vertex streams and of solid or
// masked, so a surface reads only the streams its mesh has.

const std = @import("std");
const vk = @import("vulkan");
const res = @import("lenore-resources");
const Context = @import("../device/context.zig").Context;
const pipeline = @import("../binding/pipeline.zig");
const scene_pass = @import("../pass/scene.zig");
const renderer = @import("../renderer.zig");
const frame_set = @import("frame_set.zig");
const materials = @import("materials.zig");
const shadow = @import("shadow.zig");
const targets = @import("targets.zig");

pub const Shader = struct {
    spirv: []const u32,
    // Indexed by `variantIndex`: skinned x 4 + second UV set x 2 + colour.
    vertex_entry: [variant_count][*:0]const u8,
    fragment_entry: [*:0]const u8,
    mask_fragment_entry: [*:0]const u8,
};

pub const variant_count = 8;

pub fn variantIndex(streams: res.VertexStreams) usize {
    return @as(usize, @intFromBool(streams.skinned)) * 4 +
        @as(usize, @intFromBool(streams.uv1)) * 2 +
        @intFromBool(streams.colour);
}

fn pipelineIndex(streams: res.VertexStreams, masked: bool) usize {
    return variantIndex(streams) * 2 + @intFromBool(masked);
}

pub const InitError = pipeline.CreateError;

pub const SetLayouts = struct {
    frame: vk.DescriptorSetLayout,
    material_array: vk.DescriptorSetLayout,
    material_textures: vk.DescriptorSetLayout,
    shadow: vk.DescriptorSetLayout,
};

pub const Opaque = struct {
    context: *const Context,
    layout: vk.PipelineLayout,
    pipelines: [variant_count * 2]vk.Pipeline,

    // `formats` the main rendering's (`Targets.mainFormats`).
    pub fn init(context: *const Context, shader: Shader, set_layouts: SetLayouts, formats: pipeline.Formats) InitError!Opaque {
        const layout = try pipeline.createLayout(context, .{
            .descriptor_sets = &.{ set_layouts.frame, set_layouts.material_array, set_layouts.material_textures, set_layouts.shadow },
        });
        errdefer context.device.destroyPipelineLayout(layout, null);

        const module = try pipeline.createModule(context, shader.spirv);
        defer context.device.destroyShaderModule(module, null);

        var pipelines: [variant_count * 2]vk.Pipeline = undefined;
        var made: usize = 0;
        errdefer for (pipelines[0..made]) |made_pipeline| context.device.destroyPipeline(made_pipeline, null);
        for (0..variant_count) |variant| {
            const streams: res.VertexStreams = .{ .skinned = variant >= 4, .uv1 = variant % 4 >= 2, .colour = variant % 2 == 1 };
            for ([_]bool{ false, true }) |masked| {
                pipelines[pipelineIndex(streams, masked)] = try pipeline.create(context, .{
                    .mode = .solid,
                    .vertex_input = pipeline.vertexInput(streams),
                    .culling = .dynamic,
                    .formats = formats,
                    .layout = layout,
                    .stages = .{
                        .vertex = .{ .module = module, .entry_point = shader.vertex_entry[variant] },
                        .fragment = .{ .module = module, .entry_point = if (masked) shader.mask_fragment_entry else shader.fragment_entry },
                    },
                });
                made += 1;
            }
        }
        return .{ .context = context, .layout = layout, .pipelines = pipelines };
    }

    pub fn deinit(self: *Opaque) void {
        for (self.pipelines) |each| self.context.device.destroyPipeline(each, null);
        self.context.device.destroyPipelineLayout(self.layout, null);
        self.* = undefined;
    }

    // Opens the rendering over the targets, all cleared: colour to black, the
    // style target to zero, depth to the far plane, which reversed depth puts
    // at zero.
    pub fn begin(self: *const Opaque, command_buffer: vk.CommandBuffer, frame_targets: *const targets.Targets) void {
        const device = self.context.device;
        const target = targetOf(frame_targets);
        const opening = scene_pass.beginBarriers(target) ++ [_]vk.ImageMemoryBarrier2{.{
            // Last frame's output read it; its contents are replaced.
            .src_stage_mask = .{ .fragment_shader_bit = true },
            .src_access_mask = .{},
            .dst_stage_mask = .{ .color_attachment_output_bit = true },
            .dst_access_mask = .{ .color_attachment_write_bit = true },
            .old_layout = .undefined,
            .new_layout = .color_attachment_optimal,
            .src_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
            .dst_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
            .image = frame_targets.style.handle,
            .subresource_range = colour_range,
        }};
        device.cmdPipelineBarrier2(command_buffer, &.{ .image_memory_barrier_count = opening.len, .p_image_memory_barriers = &opening });
        const colours = [_]vk.RenderingAttachmentInfo{ scene_pass.colourAttachment(target, .{}), .{
            .image_view = frame_targets.style.view,
            .image_layout = .color_attachment_optimal,
            .resolve_mode = .{},
            .resolve_image_layout = .undefined,
            .load_op = .clear,
            .store_op = .store,
            .clear_value = .{ .color = .{ .float_32 = .{ 0, 0, 0, 0 } } },
        } };
        const depth: vk.RenderingAttachmentInfo = .{
            .image_view = frame_targets.depth.view,
            .image_layout = .depth_attachment_optimal,
            .resolve_mode = .{},
            .resolve_image_layout = .undefined,
            .load_op = .clear,
            .store_op = .store,
            .clear_value = .{ .depth_stencil = .{ .depth = 0, .stencil = 0 } },
        };
        device.cmdBeginRendering(command_buffer, &.{
            .render_area = .{ .offset = .{ .x = 0, .y = 0 }, .extent = frame_targets.extent },
            .layer_count = 1,
            .view_mask = 0,
            .color_attachment_count = colours.len,
            .p_color_attachments = &colours,
            .p_depth_attachment = &depth,
        });
        device.cmdSetViewport(command_buffer, 0, &.{scene_pass.viewport(frame_targets.extent)});
        device.cmdSetScissor(command_buffer, 0, &.{scene_pass.scissor(frame_targets.extent)});
    }

    // Draws every solid and masked batch whose material is written. Inside
    // the rendering `begin` opened.
    pub fn record(
        self: *const Opaque,
        command_buffer: vk.CommandBuffer,
        frames: *const frame_set.FrameSet,
        frame: usize,
        material_sets: *const materials.Materials,
        shadow_map: *const shadow.ShadowMap,
        batches: []const renderer.RecordBatch,
    ) void {
        const device = self.context.device;
        frames.bind(self.context, command_buffer, self.layout, frame);
        device.cmdBindDescriptorSets(command_buffer, .graphics, self.layout, 1, &.{material_sets.arraySet()}, &.{});
        device.cmdBindDescriptorSets(command_buffer, .graphics, self.layout, 3, &.{shadow_map.set()}, &.{});

        var last_pipeline: ?vk.Pipeline = null;
        var last_material: ?u32 = null;
        var last_cull_mode: ?u32 = null;
        var last_front_face: ?vk.FrontFace = null;
        for (batches) |batch| {
            const mode = material_sets.mode(batch.material_index) orelse continue;
            if (mode != .solid) continue;
            const selected = self.pipelines[pipelineIndex(batch.mesh.streams, material_sets.masked(batch.material_index))];
            if (last_pipeline != selected) {
                device.cmdBindPipeline(command_buffer, .graphics, selected);
                last_pipeline = selected;
            }
            const cull_mode = batch.cull_mode.toInt();
            if (last_cull_mode != cull_mode) {
                device.cmdSetCullMode(command_buffer, batch.cull_mode);
                last_cull_mode = cull_mode;
            }
            if (last_front_face != batch.front_face) {
                device.cmdSetFrontFace(command_buffer, batch.front_face);
                last_front_face = batch.front_face;
            }
            if (last_material != batch.material_index) {
                device.cmdBindDescriptorSets(command_buffer, .graphics, self.layout, 2, &.{material_sets.textureSet(batch.material_index)}, &.{});
                last_material = batch.material_index;
            }
            batch.mesh.bind(self.context, command_buffer, renderer.batchVertexSource(batch));
            shadow.draw(self.context, command_buffer, batch);
        }
    }

    // Closes the rendering and leaves the targets for the fragment stage to
    // read: the colour and the style target for the output pass, the depth
    // for the application's after-main readers.
    pub fn end(self: *const Opaque, command_buffer: vk.CommandBuffer, frame_targets: *const targets.Targets) void {
        const device = self.context.device;
        device.cmdEndRendering(command_buffer);
        const closing = scene_pass.endBarriers(targetOf(frame_targets)) ++ [_]vk.ImageMemoryBarrier2{.{
            .src_stage_mask = .{ .color_attachment_output_bit = true },
            .src_access_mask = .{ .color_attachment_write_bit = true },
            .dst_stage_mask = .{ .fragment_shader_bit = true },
            .dst_access_mask = .{ .shader_sampled_read_bit = true },
            .old_layout = .color_attachment_optimal,
            .new_layout = .shader_read_only_optimal,
            .src_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
            .dst_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
            .image = frame_targets.style.handle,
            .subresource_range = colour_range,
        }};
        device.cmdPipelineBarrier2(command_buffer, &.{ .image_memory_barrier_count = closing.len, .p_image_memory_barriers = &closing });
    }
};

const colour_range: vk.ImageSubresourceRange = .{
    .aspect_mask = .{ .color_bit = true },
    .base_mip_level = 0,
    .level_count = 1,
    .base_array_layer = 0,
    .layer_count = 1,
};

// The reference scene pass's target description (`pass/scene.zig`), whose
// barrier recipes this pass reuses. It has a motion image this frame does not:
// the recipes read only the colour and the depth.
fn targetOf(frame_targets: *const targets.Targets) scene_pass.Target {
    return .{
        .hdr_image = frame_targets.colour.handle,
        .hdr_view = frame_targets.colour.view,
        .depth_image = frame_targets.depth.handle,
        .depth_view = frame_targets.depth.view,
        .motion_image = .null_handle,
        .motion_view = .null_handle,
        .extent = frame_targets.extent,
    };
}
