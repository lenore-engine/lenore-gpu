// A depth map of the casters seen through one orthographic view, baked only
// when the caller says the view went stale. The 3D frame keeps two: the shadow
// map, seen from whichever light shades the surfaces, the sun or the moon, and
// read by the opaque pass through one hardware comparison; and the overhead
// map, seen from straight above, which says how high the topmost surface is
// over each point of the ground.
//
// Forward depth, cleared to one, nearest smallest. Binding 0 samples it
// through a comparison, which passes where the surface is no farther than
// what the map holds; outside the map the border is white, lit, which the
// shader also checks for. Binding 1 reads the depth itself.
//
// The casters that do not move are kept in an image of their own, drawn only
// when the view goes stale or the world's geometry changes; a bake while only
// a prop or a skinned figure moves copies that image into the map and draws
// the moving casters (`RecordBatch.moves`) over it. A walking hero would
// otherwise redraw the whole level into both maps every frame.
//
// Casters are drawn two-sided: a leaf or a wall seen edge-on from the light
// shadows from both faces, and culling either face would let light through the
// back of a closed mesh standing on its open side.
//
// The batches are the world's, the same packets the stage-6 frame records, so
// their type is taken from there until the packets move to a module of their
// own.

const std = @import("std");
const vk = @import("vulkan");
const res = @import("lenore-resources");
const Context = @import("../device/context.zig").Context;
const descriptors = @import("../binding/descriptors.zig");
const image = @import("../object/image.zig");
const memory = @import("../memory/allocator.zig");
const pipeline = @import("../binding/pipeline.zig");
const attachment = @import("../pass/attachment.zig");
const scene_pass = @import("../pass/scene.zig");
const old_shadow = @import("../pass/shadow.zig");
const renderer = @import("../renderer.zig");
const frame_set = @import("frame_set.zig");
const materials = @import("materials.zig");
const uniforms = @import("uniforms.zig");

const Allocator = std.mem.Allocator;

pub const map_size: u32 = 2048;
pub const overhead_map_size: u32 = 1024;

// Of the depth slope across a texel, as the rasterizer applies it (Vulkan
// specification, "Depth Bias"). A starting value; acne or detached shadows
// on the device move it.
const slope_bias: f32 = 1.5;

pub const Shader = struct {
    spirv: []const u32,
    // Indexed by `variantIndex`: plain, second UV set, skinned, skinned with a
    // second UV set.
    vertex_entry: [4][*:0]const u8,
    mask_fragment_entry: [*:0]const u8,
};

pub const bindings = [_]descriptors.Binding{
    .{ .slot = 0, .name = "shadow_map", .kind = .combined_image_sampler, .stages = .{ .fragment_bit = true } },
    // The vertex stage reads it too: a particle placed on the surface below
    // it learns the height there before it is drawn.
    .{ .slot = 1, .name = "depth", .kind = .combined_image_sampler, .stages = .{ .vertex_bit = true, .fragment_bit = true } },
};
const Sets = descriptors.Sets(&bindings);

pub const InitError = pipeline.CreateError || image.InitError || attachment.FormatError ||
    descriptors.InitError || vk.DeviceWrapper.CreateSamplerError;

// The pipelines a caster can need: its streams that matter to a caster (skin,
// second UV set) times whether it discards against a cutoff.
const variant_count = 4;

fn variantIndex(streams: res.VertexStreams) usize {
    return @as(usize, @intFromBool(streams.skinned)) * 2 + @intFromBool(streams.uv1);
}

fn pipelineIndex(streams: res.VertexStreams, masked: bool) usize {
    return variantIndex(streams) * 2 + @intFromBool(masked);
}

pub const Bake = struct {
    // World space to the map's clip space; published to the surfaces with
    // this bake.
    view_projection: uniforms.Mat4,
};

pub const ShadowMap = struct {
    context: *const Context,
    allocator: Allocator,
    // Texels along each side of the square map.
    size: u32,
    // The still casters with the moving ones drawn over them, which is what
    // the sets sample.
    map: image.Image,
    // The still casters alone, as the last whole bake drew them. Left as the
    // source of the copy that starts every bake.
    still: image.Image,
    // The view the last whole bake drew through, which a bake of the moving
    // casters draws through too, or null before the first. Until then nothing
    // may sample the map as a shadow and the opaque pass is told to treat
    // every surface as lit.
    still_bake: ?Bake = null,
    sampler: vk.Sampler,
    depth_sampler: vk.Sampler,
    sets: Sets,
    layout: vk.PipelineLayout,
    pipelines: [variant_count * 2]vk.Pipeline,

    pub fn init(
        context: *const Context,
        memory_allocator: *memory.MemoryAllocator,
        allocator: Allocator,
        shader: Shader,
        set_layouts: struct { frame: vk.DescriptorSetLayout, material_array: vk.DescriptorSetLayout, material_textures: vk.DescriptorSetLayout },
        size: u32,
    ) InitError!ShadowMap {
        const format = try depthFormat(context);
        var map = try image.Image.init(context, memory_allocator, .{
            .width = size,
            .height = size,
            .format = format,
            .usage = .{ .depth_stencil_attachment_bit = true, .sampled_bit = true, .transfer_dst_bit = true },
            .kind = .depth,
        });
        errdefer map.deinit();
        var still = try image.Image.init(context, memory_allocator, .{
            .width = size,
            .height = size,
            .format = format,
            .usage = .{ .depth_stencil_attachment_bit = true, .transfer_src_bit = true },
            .kind = .depth,
        });
        errdefer still.deinit();

        const sampler = try context.device.createSampler(&.{
            .mag_filter = .linear,
            .min_filter = .linear,
            .mipmap_mode = .nearest,
            .address_mode_u = .clamp_to_border,
            .address_mode_v = .clamp_to_border,
            .address_mode_w = .clamp_to_border,
            .mip_lod_bias = 0,
            .anisotropy_enable = .false,
            .max_anisotropy = 1,
            .compare_enable = .true,
            .compare_op = .less_or_equal,
            .min_lod = 0,
            .max_lod = 0,
            .border_color = .float_opaque_white,
            .unnormalized_coordinates = .false,
        }, null);
        errdefer context.device.destroySampler(sampler, null);

        // Nearest: a depth averaged across the edge of a roof is a height
        // where nothing stands.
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
            .border_color = .float_opaque_white,
            .unnormalized_coordinates = .false,
        }, null);
        errdefer context.device.destroySampler(depth_sampler, null);

        var sets = try Sets.init(context, allocator, 1);
        errdefer sets.deinit(context, allocator);
        const infos = [_]vk.DescriptorImageInfo{
            .{ .sampler = sampler, .image_view = map.view, .image_layout = .shader_read_only_optimal },
            .{ .sampler = depth_sampler, .image_view = map.view, .image_layout = .shader_read_only_optimal },
        };
        var writes: [infos.len]vk.WriteDescriptorSet = undefined;
        for (&writes, &infos, 0..) |*write, *info, slot| write.* = .{
            .dst_set = sets.set(0),
            .dst_binding = @intCast(slot),
            .dst_array_element = 0,
            .descriptor_count = 1,
            .descriptor_type = .combined_image_sampler,
            .p_image_info = @ptrCast(info),
            .p_buffer_info = &no_buffers,
            .p_texel_buffer_view = &no_texel_buffers,
        };
        context.device.updateDescriptorSets(&writes, null);

        const layout = try pipeline.createLayout(context, .{
            .descriptor_sets = &.{ set_layouts.frame, set_layouts.material_array, set_layouts.material_textures },
            .push_constants = &.{.{ .stage_flags = .{ .vertex_bit = true }, .offset = 0, .size = @sizeOf(Bake) }},
        });
        errdefer context.device.destroyPipelineLayout(layout, null);

        const module = try pipeline.createModule(context, shader.spirv);
        defer context.device.destroyShaderModule(module, null);

        var pipelines: [variant_count * 2]vk.Pipeline = undefined;
        var made: usize = 0;
        errdefer for (pipelines[0..made]) |made_pipeline| context.device.destroyPipeline(made_pipeline, null);
        for (0..variant_count) |variant| {
            const streams: res.VertexStreams = .{ .skinned = variant >= 2, .uv1 = variant % 2 == 1 };
            for ([_]bool{ false, true }) |masked| {
                // Position and UV, then the skin and the second set where the
                // variant has them; the solid half reads the UV for nothing
                // but keeps one vertex stage per variant.
                const input = pipeline.vertexInput(streams).reading(&.{ 0, 1, 4, 5, 7 });
                pipelines[pipelineIndex(streams, masked)] = try pipeline.create(context, .{
                    .mode = .solid,
                    .depth_direction = .forward,
                    .vertex_input = input,
                    .culling = .{ .fixed = .{} },
                    .formats = .{ .depth = map.format },
                    .layout = layout,
                    // Pushes a sloped caster's depth away from the light by its
                    // slope, where one constant would be too little on steep
                    // faces and too much on flat ones.
                    .depth_bias = .{ .fixed = .{ .slope = slope_bias } },
                    .stages = .{
                        .vertex = .{ .module = module, .entry_point = shader.vertex_entry[variant] },
                        .fragment = if (masked) .{ .module = module, .entry_point = shader.mask_fragment_entry } else null,
                    },
                });
                made += 1;
            }
        }

        return .{
            .context = context,
            .allocator = allocator,
            .size = size,
            .map = map,
            .still = still,
            .sampler = sampler,
            .depth_sampler = depth_sampler,
            .sets = sets,
            .layout = layout,
            .pipelines = pipelines,
        };
    }

    pub fn deinit(self: *ShadowMap) void {
        const device = self.context.device;
        for (self.pipelines) |each| device.destroyPipeline(each, null);
        device.destroyPipelineLayout(self.layout, null);
        self.sets.deinit(self.context, self.allocator);
        device.destroySampler(self.depth_sampler, null);
        device.destroySampler(self.sampler, null);
        self.still.deinit();
        self.map.deinit();
        self.* = undefined;
    }

    // Bakes the casters among `batches` through `bake.view_projection`: the
    // still ones into their own image, then the map as `recordMoving` makes
    // it. Outside any rendering; leaves the map ready for the vertex and
    // fragment stages to sample. Every batch's material must have been
    // written to `material_sets`.
    pub fn record(
        self: *ShadowMap,
        command_buffer: vk.CommandBuffer,
        frames: *const frame_set.FrameSet,
        frame: usize,
        material_sets: *const materials.Materials,
        batches: []const renderer.RecordBatch,
        bake: Bake,
    ) void {
        const device = self.context.device;
        // The last bake's copy read it; what it held is replaced.
        const opening = [_]vk.ImageMemoryBarrier2{.{
            .src_stage_mask = .{ .copy_bit = true },
            .src_access_mask = .{},
            .dst_stage_mask = .{ .early_fragment_tests_bit = true, .late_fragment_tests_bit = true },
            .dst_access_mask = .{ .depth_stencil_attachment_write_bit = true },
            .old_layout = .undefined,
            .new_layout = .depth_attachment_optimal,
            .src_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
            .dst_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
            .image = self.still.handle,
            .subresource_range = depth_range,
        }};
        device.cmdPipelineBarrier2(command_buffer, &.{ .image_memory_barrier_count = opening.len, .p_image_memory_barriers = &opening });
        self.drawCasters(command_buffer, self.still.view, .clear, frames, frame, material_sets, batches, bake, false);
        const closing = [_]vk.ImageMemoryBarrier2{.{
            .src_stage_mask = .{ .early_fragment_tests_bit = true, .late_fragment_tests_bit = true },
            .src_access_mask = .{ .depth_stencil_attachment_write_bit = true },
            .dst_stage_mask = .{ .copy_bit = true },
            .dst_access_mask = .{ .transfer_read_bit = true },
            .old_layout = .depth_attachment_optimal,
            .new_layout = .transfer_src_optimal,
            .src_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
            .dst_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
            .image = self.still.handle,
            .subresource_range = depth_range,
        }};
        device.cmdPipelineBarrier2(command_buffer, &.{ .image_memory_barrier_count = closing.len, .p_image_memory_barriers = &closing });
        self.still_bake = bake;
        self.recordMoving(command_buffer, frames, frame, material_sets, batches);
    }

    // Bakes the map again with the still casters as the last whole bake left
    // them and the moving ones among `batches` where they are now, through
    // that bake's view. For a frame where only those moved; before any whole
    // bake, nothing. As `record` otherwise.
    pub fn recordMoving(
        self: *ShadowMap,
        command_buffer: vk.CommandBuffer,
        frames: *const frame_set.FrameSet,
        frame: usize,
        material_sets: *const materials.Materials,
        batches: []const renderer.RecordBatch,
    ) void {
        const bake = self.still_bake orelse return;
        const device = self.context.device;
        // The last frame's passes read it, binding 1 from the vertex stage as
        // well; the copy replaces all of it.
        const opening = [_]vk.ImageMemoryBarrier2{.{
            .src_stage_mask = .{ .vertex_shader_bit = true, .fragment_shader_bit = true },
            .src_access_mask = .{},
            .dst_stage_mask = .{ .copy_bit = true },
            .dst_access_mask = .{ .transfer_write_bit = true },
            .old_layout = .undefined,
            .new_layout = .transfer_dst_optimal,
            .src_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
            .dst_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
            .image = self.map.handle,
            .subresource_range = depth_range,
        }};
        device.cmdPipelineBarrier2(command_buffer, &.{ .image_memory_barrier_count = opening.len, .p_image_memory_barriers = &opening });
        const whole: vk.ImageSubresourceLayers = .{ .aspect_mask = .{ .depth_bit = true }, .mip_level = 0, .base_array_layer = 0, .layer_count = 1 };
        device.cmdCopyImage(command_buffer, self.still.handle, .transfer_src_optimal, self.map.handle, .transfer_dst_optimal, &.{.{
            .src_subresource = whole,
            .src_offset = .{ .x = 0, .y = 0, .z = 0 },
            .dst_subresource = whole,
            .dst_offset = .{ .x = 0, .y = 0, .z = 0 },
            .extent = .{ .width = self.size, .height = self.size, .depth = 1 },
        }});
        const copied = [_]vk.ImageMemoryBarrier2{.{
            .src_stage_mask = .{ .copy_bit = true },
            .src_access_mask = .{ .transfer_write_bit = true },
            .dst_stage_mask = .{ .early_fragment_tests_bit = true, .late_fragment_tests_bit = true },
            .dst_access_mask = .{ .depth_stencil_attachment_read_bit = true, .depth_stencil_attachment_write_bit = true },
            .old_layout = .transfer_dst_optimal,
            .new_layout = .depth_attachment_optimal,
            .src_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
            .dst_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
            .image = self.map.handle,
            .subresource_range = depth_range,
        }};
        device.cmdPipelineBarrier2(command_buffer, &.{ .image_memory_barrier_count = copied.len, .p_image_memory_barriers = &copied });
        self.drawCasters(command_buffer, self.map.view, .load, frames, frame, material_sets, batches, bake, true);
        const closing = [_]vk.ImageMemoryBarrier2{.{
            .src_stage_mask = .{ .early_fragment_tests_bit = true, .late_fragment_tests_bit = true },
            .src_access_mask = .{ .depth_stencil_attachment_write_bit = true },
            .dst_stage_mask = .{ .vertex_shader_bit = true, .fragment_shader_bit = true },
            .dst_access_mask = .{ .shader_sampled_read_bit = true },
            .old_layout = .depth_attachment_optimal,
            .new_layout = .shader_read_only_optimal,
            .src_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
            .dst_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
            .image = self.map.handle,
            .subresource_range = depth_range,
        }};
        device.cmdPipelineBarrier2(command_buffer, &.{ .image_memory_barrier_count = closing.len, .p_image_memory_barriers = &closing });
    }

    // One rendering into `view`, already a depth attachment, of the casters
    // among `batches` whose `moves` is `moving`.
    fn drawCasters(
        self: *const ShadowMap,
        command_buffer: vk.CommandBuffer,
        view: vk.ImageView,
        load_op: vk.AttachmentLoadOp,
        frames: *const frame_set.FrameSet,
        frame: usize,
        material_sets: *const materials.Materials,
        batches: []const renderer.RecordBatch,
        bake: Bake,
        moving: bool,
    ) void {
        const device = self.context.device;
        const extent: vk.Extent2D = .{ .width = self.size, .height = self.size };
        var depth = old_shadow.depthAttachment(view);
        depth.load_op = load_op;
        device.cmdBeginRendering(command_buffer, &.{
            .render_area = .{ .offset = .{ .x = 0, .y = 0 }, .extent = extent },
            .layer_count = 1,
            .view_mask = 0,
            .color_attachment_count = 0,
            .p_color_attachments = &no_colour_attachments,
            .p_depth_attachment = &depth,
        });
        device.cmdSetViewport(command_buffer, 0, &.{scene_pass.viewport(extent)});
        device.cmdSetScissor(command_buffer, 0, &.{scene_pass.scissor(extent)});

        frames.bind(self.context, command_buffer, self.layout, frame);
        device.cmdBindDescriptorSets(command_buffer, .graphics, self.layout, 1, &.{material_sets.arraySet()}, &.{});
        device.cmdPushConstants(command_buffer, self.layout, .{ .vertex_bit = true }, 0, @sizeOf(Bake), &bake);

        var last_pipeline: ?vk.Pipeline = null;
        var last_material: ?u32 = null;
        for (batches) |batch| {
            if (!batch.casts or batch.moves != moving) continue;
            // Blended surfaces cast nothing: what they would cast depends on
            // how much light they let through, which one depth cannot say.
            const mode = material_sets.mode(batch.material_index) orelse continue;
            if (mode == .blended) continue;
            const masked = material_sets.masked(batch.material_index);
            const selected = self.pipelines[pipelineIndex(batch.mesh.streams, masked)];
            if (last_pipeline != selected) {
                device.cmdBindPipeline(command_buffer, .graphics, selected);
                last_pipeline = selected;
            }
            if (masked and last_material != batch.material_index) {
                device.cmdBindDescriptorSets(command_buffer, .graphics, self.layout, 2, &.{material_sets.textureSet(batch.material_index)}, &.{});
                last_material = batch.material_index;
            }
            batch.mesh.bind(self.context, command_buffer, renderer.batchVertexSource(batch));
            draw(self.context, command_buffer, batch);
        }
        device.cmdEndRendering(command_buffer);
    }

    pub fn set(self: *const ShadowMap) vk.DescriptorSet {
        return self.sets.set(0);
    }

    pub fn setLayout(self: *const ShadowMap) vk.DescriptorSetLayout {
        return self.sets.layout;
    }
};

// Sixteen bits where the device takes them for everything a map is used for,
// which halves what the bakes write, the copy moves and every lookup reads.
// Enough: the comparison is biased by about a texel
// (`FrameZeroLook.shadow_depth_bias_texels`), and a frame fit's depth range is
// as long as the map is wide (`SunShadowFit.compute`), so a texel of the
// shadow map is 1/2048 of the range, some thirty steps of 1/65535. The
// camera's depth format otherwise.
fn depthFormat(context: *const Context) attachment.FormatError!vk.Format {
    const features = attachment.formatFeatures(context, .d16_unorm);
    if (features.depth_stencil_attachment_bit and features.sampled_image_bit and features.sampled_image_filter_linear_bit and
        features.transfer_src_bit and features.transfer_dst_bit) return .d16_unorm;
    return attachment.depthFormat(context);
}

// One batch's draws: the whole mesh, or each of its ranges.
pub fn draw(context: *const Context, command_buffer: vk.CommandBuffer, batch: renderer.RecordBatch) void {
    const device = context.device;
    if (batch.ranges.len == 0) {
        if (batch.mesh.index_count > 0)
            device.cmdDrawIndexed(command_buffer, batch.mesh.index_count, batch.instance_count, 0, 0, batch.first_instance)
        else
            device.cmdDraw(command_buffer, batch.mesh.vertex_count, batch.instance_count, 0, batch.first_instance);
        return;
    }
    for (batch.ranges) |range| device.cmdDrawIndexed(
        command_buffer,
        range.index_count,
        batch.instance_count,
        range.first_index,
        range.vertex_offset,
        batch.first_instance,
    );
}

const no_buffers = [_]vk.DescriptorBufferInfo{};
const no_texel_buffers = [_]vk.BufferView{};
const no_colour_attachments = [_]vk.RenderingAttachmentInfo{};

const depth_range: vk.ImageSubresourceRange = .{
    .aspect_mask = .{ .depth_bit = true },
    .base_mip_level = 0,
    .level_count = 1,
    .base_array_layer = 0,
    .layer_count = 1,
};
