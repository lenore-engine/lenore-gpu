const std = @import("std");
const vk = @import("vulkan");
const Context = @import("../device/context.zig").Context;
const descriptors = @import("../binding/descriptors.zig");
const pipeline = @import("../binding/pipeline.zig");
const post = @import("../pass/post.zig");
const targets_module = @import("targets.zig");
const Targets = targets_module.Targets;
const Bound = @import("../object/texture_cache.zig").Bound;
const res = @import("lenore-resources");

const Allocator = std.mem.Allocator;
const bindings = [_]descriptors.Binding{
    .{ .slot = 0, .name = "hdr", .kind = .combined_image_sampler, .stages = .{ .fragment_bit = true } },
    .{ .slot = 1, .name = "palette", .kind = .combined_image_sampler, .stages = .{ .fragment_bit = true } },
    .{ .slot = 2, .name = "fog", .kind = .combined_image_sampler, .stages = .{ .fragment_bit = true } },
    .{ .slot = 3, .name = "resolved", .kind = .combined_image_sampler, .stages = .{ .fragment_bit = true } },
    // Read texel by texel, to bring the half-extent fog back to the colour's
    // without carrying the fog behind a figure onto its edge.
    .{ .slot = 4, .name = "depth", .kind = .combined_image_sampler, .stages = .{ .fragment_bit = true } },
    .{ .slot = 5, .name = "glaze", .kind = .combined_image_sampler, .stages = .{ .fragment_bit = true } },
    // What the style's surfaces said of each texel (`targets.style_format`).
    .{ .slot = 6, .name = "style", .kind = .combined_image_sampler, .stages = .{ .fragment_bit = true } },
};
const Sets = descriptors.Sets(&bindings);
const OutputPushConstants = extern struct {
    exposure: f32,
    vibrance: f32,
    saturation: f32,
    contrast: f32,
    // Output pixels per texel, the margin in texels, then the shift in texels,
    // x right and y down. A zero scale stretches the target over the image.
    pixel: [4]f32,
    // x the palette's colours, zero leaving the colour as it is; y what the
    // chroma axes are scaled by before distances are taken; z one when the
    // fog's colour is mapped too. w not read.
    palette: [4]f32,
    // xy where patterns laid on the texels start, in texels. zw not read.
    pattern: [4]f32,
};
const push_range: vk.PushConstantRange = .{
    .stage_flags = .{ .fragment_bit = true },
    .offset = 0,
    .size = @sizeOf(OutputPushConstants),
};

pub const Shader = struct {
    spirv: []const u32,
    vertex_entry: [*:0]const u8,
    fragment_entry: [*:0]const u8,
    resolve_entry: [*:0]const u8,
};

// Applied to the display-encoded colour after the tone map; ones leave it
// unchanged.
const OutputGrade = struct {
    vibrance: f32 = 1,
    saturation: f32 = 1,
    contrast: f32 = 1,
};

// The colour target enlarged by whole pixels and sampled by nearest texel.
// `margin` texels on every side of the target are drawn but kept off the
// image, so a shift of up to that much never reads past an edge.
const OutputPixel = struct {
    scale: u32,
    margin: u32,
    shift: [2]f32,
};

// The surfaces' display colour mapped onto the first `count` colours of the
// bound palette (`lenore-scene`'s `palette.Texels`), nearest in OKLab. The
// fog is laid over the mapped colour afterwards with its opacity untouched;
// with `fog` its colour is mapped on its own first, so its light and shade
// come out in the palette's flat tones while the veil stays smooth.
const OutputPalette = struct {
    count: u32,
    fog: bool = false,
    // What OKLab's a and b are scaled by before distances are taken. Muted
    // colours differ on them by hundredths and on L by tenths, so at one the
    // match is close to lightness alone; above one hue weighs more.
    chroma_weight: f32 = 1,
    // How near the boundary between its two nearest palette colours a colour
    // has to be for the ordered pattern to mix them, from zero, which always
    // takes the nearer, to one half, which mixes everywhere: the share of the
    // way between the two, either side of the midpoint. A light changing
    // over seconds then moves a face from one colour to the next by the
    // pattern filling in, where taking the nearer would turn the whole face
    // over at one frame.
    dither: f32 = 0,
};

// Where noise laid on the texels starts. Under enlargement an offset that
// follows the camera keeps it on the world rather than on the screen.
const OutputPattern = struct {
    offset: [2]f32 = .{ 0, 0 },
};

// The palette's width in texels, and so the most colours it holds. The same
// number as `lenore-scene`'s `palette.capacity`, which packs the texels; the
// engine, which names both modules, asserts that they agree.
pub const palette_capacity = 64;

// How the palette is read: one texel at a time, at its centre.
pub const palette_sampler: res.SamplerConfig = .{
    .mag_filter = .nearest,
    .min_filter = .nearest,
    .mipmap_mode = .nearest,
    .address_mode_u = .clamp_to_edge,
    .address_mode_v = .clamp_to_edge,
    .address_mode_w = .clamp_to_edge,
    .anisotropic = false,
};

pub const Output = struct {
    context: *const Context,
    sets: Sets,
    layout: vk.PipelineLayout,
    pipeline: vk.Pipeline,
    // The same fragment work at the render extent, into the targets' display
    // image, for an enlarged frame.
    resolve_pipeline: vk.Pipeline,
    sampler: vk.Sampler,

    pub const Target = post.Target;
    pub const PushConstants = OutputPushConstants;
    pub const Grade = OutputGrade;
    pub const Pixel = OutputPixel;
    pub const Palette = OutputPalette;
    pub const Pattern = OutputPattern;
    pub const InitError = descriptors.InitError || pipeline.CreateError;

    // The sampler is borrowed through deinit. present_format is the swapchain's
    // UNORM format: the shader encodes sRGB before the UI blends over it.
    pub fn init(
        context: *const Context,
        allocator: Allocator,
        targets: *const Targets,
        sampler: vk.Sampler,
        present_format: vk.Format,
        shader: Shader,
    ) InitError!Output {
        var sets = try Sets.init(context, allocator, 1);
        errdefer sets.deinit(context, allocator);
        const layout = try pipeline.createLayout(context, .{
            .descriptor_sets = &.{sets.layout},
            .push_constants = &.{push_range},
        });
        errdefer context.device.destroyPipelineLayout(layout, null);
        const module = try pipeline.createModule(context, shader.spirv);
        defer context.device.destroyShaderModule(module, null);
        const output_pipeline = try pipeline.create(context, .{
            // Match the post draw: replace every pixel without blending.
            .mode = .solid,
            .vertex_input = .none,
            .culling = .{ .fixed = .{} },
            .formats = .{ .colour = present_format },
            .layout = layout,
            .stages = .{
                .vertex = .{ .module = module, .entry_point = shader.vertex_entry },
                .fragment = .{ .module = module, .entry_point = shader.fragment_entry },
            },
        });
        errdefer context.device.destroyPipeline(output_pipeline, null);
        const resolve_pipeline = try pipeline.create(context, .{
            .mode = .solid,
            .vertex_input = .none,
            .culling = .{ .fixed = .{} },
            .formats = .{ .colour = targets_module.display_format },
            .layout = layout,
            .stages = .{
                .vertex = .{ .module = module, .entry_point = shader.vertex_entry },
                .fragment = .{ .module = module, .entry_point = shader.resolve_entry },
            },
        });
        var output: Output = .{
            .context = context,
            .sets = sets,
            .layout = layout,
            .pipeline = output_pipeline,
            .resolve_pipeline = resolve_pipeline,
            .sampler = sampler,
        };
        output.rebind(targets);
        return output;
    }

    // Submitted work using the pass must have completed.
    pub fn deinit(self: *Output, allocator: Allocator) void {
        self.context.device.destroyPipeline(self.resolve_pipeline, null);
        self.context.device.destroyPipeline(self.pipeline, null);
        self.context.device.destroyPipelineLayout(self.layout, null);
        self.sets.deinit(self.context, allocator);
        self.* = undefined;
    }

    // After a drained resize, before recording against the replacement target.
    pub fn rebind(self: *Output, targets: *const Targets) void {
        self.write(bindings[0].slot, targets.colour.view, self.sampler);
        self.write(bindings[2].slot, targets.fog.view, self.sampler);
        self.write(bindings[3].slot, targets.display.view, self.sampler);
        self.write(bindings[4].slot, targets.depth.view, self.sampler);
        self.write(bindings[5].slot, targets.glaze.view, self.sampler);
        self.write(bindings[6].slot, targets.style.view, self.sampler);
    }

    // Under enlargement, before `begin`: every texel's display colour once,
    // into the targets' display image, left sampled for the enlarging draw.
    pub fn resolve(self: *const Output, command_buffer: vk.CommandBuffer, targets: *const Targets, constants: PushConstants) void {
        const device = self.context.device;
        const range: vk.ImageSubresourceRange = .{ .aspect_mask = .{ .color_bit = true }, .base_mip_level = 0, .level_count = 1, .base_array_layer = 0, .layer_count = 1 };
        device.cmdPipelineBarrier2(command_buffer, &.{
            .image_memory_barrier_count = 1,
            .p_image_memory_barriers = &.{.{
                // Last frame's enlarging draw read it; its contents are replaced.
                .src_stage_mask = .{ .fragment_shader_bit = true },
                .src_access_mask = .{},
                .dst_stage_mask = .{ .color_attachment_output_bit = true },
                .dst_access_mask = .{ .color_attachment_write_bit = true },
                .old_layout = .undefined,
                .new_layout = .color_attachment_optimal,
                .src_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
                .dst_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
                .image = targets.display.handle,
                .subresource_range = range,
            }},
        });
        const attachment: vk.RenderingAttachmentInfo = .{
            .image_view = targets.display.view,
            .image_layout = .color_attachment_optimal,
            .resolve_mode = .{},
            .resolve_image_layout = .undefined,
            .load_op = .dont_care,
            .store_op = .store,
            .clear_value = .{ .color = .{ .float_32 = .{ 0, 0, 0, 1 } } },
        };
        device.cmdBeginRendering(command_buffer, &.{
            .render_area = .{ .offset = .{ .x = 0, .y = 0 }, .extent = targets.extent },
            .layer_count = 1,
            .view_mask = 0,
            .color_attachment_count = 1,
            .p_color_attachments = @ptrCast(&attachment),
        });
        device.cmdSetViewport(command_buffer, 0, &.{.{
            .x = 0,
            .y = 0,
            .width = @floatFromInt(targets.extent.width),
            .height = @floatFromInt(targets.extent.height),
            .min_depth = 0,
            .max_depth = 1,
        }});
        device.cmdSetScissor(command_buffer, 0, &.{.{ .offset = .{ .x = 0, .y = 0 }, .extent = targets.extent }});
        device.cmdBindPipeline(command_buffer, .graphics, self.resolve_pipeline);
        device.cmdBindDescriptorSets(command_buffer, .graphics, self.layout, 0, &.{self.sets.set(0)}, &.{});
        device.cmdPushConstants(command_buffer, self.layout, push_range.stage_flags, push_range.offset, push_range.size, @ptrCast(&constants));
        device.cmdDraw(command_buffer, 3, 1, 0, 0);
        device.cmdEndRendering(command_buffer);
        device.cmdPipelineBarrier2(command_buffer, &.{ .image_memory_barrier_count = 1, .p_image_memory_barriers = &.{.{
            .src_stage_mask = .{ .color_attachment_output_bit = true },
            .src_access_mask = .{ .color_attachment_write_bit = true },
            .dst_stage_mask = .{ .fragment_shader_bit = true },
            .dst_access_mask = .{ .shader_sampled_read_bit = true },
            .old_layout = .color_attachment_optimal,
            .new_layout = .shader_read_only_optimal,
            .src_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
            .dst_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
            .image = targets.display.handle,
            .subresource_range = range,
        }} });
    }

    // Before the first recording, and again only once the readers of the
    // previous palette have finished. A palette is read only while the push
    // constants name colours in it, but the binding is declared either way.
    pub fn setPalette(self: *const Output, palette: Bound) void {
        self.write(bindings[1].slot, palette.view, palette.sampler);
    }

    fn write(self: *const Output, slot: u32, view: vk.ImageView, sampler: vk.Sampler) void {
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

    // Resolve look data before opening the frame's rendering scopes.
    pub fn pushConstants(
        exposure: f32,
        grade: Grade,
        pixel: ?Pixel,
        palette: ?Palette,
        pattern: Pattern,
    ) error{ InvalidExposure, InvalidGrade, InvalidPixel, InvalidPalette, InvalidPattern }!PushConstants {
        if (!std.math.isFinite(exposure) or exposure < 0) return error.InvalidExposure;
        inline for (.{ grade.vibrance, grade.saturation, grade.contrast }) |value| {
            if (!std.math.isFinite(value) or value < 0) return error.InvalidGrade;
        }
        if (pixel) |enlarge| {
            if (enlarge.scale == 0) return error.InvalidPixel;
            for (enlarge.shift) |lane| {
                if (!(@abs(lane) <= @as(f32, @floatFromInt(enlarge.margin)))) return error.InvalidPixel;
            }
        }
        if (palette) |mapped| {
            if (mapped.count == 0 or mapped.count > palette_capacity) return error.InvalidPalette;
            if (!(mapped.chroma_weight > 0 and mapped.chroma_weight < std.math.inf(f32))) return error.InvalidPalette;
            if (!(mapped.dither >= 0 and mapped.dither <= 0.5)) return error.InvalidPalette;
        }
        for (pattern.offset) |lane| {
            if (!std.math.isFinite(lane)) return error.InvalidPattern;
        }
        return .{
            .exposure = exposure,
            .vibrance = grade.vibrance,
            .saturation = grade.saturation,
            .contrast = grade.contrast,
            .pixel = if (pixel) |enlarge| .{
                @floatFromInt(enlarge.scale),
                @floatFromInt(enlarge.margin),
                enlarge.shift[0],
                enlarge.shift[1],
            } else @splat(0),
            .palette = if (palette) |mapped| .{
                @floatFromInt(mapped.count),
                mapped.chroma_weight,
                if (mapped.fog) 1 else 0,
                mapped.dither,
            } else .{ 0, 1, 0, 0 },
            .pattern = .{ pattern.offset[0], pattern.offset[1], 0, 0 },
        };
    }

    // Opens the rendering into the swapchain image. The HDR colour, the style
    // target, the fog and the glaze are already in the layout the fragment
    // stage samples: the opaque, fog and glaze passes leave them so.
    pub fn begin(self: *const Output, command_buffer: vk.CommandBuffer, target: Target) void {
        post.begin(self.context, command_buffer, target);
    }

    pub fn record(self: *const Output, command_buffer: vk.CommandBuffer, constants: PushConstants) void {
        const device = self.context.device;
        device.cmdBindPipeline(command_buffer, .graphics, self.pipeline);
        device.cmdBindDescriptorSets(command_buffer, .graphics, self.layout, 0, &.{self.sets.set(0)}, &.{});
        device.cmdPushConstants(command_buffer, self.layout, push_range.stage_flags, push_range.offset, push_range.size, @ptrCast(&constants));
        device.cmdDraw(command_buffer, 3, 1, 0, 0);
    }

    // Record the existing UI after record and before this call.
    pub fn end(self: *const Output, command_buffer: vk.CommandBuffer, target: Target) void {
        post.end(self.context, command_buffer, target);
    }
};
