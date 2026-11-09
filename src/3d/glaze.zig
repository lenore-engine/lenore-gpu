// The glaze: the application's translucent draws laid over the finished
// picture, rain, sparks, a spell's light. They are drawn into a target of their
// own after the main pass, and the output's composition lays it over the
// surfaces once they are composed, so a translucent draw blends smoothly with
// what is under it instead of being taken along with the surfaces by what the
// style does to them, a palette.
//
// No depth attachment: the main pass has left its depth sampled for the fog
// and the output, and an attachment would need it in another layout. A draw
// tests itself against the depth this pass's set holds, in its fragment stage.
// The set holds the colour too, as the main pass left it, before the output:
// nothing writes it while the glaze is drawn, so a draw may read the picture
// under it, as water reads what it mirrors. The style target beside it says
// what the style holds back from the picture until the output, so a draw that
// mirrors the picture can do the same.
//
// And it holds the fog, which is recorded before the glaze for this. The
// output lays the whole fog over the surfaces and the glaze over that, so a
// draw that stands in the fog takes the part in front of itself into its own
// light (`fogFront` and `fogLaid` in `include/fog_target.slang`), or it would
// show as clear far off as near.
//
// Draws use `pipeline.Mode.overlay` against `targets.glaze_format`: light
// already multiplied by coverage, with the coverage in the second output, so
// what is laid down accumulates as a premultiplied colour over coverage.

const std = @import("std");
const vk = @import("vulkan");
const Context = @import("../device/context.zig").Context;
const descriptors = @import("../binding/descriptors.zig");
const scene_pass = @import("../pass/scene.zig");
const targets_module = @import("targets.zig");
const Targets = targets_module.Targets;

const Allocator = std.mem.Allocator;

pub const bindings = [_]descriptors.Binding{
    // The frame's depth, reversed, at the render extent.
    .{ .slot = 0, .name = "depth", .kind = .combined_image_sampler, .stages = .{ .fragment_bit = true } },
    // The colour, at the render extent.
    .{ .slot = 1, .name = "colour", .kind = .combined_image_sampler, .stages = .{ .fragment_bit = true } },
    // The fog's light and transmittance, at the fog extent.
    .{ .slot = 2, .name = "fog", .kind = .combined_image_sampler, .stages = .{ .fragment_bit = true } },
    // The style target, at the render extent.
    .{ .slot = 3, .name = "style", .kind = .combined_image_sampler, .stages = .{ .fragment_bit = true } },
};
const Sets = descriptors.Sets(&bindings);

const colour_range: vk.ImageSubresourceRange = .{
    .aspect_mask = .{ .color_bit = true },
    .base_mip_level = 0,
    .level_count = 1,
    .base_array_layer = 0,
    .layer_count = 1,
};

pub const Glaze = struct {
    context: *const Context,
    sets: Sets,
    // Borrowed through deinit.
    sampler: vk.Sampler,

    pub fn init(context: *const Context, allocator: Allocator, targets: *const Targets, sampler: vk.Sampler) descriptors.InitError!Glaze {
        var glaze: Glaze = .{
            .context = context,
            .sets = try Sets.init(context, allocator, 1),
            .sampler = sampler,
        };
        glaze.rebind(targets);
        return glaze;
    }

    // Submitted work using the set must have completed.
    pub fn deinit(self: *Glaze, allocator: Allocator) void {
        self.sets.deinit(self.context, allocator);
        self.* = undefined;
    }

    // After a drained resize, before recording against the replacement targets.
    pub fn rebind(self: *Glaze, targets: *const Targets) void {
        const infos = [_]vk.DescriptorImageInfo{
            .{ .sampler = self.sampler, .image_view = targets.depth.view, .image_layout = scene_pass.sampled_layout },
            .{ .sampler = self.sampler, .image_view = targets.colour.view, .image_layout = scene_pass.sampled_layout },
            .{ .sampler = self.sampler, .image_view = targets.fog.view, .image_layout = .shader_read_only_optimal },
            .{ .sampler = self.sampler, .image_view = targets.style.view, .image_layout = .shader_read_only_optimal },
        };
        var writes: [bindings.len]vk.WriteDescriptorSet = undefined;
        for (&writes, bindings, &infos) |*write, binding, *info| write.* = .{
            .dst_set = self.sets.set(0),
            .dst_binding = binding.slot,
            .dst_array_element = 0,
            .descriptor_count = 1,
            .descriptor_type = .combined_image_sampler,
            .p_image_info = @ptrCast(info),
            .p_buffer_info = &.{},
            .p_texel_buffer_view = &.{},
        };
        self.context.device.updateDescriptorSets(&writes, null);
    }

    pub fn set(self: *const Glaze) vk.DescriptorSet {
        return self.sets.set(0);
    }

    pub fn setLayout(self: *const Glaze) vk.DescriptorSetLayout {
        return self.sets.layout;
    }

    // After the main pass has closed, which leaves its depth sampled, and
    // after the fog, which leaves its image sampled. Opens a rendering into
    // the glaze, cleared to nothing, for the application's draws; `end`
    // closes it.
    pub fn begin(self: *const Glaze, command_buffer: vk.CommandBuffer, targets: *const Targets) void {
        const device = self.context.device;
        device.cmdPipelineBarrier2(command_buffer, &.{
            .image_memory_barrier_count = 1,
            .p_image_memory_barriers = &.{.{
                // Last frame's output read it; its contents are replaced.
                .src_stage_mask = .{ .fragment_shader_bit = true },
                .src_access_mask = .{},
                .dst_stage_mask = .{ .color_attachment_output_bit = true },
                .dst_access_mask = .{ .color_attachment_write_bit = true },
                .old_layout = .undefined,
                .new_layout = .color_attachment_optimal,
                .src_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
                .dst_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
                .image = targets.glaze.handle,
                .subresource_range = colour_range,
            }},
        });
        const attachment: vk.RenderingAttachmentInfo = .{
            .image_view = targets.glaze.view,
            .image_layout = .color_attachment_optimal,
            .resolve_mode = .{},
            .resolve_image_layout = .undefined,
            .load_op = .clear,
            .store_op = .store,
            .clear_value = .{ .color = .{ .float_32 = .{ 0, 0, 0, 0 } } },
        };
        device.cmdBeginRendering(command_buffer, &.{
            .render_area = .{ .offset = .{ .x = 0, .y = 0 }, .extent = targets.extent },
            .layer_count = 1,
            .view_mask = 0,
            .color_attachment_count = 1,
            .p_color_attachments = @ptrCast(&attachment),
        });
        device.cmdSetViewport(command_buffer, 0, &.{scene_pass.viewport(targets.extent)});
        device.cmdSetScissor(command_buffer, 0, &.{scene_pass.scissor(targets.extent)});
    }

    // Leaves the glaze sampled for the output pass.
    pub fn end(self: *const Glaze, command_buffer: vk.CommandBuffer, targets: *const Targets) void {
        const device = self.context.device;
        device.cmdEndRendering(command_buffer);
        device.cmdPipelineBarrier2(command_buffer, &.{
            .image_memory_barrier_count = 1,
            .p_image_memory_barriers = &.{.{
                .src_stage_mask = .{ .color_attachment_output_bit = true },
                .src_access_mask = .{ .color_attachment_write_bit = true },
                .dst_stage_mask = .{ .fragment_shader_bit = true },
                .dst_access_mask = .{ .shader_sampled_read_bit = true },
                .old_layout = .color_attachment_optimal,
                .new_layout = .shader_read_only_optimal,
                .src_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
                .dst_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
                .image = targets.glaze.handle,
                .subresource_range = colour_range,
            }},
        });
    }
};
