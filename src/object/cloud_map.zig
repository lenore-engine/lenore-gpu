const vk = @import("vulkan");

const Context = @import("../device/context.zig").Context;
const descriptors = @import("../binding/descriptors.zig");
const texture_cache = @import("texture_cache.zig");

const Bound = texture_cache.Bound;
const SamplerConfig = @import("lenore-resources").SamplerConfig;

// The low cloud layer's textures: a weather map tiling the sky, two noise
// volumes that give the clouds their shape and a flow volume that bends it, which the background marches
// through, the surfaces read for the clouds' shadow, and `uniforms.Clouds`
// places. Like the lightmap, the engine neither makes nor owns them: the
// application bakes them and hands over views. With no clouds the slots hold
// black fallbacks, which no shader reads while the layer's period is zero.

// After the probe light's results; the renderer joins the lists, and a slot
// claimed twice is a compile error there.
pub const bindings = [_]descriptors.Binding{
    .{ .slot = 12, .name = "cloud_map", .kind = .combined_image_sampler, .stages = .{ .fragment_bit = true } },
    .{ .slot = 13, .name = "cloud_shape", .kind = .combined_image_sampler, .stages = .{ .fragment_bit = true } },
    .{ .slot = 14, .name = "cloud_detail", .kind = .combined_image_sampler, .stages = .{ .fragment_bit = true } },
    .{ .slot = 15, .name = "cloud_flow", .kind = .combined_image_sampler, .stages = .{ .fragment_bit = true } },
};

// Repeating on every axis, which is the whole point of all four, and
// linear. No mip chains: the far layer that would alias is the part the haze
// takes, which has not been looked at on a device yet.
pub const sampler_config: SamplerConfig = .{
    .mag_filter = .linear,
    .min_filter = .linear,
    .mipmap_mode = .nearest,
    .address_mode_u = .repeat,
    .address_mode_v = .repeat,
    .address_mode_w = .repeat,
    .anisotropic = false,
};

pub const CloudTextures = struct {
    map: Bound,
    shape: Bound,
    detail: Bound,
    flow: Bound,
};

// Points the scene set at a layer's textures. Cold, and under the same rule
// as `lightmap.write`: the set must not be in use by unfinished work.
pub fn write(context: *const Context, set: vk.DescriptorSet, source: CloudTextures) void {
    const infos = [bindings.len]vk.DescriptorImageInfo{
        imageInfo(source.map),
        imageInfo(source.shape),
        imageInfo(source.detail),
        imageInfo(source.flow),
    };
    var writes: [bindings.len]vk.WriteDescriptorSet = undefined;
    for (&writes, bindings, &infos) |*destination, binding, *info| {
        destination.* = .{
            .dst_set = set,
            .dst_binding = binding.slot,
            .dst_array_element = 0,
            .descriptor_count = 1,
            .descriptor_type = binding.kind,
            .p_image_info = @ptrCast(info),
            .p_buffer_info = &no_buffers,
            .p_texel_buffer_view = &no_texel_buffers,
        };
    }
    context.device.updateDescriptorSets(&writes, null);
}

fn imageInfo(source: Bound) vk.DescriptorImageInfo {
    return .{
        .sampler = source.sampler,
        .image_view = source.view,
        .image_layout = .shader_read_only_optimal,
    };
}

const no_buffers = [_]vk.DescriptorBufferInfo{};
const no_texel_buffers = [_]vk.BufferView{};

pub const high_bindings = [_]descriptors.Binding{
    .{ .slot = 17, .name = "high_cloud_map", .kind = .combined_image_sampler, .stages = .{ .fragment_bit = true } },
    .{ .slot = 18, .name = "high_cloud_fibres", .kind = .combined_image_sampler, .stages = .{ .fragment_bit = true } },
};

// Grazing rays see many fine strands per pixel; filter across levels and
// along the footprint while keeping the wind tile periodic.
pub const high_sampler_config: SamplerConfig = .{
    .mag_filter = .linear,
    .min_filter = .linear,
    .mipmap_mode = .linear,
    .address_mode_u = .repeat,
    .address_mode_v = .repeat,
    .address_mode_w = .repeat,
    .anisotropic = true,
};

// The set must be idle, as for write.
pub fn writeHigh(context: *const Context, set: vk.DescriptorSet, map: Bound, fibres: Bound) void {
    const infos = [_]vk.DescriptorImageInfo{ imageInfo(map), imageInfo(fibres) };
    var writes: [high_bindings.len]vk.WriteDescriptorSet = undefined;
    for (&writes, high_bindings, &infos) |*destination, binding, *info| {
        destination.* = .{
            .dst_set = set,
            .dst_binding = binding.slot,
            .dst_array_element = 0,
            .descriptor_count = 1,
            .descriptor_type = binding.kind,
            .p_image_info = @ptrCast(info),
            .p_buffer_info = &no_buffers,
            .p_texel_buffer_view = &no_texel_buffers,
        };
    }
    context.device.updateDescriptorSets(&writes, null);
}
