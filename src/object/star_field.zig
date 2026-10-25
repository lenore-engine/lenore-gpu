const vk = @import("vulkan");
const Context = @import("../device/context.zig").Context;
const Buffer = @import("buffer.zig").Buffer;
const MemoryAllocator = @import("../memory/allocator.zig").MemoryAllocator;
const descriptors = @import("../binding/descriptors.zig");
const Bound = @import("texture_cache.zig").Bound;

pub const bindings = [_]descriptors.Binding{
    .{ .slot = 19, .name = "star_offsets", .kind = .storage_buffer, .stages = .{ .fragment_bit = true } },
    .{ .slot = 20, .name = "star_records", .kind = .storage_buffer, .stages = .{ .fragment_bit = true } },
    .{ .slot = 21, .name = "star_map", .kind = .combined_image_sampler, .stages = .{ .fragment_bit = true } },
};
pub const sampler_config: @import("lenore-resources").SamplerConfig = .{
    .mag_filter = .linear,
    .min_filter = .linear,
    .mipmap_mode = .nearest,
    .address_mode_u = .repeat,
    .address_mode_v = .clamp_to_edge,
    .address_mode_w = .clamp_to_edge,
    .anisotropic = false,
};

pub const Field = struct {
    offsets: Buffer,
    stars: Buffer,

    pub fn init(context: *const Context, memory: *MemoryAllocator, offsets: []const u8, stars: []const u8) !Field {
        var a = try Buffer.init(context, memory, offsets.len, .{ .storage_buffer_bit = true }, .upload);
        errdefer a.deinit();
        try a.upload(offsets);
        var b = try Buffer.init(context, memory, @max(stars.len, 32), .{ .storage_buffer_bit = true }, .upload);
        errdefer b.deinit();
        try b.upload(stars);
        return .{ .offsets = a, .stars = b };
    }

    // The scene set and every submission reading it must be idle.
    pub fn deinit(self: *Field) void {
        self.offsets.deinit();
        self.stars.deinit();
    }
};

// Cold descriptor replacement; callers wait for the device first.
pub fn writeBuffers(context: *const Context, set: vk.DescriptorSet, offsets: *const Buffer, stars: *const Buffer) void {
    const buffers = [_]*const Buffer{ offsets, stars };
    var infos: [2]vk.DescriptorBufferInfo = undefined;
    var writes: [2]vk.WriteDescriptorSet = undefined;
    for (&infos, &writes, buffers, bindings[0..2]) |*info, *write, buffer, binding| {
        info.* = .{ .buffer = buffer.handle, .offset = 0, .range = buffer.size };
        write.* = .{ .dst_set = set, .dst_binding = binding.slot, .dst_array_element = 0, .descriptor_count = 1, .descriptor_type = .storage_buffer, .p_buffer_info = @ptrCast(info), .p_image_info = &.{}, .p_texel_buffer_view = &.{} };
    }
    context.device.updateDescriptorSets(&writes, null);
}
pub fn writeMap(context: *const Context, set: vk.DescriptorSet, map: Bound) void {
    writeImage(context, set, map, bindings[2].slot);
}

pub fn writeImage(context: *const Context, set: vk.DescriptorSet, map: Bound, slot: u32) void {
    const info: vk.DescriptorImageInfo = .{ .sampler = map.sampler, .image_view = map.view, .image_layout = .shader_read_only_optimal };
    context.device.updateDescriptorSets(&.{.{ .dst_set = set, .dst_binding = slot, .dst_array_element = 0, .descriptor_count = 1, .descriptor_type = .combined_image_sampler, .p_image_info = @ptrCast(&info), .p_buffer_info = &.{}, .p_texel_buffer_view = &.{} }}, null);
}
