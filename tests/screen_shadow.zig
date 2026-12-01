const std = @import("std");
const gpu = @import("lenore-gpu");
const testing = std.testing;
const sss = gpu.screen_shadow;

test "depth sampling reaches compute and returns to a writable attachment" {
    const read = sss.depthToRead(.null_handle);
    const write = sss.depthToAttachment(.null_handle);
    try testing.expect(read.dst_stage_mask.compute_shader_bit);
    try testing.expect(read.dst_access_mask.shader_sampled_read_bit);
    try testing.expectEqual(read.new_layout, write.old_layout);
    try testing.expect(write.src_stage_mask.compute_shader_bit);
    try testing.expect(write.dst_access_mask.depth_stencil_attachment_write_bit);
    try testing.expectEqual(read.old_layout, write.new_layout);
}

test "a neutral clear precedes compute writes and both reach fragment loads" {
    const clear = sss.resultBarrier(.null_handle, .discard_to_clear);
    const compute = sss.resultBarrier(.null_handle, .clear_to_compute);
    const done = sss.resultBarrier(.null_handle, .to_sampled);
    try testing.expectEqual(gpu.vk.ImageLayout.undefined, clear.old_layout);
    try testing.expect(clear.dst_access_mask.transfer_write_bit);
    try testing.expectEqual(clear.new_layout, compute.old_layout);
    try testing.expect(compute.src_access_mask.transfer_write_bit);
    try testing.expect(compute.dst_stage_mask.compute_shader_bit);
    try testing.expect(compute.dst_access_mask.shader_storage_write_bit);
    try testing.expectEqual(compute.new_layout, done.old_layout);
    try testing.expect(done.src_access_mask.transfer_write_bit);
    try testing.expect(done.src_access_mask.shader_storage_write_bit);
    try testing.expect(done.dst_stage_mask.fragment_shader_bit);
    try testing.expect(done.dst_access_mask.shader_sampled_read_bit);
    try testing.expectEqual(gpu.vk.ImageLayout.shader_read_only_optimal, done.new_layout);
}

test "offscreen depth reads use the far plane border without filtering" {
    try testing.expectEqual(gpu.vk.Filter.nearest, sss.sampler_info.min_filter);
    try testing.expectEqual(gpu.vk.Filter.nearest, sss.sampler_info.mag_filter);
    try testing.expectEqual(gpu.vk.SamplerAddressMode.clamp_to_border, sss.sampler_info.address_mode_u);
    try testing.expectEqual(gpu.vk.SamplerAddressMode.clamp_to_border, sss.sampler_info.address_mode_v);
    try testing.expectEqual(gpu.vk.BorderColor.float_transparent_black, sss.sampler_info.border_color);
}
