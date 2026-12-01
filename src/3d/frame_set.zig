// Set 0 of every 3D-frame pipeline: the camera, the instances, the frame's
// light and the joints, each a ring of one region per frame slot behind a
// dynamic descriptor, so the set is written once and a frame is chosen by the
// offsets it is bound with.
//
// Smaller than the reference renderer's frame set (`binding/frame_set.zig`) by
// what frame zero does not read: no light list, local shadows, probes, clouds
// or previous poses. The joints ring holds the current pose only; an
// instance's `joint_base` counts from its start.

const std = @import("std");
const vk = @import("vulkan");
const Context = @import("../device/context.zig").Context;
const descriptors = @import("../binding/descriptors.zig");
const memory = @import("../memory/allocator.zig");
const per_frame = @import("../binding/per_frame.zig");
const uniforms = @import("uniforms.zig");

const Allocator = std.mem.Allocator;

// One literal per binding names its ring as well, so the descriptor writes
// and the dynamic offsets are both derived from it and cannot disagree. Vulkan
// takes dynamic offsets in increasing binding order (vkCmdBindDescriptorSets),
// which the comptime check below holds the table to.
const Ring = enum { camera, instances, light, joints };

const Entry = struct {
    binding: descriptors.Binding,
    ring: Ring,
};

const entries = [_]Entry{
    .{
        // The vertex stage projects by it, the sky's fragments cast rays from
        // it, and the fog reads the eye.
        .binding = .{ .slot = 0, .name = "camera", .kind = .uniform_buffer_dynamic, .stages = .{ .vertex_bit = true, .fragment_bit = true } },
        .ring = .camera,
    },
    .{
        .binding = .{ .slot = 1, .name = "instances", .kind = .storage_buffer_dynamic, .stages = .{ .vertex_bit = true } },
        .ring = .instances,
    },
    .{
        // The vertex stage reads the overhead map's view from it.
        .binding = .{ .slot = 2, .name = "light", .kind = .uniform_buffer_dynamic, .stages = .{ .vertex_bit = true, .fragment_bit = true } },
        .ring = .light,
    },
    .{
        // Storage: a scene's joints outgrow the 16384 bytes a uniform range is
        // guaranteed (vk.xml, maxUniformBufferRange) at 256 matrices.
        .binding = .{ .slot = 3, .name = "joints", .kind = .storage_buffer_dynamic, .stages = .{ .vertex_bit = true } },
        .ring = .joints,
    },
};

pub const bindings = blk: {
    var out: [entries.len]descriptors.Binding = undefined;
    for (entries, &out) |entry, *binding| binding.* = entry.binding;
    break :blk out;
};

comptime {
    for (entries[1..], entries[0 .. entries.len - 1]) |next, previous| {
        if (next.binding.slot <= previous.binding.slot)
            @compileError("frame set bindings are not in increasing slot order");
    }
    for (entries, 0..) |entry, index| {
        if (@backingInt(entry.ring) != index)
            @compileError("frame set rings are not in the table's order");
    }
}

fn usageFor(comptime kind: vk.DescriptorType) vk.BufferUsageFlags {
    return switch (kind) {
        .uniform_buffer_dynamic => .{ .uniform_buffer_bit = true },
        .storage_buffer_dynamic => .{ .storage_buffer_bit = true },
        else => @compileError("frame set binding is not a dynamic buffer"),
    };
}

const Sets = descriptors.Sets(&bindings);

pub const InitError = per_frame.InitError || per_frame.LayoutError || descriptors.InitError;

pub const UpdateError = error{
    // More instances or joints than the rings were built for: how much a
    // scene holds is the scene's business, so this is reported, not asserted.
    InstanceCapacityExceeded,
    JointCapacityExceeded,
};

pub const Capacity = struct {
    instances: usize,
    joints: usize,
};

// What one frame writes.
pub const Contents = struct {
    camera: uniforms.Camera,
    instances: []const uniforms.Instance,
    joints: []const uniforms.Joint,
    light: uniforms.Light,
};

pub fn validate(capacity: Capacity, contents: Contents) UpdateError!void {
    if (contents.instances.len > capacity.instances) return error.InstanceCapacityExceeded;
    if (contents.joints.len > capacity.joints) return error.JointCapacityExceeded;
}

pub const FrameSet = struct {
    camera: per_frame.PerFrame(uniforms.Camera),
    instances: per_frame.PerFrame(uniforms.Instance),
    light: per_frame.PerFrame(uniforms.Light),
    joints: per_frame.PerFrame(uniforms.Joint),
    sets: Sets,

    // `frames` regions in each ring, one per frame slot. A ring needs at least
    // one element, so a scene with no joints still gets a one-matrix ring.
    pub fn init(
        context: *const Context,
        memory_allocator: *memory.MemoryAllocator,
        allocator: Allocator,
        frames: usize,
        sizes: Capacity,
    ) InitError!FrameSet {
        var camera = try per_frame.PerFrame(uniforms.Camera).init(context, memory_allocator, frames, 1, usageFor(entries[0].binding.kind));
        errdefer camera.deinit();
        var instances = try per_frame.PerFrame(uniforms.Instance).init(context, memory_allocator, frames, sizes.instances, usageFor(entries[1].binding.kind));
        errdefer instances.deinit();
        var light = try per_frame.PerFrame(uniforms.Light).init(context, memory_allocator, frames, 1, usageFor(entries[2].binding.kind));
        errdefer light.deinit();
        var joints = try per_frame.PerFrame(uniforms.Joint).init(context, memory_allocator, frames, @max(sizes.joints, 1), usageFor(entries[3].binding.kind));
        errdefer joints.deinit();

        var sets = try Sets.init(context, allocator, 1);
        errdefer sets.deinit(context, allocator);

        // In the order of `Ring`, which the comptime check ties to the table.
        const infos = [_]vk.DescriptorBufferInfo{
            camera.descriptor(),
            instances.descriptor(),
            light.descriptor(),
            joints.descriptor(),
        };
        var writes: [entries.len]vk.WriteDescriptorSet = undefined;
        inline for (entries, &writes) |entry, *write| write.* = .{
            .dst_set = sets.set(0),
            .dst_binding = entry.binding.slot,
            .dst_array_element = 0,
            .descriptor_count = 1,
            .descriptor_type = entry.binding.kind,
            .p_image_info = &no_images,
            .p_buffer_info = @ptrCast(&infos[@backingInt(entry.ring)]),
            .p_texel_buffer_view = &no_texel_buffers,
        };
        context.device.updateDescriptorSets(&writes, null);

        return .{ .camera = camera, .instances = instances, .light = light, .joints = joints, .sets = sets };
    }

    pub fn deinit(self: *FrameSet, context: *const Context, allocator: Allocator) void {
        self.sets.deinit(context, allocator);
        self.joints.deinit();
        self.light.deinit();
        self.instances.deinit();
        self.camera.deinit();
        self.* = undefined;
    }

    pub fn capacity(self: *const FrameSet) Capacity {
        return .{ .instances = self.instances.count, .joints = self.joints.count };
    }

    // Writes slot `frame`'s regions. Only after that slot's fence: the device
    // may still be reading what the slot held two frames ago.
    pub fn update(self: *FrameSet, frame: usize, contents: Contents) UpdateError!void {
        try validate(self.capacity(), contents);
        self.camera.slice(frame)[0] = contents.camera;
        @memcpy(self.instances.slice(frame)[0..contents.instances.len], contents.instances);
        @memcpy(self.joints.slice(frame)[0..contents.joints.len], contents.joints);
        self.light.slice(frame)[0] = contents.light;
    }

    pub fn dynamicOffsets(self: *const FrameSet, frame: usize) [entries.len]u32 {
        var offsets: [entries.len]u32 = undefined;
        inline for (entries, &offsets) |entry, *offset| {
            offset.* = switch (entry.ring) {
                .camera => self.camera.dynamicOffset(frame),
                .instances => self.instances.dynamicOffset(frame),
                .light => self.light.dynamicOffset(frame),
                .joints => self.joints.dynamicOffset(frame),
            };
        }
        return offsets;
    }

    pub fn bind(
        self: *const FrameSet,
        context: *const Context,
        command_buffer: vk.CommandBuffer,
        pipeline_layout: vk.PipelineLayout,
        frame: usize,
    ) void {
        const offsets = self.dynamicOffsets(frame);
        context.device.cmdBindDescriptorSets(command_buffer, .graphics, pipeline_layout, 0, &.{self.sets.set(0)}, &offsets);
    }

    pub fn layout(self: *const FrameSet) vk.DescriptorSetLayout {
        return self.sets.layout;
    }
};

const no_images = [_]vk.DescriptorImageInfo{};
const no_texel_buffers = [_]vk.BufferView{};
