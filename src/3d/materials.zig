// The 3D frame's materials: set 1, the packed material array every surface
// indexes by its instance, and set 2, one set per material holding its base
// colour, the one texture this frame samples.
//
// The array is the reference renderer's record, unchanged, so a level packs and
// uploads its materials once whichever frame draws them; this frame reads its
// base colour, emission, cutoff and the base colour's transform. A texture set
// arrives with all five of a material's images resolved, and only the first
// is written here.

const std = @import("std");
const vk = @import("vulkan");
const res = @import("lenore-resources");
const Context = @import("../device/context.zig").Context;
const descriptors = @import("../binding/descriptors.zig");
const materials = @import("../binding/materials.zig");
const pipeline = @import("../binding/pipeline.zig");
const resources = @import("../store/resources.zig");

const Allocator = std.mem.Allocator;
const AlphaMode = res.MaterialInfo.Rendering.AlphaMode;

pub const array_bindings = materials.bindings;
pub const texture_bindings = [_]descriptors.Binding{
    .{ .slot = 0, .name = "base_colour", .kind = .combined_image_sampler, .stages = .{ .fragment_bit = true } },
};

const ArraySets = descriptors.Sets(&array_bindings);
const TextureSets = descriptors.Sets(&texture_bindings);

pub const InitError = descriptors.InitError || Allocator.Error;

pub const MaterialError = error{
    // An index past the capacity the sets were made for.
    MaterialIndexOutOfRange,
};

pub const Materials = struct {
    array: ArraySets,
    textures: TextureSets,
    // Each material's alpha mode once its textures are written, so a draw
    // knows its pipeline and a material never written is never drawn.
    modes: []?AlphaMode,
    allocator: Allocator,

    pub fn init(context: *const Context, allocator: Allocator, capacity: u32) InitError!Materials {
        var array = try ArraySets.init(context, allocator, 1);
        errdefer array.deinit(context, allocator);
        var textures = try TextureSets.init(context, allocator, @max(capacity, 1));
        errdefer textures.deinit(context, allocator);
        const modes = try allocator.alloc(?AlphaMode, capacity);
        @memset(modes, null);
        return .{ .array = array, .textures = textures, .modes = modes, .allocator = allocator };
    }

    pub fn deinit(self: *Materials, context: *const Context) void {
        self.allocator.free(self.modes);
        self.textures.deinit(context, self.allocator);
        self.array.deinit(context, self.allocator);
        self.* = undefined;
    }

    // Points set 1 at a level's material array. Cold: before anything is
    // recorded against it.
    pub fn setBuffer(self: *Materials, context: *const Context, storage: *const materials.MaterialStorage) void {
        materials.write(context, self.array.set(0), storage);
    }

    // Writes material `index`'s base colour and records how it is drawn.
    pub fn setTextures(
        self: *Materials,
        context: *const Context,
        index: u32,
        textures: *const resources.TextureSet,
        alpha: AlphaMode,
    ) MaterialError!void {
        if (index >= self.modes.len) return error.MaterialIndexOutOfRange;
        const info: vk.DescriptorImageInfo = .{
            .sampler = textures.base_colour.sampler,
            .image_view = textures.base_colour.view,
            .image_layout = .shader_read_only_optimal,
        };
        const write: vk.WriteDescriptorSet = .{
            .dst_set = self.textures.set(index),
            .dst_binding = texture_bindings[0].slot,
            .dst_array_element = 0,
            .descriptor_count = 1,
            .descriptor_type = texture_bindings[0].kind,
            .p_image_info = @ptrCast(&info),
            .p_buffer_info = &no_buffers,
            .p_texel_buffer_view = &no_texel_buffers,
        };
        context.device.updateDescriptorSets(&.{write}, null);
        self.modes[index] = alpha;
    }

    // Forgets every material, for a level being unloaded. The sets stay and
    // are written again by the next level.
    pub fn clear(self: *Materials) void {
        @memset(self.modes, null);
    }

    // The pipeline mode a material draws with: masked materials share the
    // solid one and discard in the shader. Null for one never written.
    pub fn mode(self: *const Materials, index: u32) ?pipeline.Mode {
        const alpha_mode = self.alphaOf(index) orelse return null;
        return pipeline.modeFor(alpha_mode);
    }

    pub fn masked(self: *const Materials, index: u32) bool {
        return self.alphaOf(index) == .mask;
    }

    fn alphaOf(self: *const Materials, index: u32) ?AlphaMode {
        return if (index < self.modes.len) self.modes[index] else null;
    }

    pub fn arraySet(self: *const Materials) vk.DescriptorSet {
        return self.array.set(0);
    }

    pub fn textureSet(self: *const Materials, index: u32) vk.DescriptorSet {
        return self.textures.set(index);
    }

    pub fn arrayLayout(self: *const Materials) vk.DescriptorSetLayout {
        return self.array.layout;
    }

    pub fn textureLayout(self: *const Materials) vk.DescriptorSetLayout {
        return self.textures.layout;
    }
};

const no_buffers = [_]vk.DescriptorBufferInfo{};
const no_texel_buffers = [_]vk.BufferView{};
