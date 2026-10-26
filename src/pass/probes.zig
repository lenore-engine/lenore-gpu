const std = @import("std");
const vk = @import("vulkan");

const acceleration = @import("../object/acceleration.zig");
const buffer_module = @import("../object/buffer.zig");
const Buffer = buffer_module.Buffer;
const commands = @import("../device/commands.zig");
const Context = @import("../device/context.zig").Context;
const descriptors = @import("../binding/descriptors.zig");
const memory = @import("../memory/allocator.zig");
const pipeline = @import("../binding/pipeline.zig");
const uniforms = @import("../binding/uniforms.zig");

const Allocator = std.mem.Allocator;

// The indirect-light probe field: a lattice of probes, each holding the
// second-order spherical harmonics of the radiance around it and a small
// octahedral map of the distances its rays travelled, rebuilt by a compute
// pass that traces the scene with inline ray queries. The main pass reads the
// two buffers through the scene set and lights every surface's diffuse
// indirect term from the eight probes around it.
//
// This owns the field's buffers, the world-space triangles with their albedo,
// the acceleration structures over them, and the update and blend pipelines.
//
// A field is a sequence of keys, each the field settled under the lighting of
// one moment. Four buffer pairs (harmonics and moments) hold them by role: the
// older and newer key, which are what is shown, and two working pairs that the
// next key's updates alternate between. Roles move by renaming, never by
// copying. Every frame the shown harmonics are written as a blend of the two
// keys into a fifth pair, the only one the scene set names, so its descriptors
// are written once and a key still being prepared never reaches shading.
//
// A key is settled synchronously (`settle`, a load-time or console-command
// cost) or prepared over frames (`prepare`, then `recordPreparation` each
// frame, `complete` once the last slice's frame has finished, `promote`).

pub const sh_count = 9;
// Bytes per coefficient in the field the scene reads.
pub const shown_sh_stride = 8;
pub const moment_texels = 64;
// One workgroup per probe; the shader's `numthreads`.
const rays_per_probe = 64;

// The grid as both shaders read it; defined beside the light block, which
// carries it to the main pass.
pub const GridParams = uniforms.ProbeGrid;

// Mirrors `Triangle` in probes.slang: world-space corners, the albedo's red,
// green and blue in the fourth lanes of the three.
pub const Triangle = extern struct {
    a: [4]f32,
    b: [4]f32,
    c: [4]f32,
};

// Mirrors `ProbeRay` in probes.slang, including the storage-array stride.
pub const ProbeRay = extern struct {
    direction: [3]f32 align(16),
    distance: f32,
    backface: u32,
    escaped: u32,
    primitive: u32,
    padding: u32,
    position: [3]f32,
    position_padding: f32,
    normal: [3]f32,
    normal_padding: f32,
    albedo: [3]f32,
    albedo_padding: f32,
    sun: [3]f32,
    sun_padding: f32,
    lamps: [3]f32,
    lamps_padding: f32,
    field: [3]f32,
    field_padding: f32,
    radiance: [3]f32,
    radiance_padding: f32,
};

pub const ProbeCoefficients = struct {
    roles: [4][9][4]f32,
    shown: [9][4]f32,
    older: u2,
    newer: u2,
    read: u2,
    write: u2,
    preparing: bool,
};

// Mirrors `UpdatePushConstants` in probes.slang.
pub const PushConstants = extern struct {
    grid: GridParams,
    sky: [3]f32,
    light_count: u32,
    ground: [3]f32,
    hysteresis: f32,
    rotation: [4]f32,
    first_probe: u32,
    probe_count: u32,
    max_distance: f32,
    max_ray_radiance: f32,
};

pub const push_constant_range: vk.PushConstantRange = .{
    .stage_flags = .{ .compute_bit = true },
    .offset = 0,
    .size = @sizeOf(PushConstants),
};

pub const bindings = [_]descriptors.Binding{
    .{ .slot = 0, .name = "scene_acceleration", .kind = .acceleration_structure_khr, .stages = .{ .compute_bit = true } },
    .{ .slot = 1, .name = "triangles", .kind = .storage_buffer, .stages = .{ .compute_bit = true } },
    .{ .slot = 3, .name = "probe_sh", .kind = .storage_buffer, .stages = .{ .compute_bit = true } },
    .{ .slot = 4, .name = "probe_moments", .kind = .storage_buffer, .stages = .{ .compute_bit = true } },
    .{ .slot = 5, .name = "next_sh", .kind = .storage_buffer, .stages = .{ .compute_bit = true } },
    .{ .slot = 6, .name = "next_moments", .kind = .storage_buffer, .stages = .{ .compute_bit = true } },
};

pub const Sets = descriptors.Sets(&bindings);
const light_bindings = [_]descriptors.Binding{
    .{ .slot = 0, .name = "probe_lights", .kind = .storage_buffer, .stages = .{ .compute_bit = true } },
};
// Set 0 lights a synchronous settle and set 1 a preparation, each from its own
// buffer: a preparation's lights live across frames, a settle's for one wait.
const LightSets = descriptors.Sets(&light_bindings);
const blend_bindings = [_]descriptors.Binding{
    .{ .slot = 0, .name = "older_sh", .kind = .storage_buffer, .stages = .{ .compute_bit = true } },
    .{ .slot = 1, .name = "newer_sh", .kind = .storage_buffer, .stages = .{ .compute_bit = true } },
    .{ .slot = 2, .name = "shown_sh", .kind = .storage_buffer, .stages = .{ .compute_bit = true } },
};
// One set per (older, newer) pair of field buffers, at `older * 4 + newer`.
// Older equal to newer is the field shown alone.
const BlendSets = descriptors.Sets(&blend_bindings);

// The field's fixed shown pair in the scene set, after the occlusion slot.
// The renderer joins these with the others there.
pub const scene_bindings = [_]descriptors.Binding{
    .{ .slot = 7, .name = "probe_sh", .kind = .storage_buffer, .stages = .{ .fragment_bit = true } },
    .{ .slot = 8, .name = "probe_moments", .kind = .storage_buffer, .stages = .{ .fragment_bit = true } },
};

pub const Shader = struct {
    spirv: []const u32,
    update_entry: [*:0]const u8,
    blend_entry: [*:0]const u8,
    rays_entry: [*:0]const u8,
};

// Points the scene set's two slots at a field's buffers, or at any storage
// buffer when there is none: the main pass reads them only while the grid in
// the light block is enabled, but a descriptor has to name something either
// way. When no frame is in flight.
pub fn writeScene(context: *const Context, scene_set: vk.DescriptorSet, sh_buffer: *const Buffer, moment_buffer: *const Buffer) void {
    const infos = [_]vk.DescriptorBufferInfo{
        .{ .buffer = sh_buffer.handle, .offset = 0, .range = vk.WHOLE_SIZE },
        .{ .buffer = moment_buffer.handle, .offset = 0, .range = vk.WHOLE_SIZE },
    };
    var writes: [scene_bindings.len]vk.WriteDescriptorSet = undefined;
    for (&writes, scene_bindings, &infos) |*write, binding, *info| {
        write.* = .{
            .dst_set = scene_set,
            .dst_binding = binding.slot,
            .dst_array_element = 0,
            .descriptor_count = 1,
            .descriptor_type = binding.kind,
            .p_image_info = &no_images,
            .p_buffer_info = @ptrCast(info),
            .p_texel_buffer_view = &no_texel_buffers,
        };
    }
    context.device.updateDescriptorSets(&writes, null);
}

// Vulkan specification, VkWriteDescriptorSet: the members not selected by
// descriptorType are ignored, but the pointers are not optional.
const no_images = [_]vk.DescriptorImageInfo{};
const no_texel_buffers = [_]vk.BufferView{};

pub const InitError = error{
    // The device did not enable ray queries, which the update traces with.
    RayQueryDisabled,
    // No triangles to trace, or no probes.
    EmptyField,
    // More triangles than a primitive index or a buffer size can carry.
    TooManyTriangles,
} || buffer_module.InitError || buffer_module.UploadError || acceleration.BuildError ||
    commands.BeginError || commands.SubmitError || descriptors.InitError ||
    descriptors.WriteError || pipeline.CreateError;

pub const SettleError = error{
    // More lights than the update's buffer holds.
    TooManyLights,
    // A progress share or a blend factor outside [0, 1], or not finite.
    InvalidProgress,
    // Zero updates: a key with no update in it is the key it started from.
    InvalidIterations,
    // A preparation began while another was in progress or not yet promoted.
    PreparationBusy,
    NotPrepared,
} || buffer_module.UploadError || commands.BeginError || commands.SubmitError;

// What an update lights the field with, besides the scene.
pub const Lighting = struct {
    lights: []const uniforms.Light,
    // Radiance from where a ray leaves the scene: the ambient's sky and ground.
    sky: [3]f32 = .{ 0, 0, 0 },
    ground: [3]f32 = .{ 0, 0, 0 },
    // How far a ray looks before it counts as leaving the scene, in metres.
    max_distance: f32 = 100,
    // Maximum Rec. 709 luminance returned by one probe ray.
    max_ray_radiance: f32 = std.math.inf(f32),
};

// The rotation applied to the rays of update `index`, as a unit quaternion
// (x, y, z, w). Successive updates turn the ray set by the golden angle about
// axes that themselves walk a Fibonacci spiral, so the blended field converges
// over the sphere rather than over the same 64 directions; any well-spread
// sequence serves, and this one needs no random state.
pub fn rotationFor(index: u32) [4]f32 {
    const golden_angle: f32 = std.math.pi * (3.0 - @sqrt(5.0));
    const n: f32 = 97;
    const i: f32 = @floatFromInt(index % 97);
    const y = 1 - (2 * i + 1) / n;
    const radius = @sqrt(@max(0, 1 - y * y));
    const axis_angle = i * golden_angle;
    const axis = [3]f32{ radius * @cos(axis_angle), y, radius * @sin(axis_angle) };
    const half = 0.5 * @as(f32, @floatFromInt(index)) * golden_angle;
    const s = @sin(half);
    return .{ axis[0] * s, axis[1] * s, axis[2] * s, @cos(half) };
}

// One dispatch of a preparation: probes `first_probe` to `first_probe + count`
// of update `update`.
pub const Slice = struct {
    update: u32,
    first_probe: u32,
    count: u32,
};

// The slices one frame records. A preparation is `updates` times `probes`
// probe updates in order, `done` of them already recorded; this frame records
// what `share` of the whole says is due by now, at most `cap`. A frame's run
// may cross an update boundary, which splits it into two slices.
//
// Counted in probes rather than in GPU time, so the cap is a time budget
// divided by what a probe was measured to cost.
pub const Slices = struct {
    probes: u32,
    cursor: u64,
    end: u64,

    pub fn init(updates: u32, probes: u32, done: u64, share: f32, cap: u32) error{InvalidProgress}!Slices {
        if (!std.math.isFinite(share) or share < 0 or share > 1) return error.InvalidProgress;
        const total = @as(u64, updates) * probes;
        const due: u64 = if (share == 1) total else @intFromFloat(@floor(@as(f64, @floatFromInt(total)) * share));
        const start = @min(done, total);
        return .{ .probes = probes, .cursor = start, .end = start + @min(@as(u64, cap), @max(due, start) - start) };
    }

    pub fn next(self: *Slices) ?Slice {
        if (self.cursor == self.end) return null;
        const first: u32 = @intCast(self.cursor % self.probes);
        const count: u32 = @intCast(@min(self.end - self.cursor, self.probes - first));
        const result: Slice = .{ .update = @intCast(self.cursor / self.probes), .first_probe = first, .count = count };
        self.cursor += count;
        return result;
    }
};

// Which of the four field buffers holds which key. The working pair is where a
// key under preparation lives: its first update reads the newer key and writes
// `working[0]`, and each after it reads what the one before wrote.
pub const Roles = struct {
    older: u2 = 0,
    newer: u2 = 1,
    working: [2]u2 = .{ 2, 3 },

    pub const Pair = struct { read: u2, write: u2 };

    pub fn pair(self: Roles, update: u32) Pair {
        return .{
            .read = if (update == 0) self.newer else self.working[(update - 1) % 2],
            .write = self.working[update % 2],
        };
    }

    // A cold settle starts from `working[1]` cleared to zero instead of from
    // the newer key, so its first update has nothing to blend with.
    pub fn settlePair(self: Roles, update: u32, mode: SettleMode) Pair {
        var result = self.pair(update);
        if (mode == .cold and update == 0) result.read = self.working[1];
        return result;
    }

    // The update set reading `read` and writing `write`: the twelve ordered
    // pairs of distinct buffers, row by row with the diagonal left out.
    pub fn setIndex(pair_value: Pair) usize {
        return @as(usize, pair_value.read) * 3 + @as(usize, pair_value.write) - @intFromBool(pair_value.write > pair_value.read);
    }

    // A finished key of `updates` updates becomes the newer and the newer the
    // older. The retired older key and the working buffer the last update did
    // not write become the next preparation's working pair. A synchronous
    // settle ends the same way.
    pub fn promote(self: *Roles, updates: u32) void {
        const result = (updates - 1) % 2;
        const retired = self.older;
        const unused = self.working[1 - result];
        self.older = self.newer;
        self.newer = self.working[result];
        self.working = .{ retired, unused };
    }
};

// Cold: from nothing, the hysteresis ramping as `settleHysteresis` says, for a
// first key or a jump in time. Warm: from the newer key at the full
// hysteresis, for a key close to it.
pub const SettleMode = enum { cold, warm };

// Recording: slices are still due. Submitted: the last slice is in a frame
// that has not finished. Ready: it has, and the key may be promoted.
const Preparation = enum { idle, recording, submitted, ready };

pub const ProbeField = struct {
    context: *const Context,
    allocator: Allocator,
    module: vk.ShaderModule,
    rays_entry: [*:0]const u8,
    layout: vk.PipelineLayout,
    pipeline: vk.Pipeline,
    sets: Sets,
    light_sets: LightSets,
    blend_sets: BlendSets,
    blend_pipeline: vk.Pipeline,
    grid: GridParams,
    sh: [4]Buffer,
    moments: [4]Buffer,
    shown_sh: Buffer,
    shown_moments: Buffer,
    triangles: Buffer,
    lights: Buffer,
    preparation_lights: Buffer,
    bottom_level: acceleration.AccelerationStructure,
    top_level: acceleration.AccelerationStructure,
    roles: Roles = .{},
    // Counts every update a key has had, settled or prepared, so successive
    // keys never trace the same ray directions.
    rotation: u32 = 0,
    // Show the newer key alone: true after the first settle, until a second
    // key exists to blend from.
    shown_alone: bool = true,
    // The newer key's moments have not been copied into the shown pair yet.
    moments_dirty: bool = true,
    preparation: Preparation = .idle,
    prepared_updates: u32 = 0,
    // Probe updates of the preparation recorded so far.
    done: u64 = 0,
    // The preparation's lighting; each slice sets its own probe range and
    // rotation on a copy.
    preparation_push: PushConstants = undefined,

    // Builds the acceleration structures over `world_triangles` and clears the
    // field. Synchronous: records into a one-shot command buffer from `pool`
    // and waits, which is a load-time cost.
    pub fn init(
        context: *const Context,
        memory_allocator: *memory.MemoryAllocator,
        allocator: Allocator,
        pool: vk.CommandPool,
        grid: GridParams,
        world_triangles: []const Triangle,
        shader: Shader,
    ) InitError!ProbeField {
        if (!context.ray_query_enabled) return error.RayQueryDisabled;
        const probe_count = grid.probeCount();
        if (probe_count == 0 or world_triangles.len == 0) return error.EmptyField;
        // Three vertices each, counted in a u32 by the bottom-level build.
        if (world_triangles.len > std.math.maxInt(u32) / 3) return error.TooManyTriangles;

        const storage: vk.BufferUsageFlags = .{ .storage_buffer_bit = true, .transfer_dst_bit = true, .transfer_src_bit = true };
        var sh: [4]Buffer = undefined;
        var moments: [4]Buffer = undefined;
        var created: usize = 0;
        errdefer for (0..created) |i| {
            sh[i].deinit();
            moments[i].deinit();
        };
        for (0..4) |i| {
            sh[i] = try Buffer.init(context, memory_allocator, @as(u64, probe_count) * sh_count * 16, storage, .device);
            moments[i] = Buffer.init(context, memory_allocator, @as(u64, probe_count) * moment_texels * 8, storage, .device) catch |err| {
                sh[i].deinit();
                return err;
            };
            created += 1;
        }

        // Four half floats per coefficient, which probes.slang's blend packs.
        var shown_sh = try Buffer.init(context, memory_allocator, @as(u64, probe_count) * sh_count * shown_sh_stride, storage, .device);
        errdefer shown_sh.deinit();
        var shown_moments = try Buffer.init(context, memory_allocator, @as(u64, probe_count) * moment_texels * 8, storage, .device);
        errdefer shown_moments.deinit();

        var triangles = try Buffer.init(
            context,
            memory_allocator,
            @as(u64, world_triangles.len) * @sizeOf(Triangle),
            .{ .storage_buffer_bit = true },
            .upload,
        );
        errdefer triangles.deinit();
        try triangles.upload(std.mem.sliceAsBytes(world_triangles));

        var lights = try Buffer.init(
            context,
            memory_allocator,
            @as(u64, uniforms.max_lights) * @sizeOf(uniforms.Light),
            .{ .storage_buffer_bit = true },
            .upload,
        );
        errdefer lights.deinit();

        var preparation_lights = try Buffer.init(context, memory_allocator, @as(u64, uniforms.max_lights) * @sizeOf(uniforms.Light), .{ .storage_buffer_bit = true }, .upload);
        errdefer preparation_lights.deinit();

        // The positions alone, three vertices a triangle, which is what the
        // bottom-level build reads. Freed once the build has run.
        var positions = try Buffer.init(
            context,
            memory_allocator,
            @as(u64, world_triangles.len) * 3 * @sizeOf([3]f32),
            .{ .shader_device_address_bit = true, .acceleration_structure_build_input_read_only_bit_khr = true },
            .upload,
        );
        defer positions.deinit();
        {
            const mapped = positions.allocation.mappedBytes() orelse return error.BufferNotHostVisible;
            const out = std.mem.bytesAsSlice([3]f32, mapped[0 .. world_triangles.len * 3 * @sizeOf([3]f32)]);
            for (world_triangles, 0..) |triangle, i| {
                out[3 * i] = triangle.a[0..3].*;
                out[3 * i + 1] = triangle.b[0..3].*;
                out[3 * i + 2] = triangle.c[0..3].*;
            }
        }

        const command = try commands.beginOneShot(context, pool);
        errdefer context.device.freeCommandBuffers(pool, &.{command});
        var bottom_pending = try acceleration.recordBottomLevel(context, memory_allocator, command, .{
            .positions = &positions,
            .vertex_count = @intCast(world_triangles.len * 3),
        });
        errdefer bottom_pending.deinit();
        var top_pending = try acceleration.recordTopLevel(context, memory_allocator, command, &.{
            .{ .bottom_level = &bottom_pending.structure },
        });
        errdefer top_pending.deinit();
        // A field that has never been updated reads as no light and no
        // visibility: zero harmonics, zero moments.
        for (0..4) |i| {
            context.device.cmdFillBuffer(command, sh[i].handle, 0, vk.WHOLE_SIZE, 0);
            context.device.cmdFillBuffer(command, moments[i].handle, 0, vk.WHOLE_SIZE, 0);
        }
        recordBarrier(context, command, .{ .clear_bit = true }, .{ .transfer_write_bit = true });
        try commands.submitOneShotAndWait(context, pool, command);
        var bottom_level = bottom_pending.finish();
        errdefer bottom_level.deinit();
        var top_level = top_pending.finish();
        errdefer top_level.deinit();

        const module = try pipeline.createModule(context, shader.spirv);
        errdefer context.device.destroyShaderModule(module, null);
        var sets = try Sets.init(context, allocator, 12);
        errdefer sets.deinit(context, allocator);
        var light_sets = try LightSets.init(context, allocator, 2);
        errdefer light_sets.deinit(context, allocator);
        var blend_sets = try BlendSets.init(context, allocator, 16);
        errdefer blend_sets.deinit(context, allocator);
        const layout = try pipeline.createLayout(context, .{
            .descriptor_sets = &.{ sets.layout, light_sets.layout, blend_sets.layout },
            .push_constants = &.{push_constant_range},
        });
        errdefer context.device.destroyPipelineLayout(layout, null);
        const update_pipeline = try pipeline.createCompute(context, .{
            .layout = layout,
            .stage = .{ .module = module, .entry_point = shader.update_entry },
        });
        errdefer context.device.destroyPipeline(update_pipeline, null);

        const blend_pipeline = try pipeline.createCompute(context, .{
            .layout = layout,
            .stage = .{ .module = module, .entry_point = shader.blend_entry },
        });
        errdefer context.device.destroyPipeline(blend_pipeline, null);
        light_sets.writeBuffers(context, 0, .{ .probe_lights = descriptors.BufferSource{ .buffer = &lights } });
        light_sets.writeBuffers(context, 1, .{ .probe_lights = descriptors.BufferSource{ .buffer = &preparation_lights } });
        for (0..4) |i| {
            for (0..4) |j| {
                blend_sets.writeBuffers(context, i * 4 + j, .{
                    .older_sh = descriptors.BufferSource{ .buffer = &sh[i] },
                    .newer_sh = descriptors.BufferSource{ .buffer = &sh[j] },
                    .shown_sh = descriptors.BufferSource{ .buffer = &shown_sh },
                });
                if (i == j) continue;
                const index = Roles.setIndex(.{ .read = @intCast(i), .write = @intCast(j) });
                sets.writeBuffers(context, index, .{
                    .triangles = descriptors.BufferSource{ .buffer = &triangles },
                    .probe_sh = descriptors.BufferSource{ .buffer = &sh[i] },
                    .probe_moments = descriptors.BufferSource{ .buffer = &moments[i] },
                    .next_sh = descriptors.BufferSource{ .buffer = &sh[j] },
                    .next_moments = descriptors.BufferSource{ .buffer = &moments[j] },
                });
                try sets.writeAccelerationStructures(context, index, .{
                    .scene_acceleration = descriptors.AccelerationSource.one(&top_level),
                });
            }
        }

        return .{
            .context = context,
            .allocator = allocator,
            .module = module,
            .rays_entry = shader.rays_entry,
            .layout = layout,
            .pipeline = update_pipeline,
            .sets = sets,
            .light_sets = light_sets,
            .blend_sets = blend_sets,
            .blend_pipeline = blend_pipeline,
            .grid = grid,
            .sh = sh,
            .moments = moments,
            .shown_sh = shown_sh,
            .shown_moments = shown_moments,
            .triangles = triangles,
            .lights = lights,
            .preparation_lights = preparation_lights,
            .bottom_level = bottom_level,
            .top_level = top_level,
        };
    }

    // Vulkan specification, vkDestroy*: every submission naming any of these
    // must have completed. The caller drains the device.
    pub fn deinit(self: *ProbeField) void {
        const device = self.context.device;
        device.destroyPipeline(self.pipeline, null);
        device.destroyPipeline(self.blend_pipeline, null);
        device.destroyPipelineLayout(self.layout, null);
        self.sets.deinit(self.context, self.allocator);
        self.light_sets.deinit(self.context, self.allocator);
        self.blend_sets.deinit(self.context, self.allocator);
        device.destroyShaderModule(self.module, null);
        self.top_level.deinit();
        self.bottom_level.deinit();
        self.lights.deinit();
        self.preparation_lights.deinit();
        self.shown_sh.deinit();
        self.shown_moments.deinit();
        self.triangles.deinit();
        for (&self.sh) |*buffer| buffer.deinit();
        for (&self.moments) |*buffer| buffer.deinit();
        self.* = undefined;
    }

    // Synchronous console diagnostic. It reads the input to the next update,
    // including a partially prepared key, without advancing the preparation.
    pub fn inspectRays(self: *ProbeField, pool: vk.CommandPool, probe: u32, lighting: Lighting, out: []ProbeRay) !usize {
        // Whole groups of the entry's 64 threads.
        const count: u32 = @intCast(out.len / 64 * 64);
        if (probe >= self.grid.probeCount()) return error.InvalidProbe;
        if (count == 0) return error.OutputTooSmall;
        if (lighting.lights.len > uniforms.max_lights) return error.TooManyLights;
        try self.context.waitIdle();
        try self.lights.upload(std.mem.sliceAsBytes(lighting.lights));
        var output = try Buffer.init(self.context, self.triangles.memory_allocator, count * @sizeOf(ProbeRay), .{ .storage_buffer_bit = true }, .readback);
        defer output.deinit();
        const OutputSets = descriptors.Sets(&.{.{ .slot = 0, .name = "probe_rays", .kind = .storage_buffer, .stages = .{ .compute_bit = true } }});
        var output_sets = try OutputSets.init(self.context, self.allocator, 1);
        defer output_sets.deinit(self.context, self.allocator);
        output_sets.writeBuffers(self.context, 0, .{ .probe_rays = descriptors.BufferSource{ .buffer = &output } });
        const layout = try pipeline.createLayout(self.context, .{
            .descriptor_sets = &.{ self.sets.layout, self.light_sets.layout, self.blend_sets.layout, output_sets.layout },
            .push_constants = &.{push_constant_range},
        });
        defer self.context.device.destroyPipelineLayout(layout, null);
        const rays_pipeline = try pipeline.createCompute(self.context, .{
            .layout = layout,
            .stage = .{ .module = self.module, .entry_point = self.rays_entry },
        });
        defer self.context.device.destroyPipeline(rays_pipeline, null);
        const command = try commands.beginOneShot(self.context, pool);
        errdefer self.context.device.freeCommandBuffers(pool, &.{command});
        recordBarrier(self.context, command, .{ .all_commands_bit = true }, .{ .memory_write_bit = true });
        // At an update boundary the next slice reads the completed working
        // buffer. Before any preparation it reads the newer settled key.
        const update_index: u32 = if (self.preparation == .idle) 0 else @intCast(@min(self.done / self.grid.probeCount(), self.prepared_updates));
        const pair_value = self.roles.pair(update_index);
        const device = self.context.device;
        device.cmdBindPipeline(command, .compute, rays_pipeline);
        device.cmdBindDescriptorSets(command, .compute, layout, 0, &.{ self.sets.set(Roles.setIndex(pair_value)), self.light_sets.set(0), self.blend_sets.set(0), output_sets.set(0) }, &.{});
        var push = self.lightingPush(lighting, 0);
        push.first_probe = probe;
        push.probe_count = count;
        push.rotation = .{ 0, 0, 0, 1 };
        device.cmdPushConstants(command, layout, push_constant_range.stage_flags, 0, @sizeOf(PushConstants), @ptrCast(&push));
        device.cmdDispatch(command, count / 64, 1, 1);
        commands.recordMemoryBarrier(self.context, command, .{
            .src_stage = .{ .compute_shader_bit = true },
            .src_access = .{ .shader_storage_write_bit = true },
            .dst_stage = .{ .host_bit = true },
            .dst_access = .{ .host_read_bit = true },
        });
        try commands.submitOneShotAndWait(self.context, pool, command);
        const bytes = output.mapped() orelse return error.BufferNotHostVisible;
        @memcpy(std.mem.sliceAsBytes(out[0..count]), bytes[0 .. count * @sizeOf(ProbeRay)]);
        return count;
    }

    // Reads stored coefficients without advancing updates or rebuilding the shown field.
    pub fn inspectCoefficients(self: *ProbeField, pool: vk.CommandPool, probe: u32) !ProbeCoefficients {
        if (probe >= self.grid.probeCount()) return error.InvalidProbe;
        try self.context.waitIdle();
        const role_size = sh_count * @sizeOf([4]f32);
        const shown_size = sh_count * shown_sh_stride;
        var output = try Buffer.init(self.context, self.triangles.memory_allocator, 4 * role_size + shown_size, .{ .transfer_dst_bit = true }, .readback);
        defer output.deinit();
        const command = try commands.beginOneShot(self.context, pool);
        errdefer self.context.device.freeCommandBuffers(pool, &.{command});
        commands.recordMemoryBarrier(self.context, command, .{
            .src_stage = .{ .all_commands_bit = true },
            .src_access = .{ .memory_write_bit = true },
            .dst_stage = .{ .copy_bit = true },
            .dst_access = .{ .transfer_read_bit = true },
        });
        for (&self.sh, 0..) |*source, i| {
            try output.recordCopyFrom(source, command, .{
                .source_offset = @as(u64, probe) * role_size,
                .destination_offset = i * role_size,
                .size = role_size,
            });
        }
        try output.recordCopyFrom(&self.shown_sh, command, .{
            .source_offset = @as(u64, probe) * shown_size,
            .destination_offset = 4 * role_size,
            .size = shown_size,
        });
        commands.recordMemoryBarrier(self.context, command, .{
            .src_stage = .{ .copy_bit = true },
            .src_access = .{ .transfer_write_bit = true },
            .dst_stage = .{ .host_bit = true },
            .dst_access = .{ .host_read_bit = true },
        });
        try commands.submitOneShotAndWait(self.context, pool, command);
        const bytes = output.mapped() orelse return error.BufferNotHostVisible;
        const update_index: u32 = if (self.preparation == .idle) 0 else @intCast(@min(self.done / self.grid.probeCount(), self.prepared_updates));
        const pair_value = self.roles.pair(update_index);
        var result: ProbeCoefficients = .{
            .roles = undefined,
            .shown = undefined,
            .older = if (self.shown_alone) self.roles.newer else self.roles.older,
            .newer = self.roles.newer,
            .read = pair_value.read,
            .write = pair_value.write,
            .preparing = self.preparation != .idle,
        };
        @memcpy(std.mem.asBytes(&result.roles), bytes[0 .. 4 * role_size]);
        for (&result.shown, 0..) |*coefficient, i| {
            for (coefficient, 0..) |*lane, channel| {
                const offset = 4 * role_size + i * shown_sh_stride + channel / 2 * @sizeOf(u32);
                const word = std.mem.bytesToValue(u32, bytes[offset..][0..@sizeOf(u32)]);
                const half: u16 = @truncate(word >> @as(u5, @intCast(channel % 2 * 16)));
                lane.* = @floatCast(@as(f16, @bitCast(half)));
            }
        }
        return result;
    }

    // Runs `iterations` updates of every probe into a new newer key and waits.
    // Each update carries the light one bounce further through the field it
    // reads. Cancels a preparation in progress.
    //
    // The caller drains the device first: the light upload and the working
    // buffers may otherwise still be in use by a frame.
    //
    // One submission per update. The kernel driver resets a queue whose job
    // runs past its timeout (amdgpu's `lockup_timeout`), and a settle grows
    // with probes, triangles and lights times its updates: all 256 updates
    // in one job lost the device at 13500 probes over 131697 triangles on a
    // Radeon 780M.
    pub fn settle(self: *ProbeField, pool: vk.CommandPool, lighting: Lighting, iterations: u32, hysteresis: f32, mode: SettleMode) SettleError!void {
        if (iterations == 0) return error.InvalidIterations;
        if (lighting.lights.len > uniforms.max_lights) return error.TooManyLights;
        try self.lights.upload(std.mem.sliceAsBytes(lighting.lights));
        self.preparation = .idle;
        // Also orders each update after the one the submission before wrote:
        // a pipeline barrier's first synchronization scope is every command
        // earlier in submission order on the queue (Vulkan specification,
        // vkCmdPipelineBarrier2), across submissions too.
        const before = [_]vk.MemoryBarrier2{.{
            .src_stage_mask = .{ .all_commands_bit = true },
            .src_access_mask = .{ .memory_read_bit = true, .memory_write_bit = true },
            .dst_stage_mask = .{ .compute_shader_bit = true, .clear_bit = true },
            .dst_access_mask = .{ .shader_storage_read_bit = true, .shader_storage_write_bit = true, .transfer_write_bit = true },
        }};
        for (0..iterations) |i| {
            const iteration: u32 = @intCast(i);
            const command = try commands.beginOneShot(self.context, pool);
            errdefer self.context.device.freeCommandBuffers(pool, &.{command});
            self.context.device.cmdPipelineBarrier2(command, &.{ .memory_barrier_count = before.len, .p_memory_barriers = &before });
            if (mode == .cold and iteration == 0) {
                const input = self.roles.working[1];
                self.context.device.cmdFillBuffer(command, self.sh[input].handle, 0, vk.WHOLE_SIZE, 0);
                self.context.device.cmdFillBuffer(command, self.moments[input].handle, 0, vk.WHOLE_SIZE, 0);
                recordBarrier(self.context, command, .{ .clear_bit = true }, .{ .transfer_write_bit = true });
            }
            const pair_value = self.roles.settlePair(iteration, mode);
            var push = self.lightingPush(lighting, if (mode == .cold) settleHysteresis(iteration, hysteresis) else hysteresis);
            push.rotation = rotationFor(self.rotation);
            self.recordUpdate(command, pair_value, 0, &push);
            self.rotation +%= 1;
            recordBarrier(self.context, command, .{ .compute_shader_bit = true }, .{ .shader_storage_write_bit = true });
            try commands.submitOneShotAndWait(self.context, pool, command);
        }
        self.roles.promote(iterations);
        self.shown_alone = false;
        self.moments_dirty = true;
    }

    // Begins a warm key of `iterations` updates under `lighting`, recorded over
    // the frames that follow. Only once the last one was promoted: until then
    // its lights may still be read by a frame in flight.
    pub fn prepare(self: *ProbeField, lighting: Lighting, iterations: u32, hysteresis: f32) SettleError!void {
        if (self.preparation != .idle) return error.PreparationBusy;
        if (iterations == 0) return error.InvalidIterations;
        if (lighting.lights.len > uniforms.max_lights) return error.TooManyLights;
        try self.preparation_lights.upload(std.mem.sliceAsBytes(lighting.lights));
        self.preparation_push = self.lightingPush(lighting, hysteresis);
        self.prepared_updates = iterations;
        self.done = 0;
        self.preparation = .recording;
    }

    // Records the slices due by `share` of the preparation, at most `cap`
    // probes. True when this frame recorded the last one: its owner calls
    // `complete` once that frame's fence has signalled.
    pub fn recordPreparation(self: *ProbeField, command: vk.CommandBuffer, share: f32, cap: u32) SettleError!bool {
        var slices = try Slices.init(self.prepared_updates, self.grid.probeCount(), self.done, share, cap);
        if (self.preparation != .recording) return false;
        if (slices.cursor == slices.end) return false;
        recordBarrier(self.context, command, .{ .compute_shader_bit = true }, .{ .shader_storage_read_bit = true, .shader_storage_write_bit = true });
        while (slices.next()) |slice| {
            var push = self.preparation_push;
            push.first_probe = slice.first_probe;
            push.probe_count = slice.count;
            // One rotation per update, whichever frames its slices fall in.
            if (slice.first_probe == 0) self.rotation +%= 1;
            push.rotation = rotationFor(self.rotation -% 1);
            self.recordUpdate(command, self.roles.pair(slice.update), 1, &push);
            self.done += slice.count;
            // The next update reads every probe this one wrote.
            if (slice.first_probe + slice.count == self.grid.probeCount()) {
                recordBarrier(self.context, command, .{ .compute_shader_bit = true }, .{ .shader_storage_write_bit = true });
            }
        }
        if (self.done != @as(u64, self.prepared_updates) * self.grid.probeCount()) return false;
        self.preparation = .submitted;
        return true;
    }

    pub fn complete(self: *ProbeField) void {
        if (self.preparation == .submitted) self.preparation = .ready;
    }

    // The caller has waited for every frame reading preparation_lights.
    pub fn abandon(self: *ProbeField) void {
        self.preparation = .idle;
    }

    pub fn prepared(self: *const ProbeField) bool {
        return self.preparation == .ready;
    }

    // The prepared key becomes the newer and the newer the older. Its moments
    // are copied into the shown pair by the next `recordShown`.
    pub fn promote(self: *ProbeField) error{NotPrepared}!void {
        if (!self.prepared()) return error.NotPrepared;
        self.roles.promote(self.prepared_updates);
        self.preparation = .idle;
        self.shown_alone = false;
        self.moments_dirty = true;
    }

    // Writes the shown harmonics as the older key blended toward the newer by
    // `blend`, every frame before the main pass. All four lanes blend: the
    // fourth carries the backface share and the visibility harmonic, which are
    // linear in the rays like the radiance. Moments are not blended. The
    // geometry is static, so two keys' moments differ only by ray noise, and the
    // newer key's are copied once when it becomes the newer.
    pub fn recordShown(self: *ProbeField, command: vk.CommandBuffer, blend: f32) SettleError!void {
        if (!std.math.isFinite(blend) or blend < 0 or blend > 1) return error.InvalidProgress;
        const device = self.context.device;
        // Vulkan specification, Pipeline Barriers (vkCmdPipelineBarrier2): a memory
        // dependency on this queue also covers earlier submissions' reads.
        const before = [_]vk.MemoryBarrier2{.{
            .src_stage_mask = .{ .fragment_shader_bit = true, .compute_shader_bit = true, .copy_bit = true },
            .src_access_mask = .{ .shader_storage_read_bit = true, .shader_storage_write_bit = true, .transfer_write_bit = true },
            .dst_stage_mask = .{ .compute_shader_bit = true, .copy_bit = true },
            .dst_access_mask = .{ .shader_storage_read_bit = true, .shader_storage_write_bit = true, .transfer_read_bit = true, .transfer_write_bit = true },
        }};
        device.cmdPipelineBarrier2(command, &.{ .memory_barrier_count = before.len, .p_memory_barriers = &before });
        const older = if (self.shown_alone) self.roles.newer else self.roles.older;
        device.cmdBindPipeline(command, .compute, self.blend_pipeline);
        device.cmdBindDescriptorSets(command, .compute, self.layout, 2, &.{self.blend_sets.set(@as(usize, older) * 4 + self.roles.newer)}, &.{});
        // The blend shares the update's layout and push block; its factor rides
        // in `hysteresis`, which `blendMain` reads as the share of the newer.
        var push = std.mem.zeroes(PushConstants);
        push.probe_count = self.grid.probeCount();
        push.hysteresis = blend;
        device.cmdPushConstants(command, self.layout, push_constant_range.stage_flags, 0, @sizeOf(PushConstants), @ptrCast(&push));
        device.cmdDispatch(command, @divCeil(push.probe_count * sh_count, 64), 1, 1);
        if (self.moments_dirty) {
            device.cmdCopyBuffer(command, self.moments[self.roles.newer].handle, self.shown_moments.handle, &.{.{ .src_offset = 0, .dst_offset = 0, .size = @as(u64, self.grid.probeCount()) * moment_texels * 8 }});
            self.moments_dirty = false;
        }
        const after = [_]vk.MemoryBarrier2{.{
            .src_stage_mask = .{ .compute_shader_bit = true, .copy_bit = true },
            .src_access_mask = .{ .shader_storage_write_bit = true, .transfer_write_bit = true },
            .dst_stage_mask = .{ .fragment_shader_bit = true },
            .dst_access_mask = .{ .shader_storage_read_bit = true },
        }};
        device.cmdPipelineBarrier2(command, &.{ .memory_barrier_count = after.len, .p_memory_barriers = &after });
    }

    // Every probe, with the rotation left for the caller to set.
    fn lightingPush(self: *const ProbeField, lighting: Lighting, hysteresis: f32) PushConstants {
        return .{
            .grid = self.grid,
            .sky = lighting.sky,
            .ground = lighting.ground,
            .light_count = @intCast(lighting.lights.len),
            .hysteresis = hysteresis,
            .rotation = undefined,
            .first_probe = 0,
            .probe_count = self.grid.probeCount(),
            .max_distance = lighting.max_distance,
            .max_ray_radiance = lighting.max_ray_radiance,
        };
    }

    fn recordUpdate(self: *ProbeField, command: vk.CommandBuffer, pair_value: Roles.Pair, light_set: usize, push: *const PushConstants) void {
        const device = self.context.device;
        device.cmdBindPipeline(command, .compute, self.pipeline);
        device.cmdBindDescriptorSets(command, .compute, self.layout, 0, &.{ self.sets.set(Roles.setIndex(pair_value)), self.light_sets.set(light_set) }, &.{});
        device.cmdPushConstants(command, self.layout, push_constant_range.stage_flags, 0, @sizeOf(PushConstants), @ptrCast(push));
        device.cmdDispatch(command, push.probe_count, 1, 1);
    }

    // What the main pass reads: the shown pair.
    pub fn shBuffer(self: *const ProbeField) *const Buffer {
        return &self.shown_sh;
    }

    pub fn momentBuffer(self: *const ProbeField) *const Buffer {
        return &self.shown_moments;
    }
};

// How much of the field survives settle update `iteration`: k / (k + 1), which
// makes the first updates a plain average of every ray so far, capped at
// `limit`, past which each update keeps a fixed share. The cap is what lets the
// dark first bounces wash out: an average over every update would keep them, at
// one part in the update count, while the light they lacked arrives.
pub fn settleHysteresis(iteration: u32, limit: f32) f32 {
    const k: f32 = @floatFromInt(iteration);
    return @min(k / (k + 1), limit);
}

// Writes of `stage` and `access` before compute reads and writes of the field.
fn recordBarrier(
    context: *const Context,
    command: vk.CommandBuffer,
    stage: vk.PipelineStageFlags2,
    access: vk.AccessFlags2,
) void {
    const barriers = [_]vk.MemoryBarrier2{.{
        .src_stage_mask = stage,
        .src_access_mask = access,
        .dst_stage_mask = .{ .compute_shader_bit = true },
        .dst_access_mask = .{ .shader_storage_read_bit = true, .shader_storage_write_bit = true },
    }};
    context.device.cmdPipelineBarrier2(command, &.{ .memory_barrier_count = barriers.len, .p_memory_barriers = &barriers });
}

comptime {
    // The shader's group size and the rays an update counts on.
    std.debug.assert(rays_per_probe == moment_texels);
}
