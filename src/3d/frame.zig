// The 3D frame whole: the resources every pass shares and the passes, in the
// order a frame records them.
//
//   update        the slot's camera, instances, joints and light
//   recordShadow  the map, when the caller's staleness policy asks for a bake,
//                 or recordShadowMoving when only the moving casters moved
//   recordOverhead  the overhead map, likewise (recordOverheadMoving)
//   recordMain    opaque, then the sky at the far plane, then what blends;
//                 the application's draws; endMain
//   recordFog     the fog volumes' light and transmittance over the depth
//   beginGlaze    the application's translucent draws over the picture,
//                 which read the fog; endGlaze
//   beginOutput   the swapchain image opened; the output drawn
//   endOutput     after the caller's UI, closed for presentation
//
// What the frame does not decide: when the shadow or the overhead map is
// stale, the light's colours, the exposure. Those are the caller's, from the scene and the clock.

const std = @import("std");
const vk = @import("vulkan");
const Context = @import("../device/context.zig").Context;
const descriptors = @import("../binding/descriptors.zig");
const memory = @import("../memory/allocator.zig");
const resources = @import("../store/resources.zig");
const material_storage = @import("../binding/materials.zig");
const renderer = @import("../renderer.zig");
const res = @import("lenore-resources");
const frame_set = @import("frame_set.zig");
const materials = @import("materials.zig");
const opaque_pass = @import("opaque.zig");
const fog_pass = @import("fog.zig");
const glaze_pass = @import("glaze.zig");
const output_pass = @import("output.zig");
const shadow = @import("shadow.zig");
const sky_pass = @import("sky.zig");
const targets = @import("targets.zig");
const transparent_pass = @import("transparent.zig");

const Allocator = std.mem.Allocator;

pub const Shaders = struct {
    surfaces: opaque_pass.Shader,
    shadow: shadow.Shader,
    sky: sky_pass.Shader,
    output: output_pass.Shader,
    fog: fog_pass.Shader,
};

pub const Config = struct {
    // Frame slots: one ring region per slot.
    frames: usize,
    capacity: frame_set.Capacity,
    material_capacity: u32,
    render_extent: vk.Extent2D,
    present_format: vk.Format,
    // How the output pass samples the colour target.
    output_sampler: vk.Sampler,
    shaders: Shaders,
};

pub const InitError = targets.CreateError || frame_set.InitError || materials.InitError ||
    shadow.InitError || opaque_pass.InitError || sky_pass.Sky.InitError || output_pass.Output.InitError ||
    fog_pass.Fog.InitError || descriptors.InitError;

pub const Frame = struct {
    context: *const Context,
    allocator: Allocator,
    targets: targets.Targets,
    frame_set: frame_set.FrameSet,
    materials: materials.Materials,
    shadow: shadow.ShadowMap,
    // The casters seen from straight above. Nothing in the frame reads it;
    // it is there for the application's own passes, which find its view in
    // the light block.
    overhead: shadow.ShadowMap,
    surfaces: opaque_pass.Opaque,
    transparent: transparent_pass.Transparent,
    sky: sky_pass.Sky,
    fog: fog_pass.Fog,
    glaze: glaze_pass.Glaze,
    output: output_pass.Output,

    // Fills `self` in place: the passes keep pointers into the frame set and
    // the targets, so the frame cannot move once made.
    pub fn init(self: *Frame, context: *const Context, memory_allocator: *memory.MemoryAllocator, allocator: Allocator, config: Config) InitError!void {
        self.context = context;
        self.allocator = allocator;
        self.targets = try .init(context, memory_allocator, config.render_extent);
        errdefer self.targets.deinit();
        self.frame_set = try .init(context, memory_allocator, allocator, config.frames, config.capacity);
        errdefer self.frame_set.deinit(context, allocator);
        self.materials = try .init(context, allocator, config.material_capacity);
        errdefer self.materials.deinit(context);
        self.shadow = try .init(context, memory_allocator, allocator, config.shaders.shadow, .{
            .frame = self.frame_set.layout(),
            .material_array = self.materials.arrayLayout(),
            .material_textures = self.materials.textureLayout(),
        }, shadow.map_size);
        errdefer self.shadow.deinit();
        self.overhead = try .init(context, memory_allocator, allocator, config.shaders.shadow, .{
            .frame = self.frame_set.layout(),
            .material_array = self.materials.arrayLayout(),
            .material_textures = self.materials.textureLayout(),
        }, shadow.overhead_map_size);
        errdefer self.overhead.deinit();
        const main_formats = self.targets.mainFormats();
        self.surfaces = try .init(context, config.shaders.surfaces, .{
            .frame = self.frame_set.layout(),
            .material_array = self.materials.arrayLayout(),
            .material_textures = self.materials.textureLayout(),
            .shadow = self.shadow.setLayout(),
        }, main_formats);
        errdefer self.surfaces.deinit();
        self.transparent = try .init(context, config.shaders.surfaces, &self.surfaces, main_formats);
        errdefer self.transparent.deinit();
        self.sky = try .init(context, allocator, &self.frame_set, &self.targets, config.shaders.sky);
        errdefer self.sky.deinit(allocator);
        self.fog = try .init(context, allocator, &self.frame_set, &self.shadow, &self.overhead, &self.targets, config.shaders.fog);
        errdefer self.fog.deinit(allocator);
        self.glaze = try .init(context, allocator, &self.targets, config.output_sampler);
        errdefer self.glaze.deinit(allocator);
        self.output = try .init(context, allocator, &self.targets, config.output_sampler, config.present_format, config.shaders.output);
    }

    pub fn deinit(self: *Frame) void {
        self.output.deinit(self.allocator);
        self.glaze.deinit(self.allocator);
        self.fog.deinit(self.allocator);
        self.sky.deinit(self.allocator);
        self.transparent.deinit();
        self.surfaces.deinit();
        self.overhead.deinit();
        self.shadow.deinit();
        self.materials.deinit(self.context);
        self.frame_set.deinit(self.context, self.allocator);
        self.targets.deinit();
        self.* = undefined;
    }

    // New targets at the render extent. The caller drains the device first.
    pub fn resize(self: *Frame, memory_allocator: *memory.MemoryAllocator, render_extent: vk.Extent2D) targets.CreateError!void {
        try self.targets.resize(self.context, memory_allocator, render_extent);
        self.fog.rebind(&self.targets);
        self.glaze.rebind(&self.targets);
        self.output.rebind(&self.targets);
    }

    pub fn setMaterialBuffer(self: *Frame, storage: *const material_storage.MaterialStorage) void {
        self.materials.setBuffer(self.context, storage);
    }

    pub fn setMaterialTextures(
        self: *Frame,
        index: u32,
        textures: *const resources.TextureSet,
        alpha: res.MaterialInfo.Rendering.AlphaMode,
    ) materials.MaterialError!void {
        try self.materials.setTextures(self.context, index, textures, alpha);
    }

    pub fn clearMaterials(self: *Frame) void {
        self.materials.clear();
    }

    // Slot `frame`'s rings, after its fence.
    pub fn update(self: *Frame, frame: usize, contents: frame_set.Contents) frame_set.UpdateError!void {
        try self.frame_set.update(frame, contents);
    }

    pub fn recordShadow(self: *Frame, command_buffer: vk.CommandBuffer, frame: usize, batches: []const renderer.RecordBatch, bake: shadow.Bake) void {
        self.shadow.record(command_buffer, &self.frame_set, frame, &self.materials, batches, bake);
    }

    // The moving casters among `batches` over the still ones the last
    // `recordShadow` drew, through its view: for a frame where only they
    // moved.
    pub fn recordShadowMoving(self: *Frame, command_buffer: vk.CommandBuffer, frame: usize, batches: []const renderer.RecordBatch) void {
        self.shadow.recordMoving(command_buffer, &self.frame_set, frame, &self.materials, batches);
    }

    // Whether a bake has been recorded: until then the light's `toward.w`
    // must be zero, or a surface would compare against an uncleared map.
    pub fn shadowReady(self: *const Frame) bool {
        return self.shadow.still_bake != null;
    }

    // `bake.view_projection` looks straight down over the casters.
    pub fn recordOverhead(self: *Frame, command_buffer: vk.CommandBuffer, frame: usize, batches: []const renderer.RecordBatch, bake: shadow.Bake) void {
        self.overhead.record(command_buffer, &self.frame_set, frame, &self.materials, batches, bake);
    }

    // As `recordShadowMoving`, for the overhead map.
    pub fn recordOverheadMoving(self: *Frame, command_buffer: vk.CommandBuffer, frame: usize, batches: []const renderer.RecordBatch) void {
        self.overhead.recordMoving(command_buffer, &self.frame_set, frame, &self.materials, batches);
    }

    // As `shadowReady`, for the light's `overhead.w`.
    pub fn overheadReady(self: *const Frame) bool {
        return self.overhead.still_bake != null;
    }

    // `batches` in the world's order: solid and masked are drawn where they
    // stand, blended ones in the order given. The rendering stays open after
    // this for the application's own draws, which `endMain` closes; their
    // pipelines declare `Targets.mainFormats`.
    pub fn recordMain(self: *Frame, command_buffer: vk.CommandBuffer, frame: usize, batches: []const renderer.RecordBatch) void {
        self.surfaces.begin(command_buffer, &self.targets);
        self.surfaces.record(command_buffer, &self.frame_set, frame, &self.materials, &self.shadow, batches);
        self.sky.record(command_buffer, &self.frame_set, frame);
        self.transparent.record(command_buffer, &self.frame_set, frame, &self.materials, &self.shadow, batches);
    }

    pub fn endMain(self: *Frame, command_buffer: vk.CommandBuffer) void {
        self.surfaces.end(command_buffer, &self.targets);
    }

    // After `endMain`, which leaves depth sampled; before `beginGlaze`, whose
    // draws read the fog.
    pub fn recordFog(self: *const Frame, command_buffer: vk.CommandBuffer, frame: usize, constants: fog_pass.PushConstants) void {
        self.fog.record(command_buffer, &self.frame_set, frame, &self.shadow, &self.overhead, &self.targets, constants);
    }

    // After `recordFog`; the application's glaze draws follow, which
    // `endGlaze` closes. Every frame, with draws or none: the output reads
    // the glaze whether or not anything was laid down.
    pub fn beginGlaze(self: *const Frame, command_buffer: vk.CommandBuffer) void {
        self.glaze.begin(command_buffer, &self.targets);
    }

    pub fn endGlaze(self: *const Frame, command_buffer: vk.CommandBuffer) void {
        self.glaze.end(command_buffer, &self.targets);
    }

    // Under enlargement the texels are resolved at the render extent first,
    // outside the swapchain's rendering, and the enlarging draw reads them.
    pub fn beginOutput(self: *const Frame, command_buffer: vk.CommandBuffer, target: output_pass.Output.Target, constants: output_pass.Output.PushConstants) void {
        if (constants.pixel[0] > 0) self.output.resolve(command_buffer, &self.targets, constants);
        self.output.begin(command_buffer, target);
        self.output.record(command_buffer, constants);
    }

    pub fn endOutput(self: *const Frame, command_buffer: vk.CommandBuffer, target: output_pass.Output.Target) void {
        self.output.end(command_buffer, target);
    }

    pub fn colourTarget(self: *const Frame) *const targets.Targets {
        return &self.targets;
    }
};
