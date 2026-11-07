const std = @import("std");
const vk = @import("vulkan");
const attachment = @import("attachment.zig");
const Context = @import("../device/context.zig").Context;
const descriptors = @import("../binding/descriptors.zig");
const image = @import("../object/image.zig");
const memory = @import("../memory/allocator.zig");
const pass = @import("scene.zig");
const pipeline = @import("../binding/pipeline.zig");
const res = @import("lenore-resources");
const uniforms = @import("../binding/uniforms.zig");

const Allocator = std.mem.Allocator;
const AlphaMode = res.MaterialInfo.Rendering.AlphaMode;

// The shadow maps: the sun's, one depth image the casters are rasterized into
// through the fit's orthographic matrix; the local lights', one 2D array of
// depth layers rasterized a layer at a time through each layer's perspective
// matrix; and the comparison sampler the main pass reads both back through.
//
// What is here and what is not. This owns the two images, the per-layer views
// the local bake renders into, the sampler, the descriptor set the main pass
// reads them from, and the four pipelines a caster is drawn with, which serve
// both maps: the matrix is pushed per bake rather than built into a pipeline. It does not own the loop that walks the casters: that reads the same
// batch list the main pass draws from, and splitting the two loops across two
// files would put one list's ordering rules in two places. The relationship is
// `scene.zig`'s to `renderer.zig` and not `morph.zig`'s, which has a registration
// list of its own to walk.
//
// The maps are a whole scene's, not a frame's. One image of each serves every
// frame in flight, so a bake is ordered against the previous frame's sampling
// by the barriers below, exactly as the main pass orders its shared
// attachments.

// The maps' own descriptor set, which is set 3 and not part of the scene set.
//
// The reason is the bake. Its pipeline layout has to name sets 0 to 2 to reach
// the frame rings and the caster's base colour, so any set in that range is
// bound while a map is being written into. Keeping the maps out of them means
// an image is never both an attachment and a bound descriptor, rather than
// relying on a shader not to declare what it must not read.
pub const bindings = [_]descriptors.Binding{
    .{ .slot = 0, .name = "sun_map", .kind = .combined_image_sampler, .stages = .{ .fragment_bit = true } },
    .{ .slot = 1, .name = "local_maps", .kind = .combined_image_sampler, .stages = .{ .fragment_bit = true } },
    // The same array through a sampler that returns depths rather than test
    // results, for the soft shadow's search for what stands between a point
    // and the light: a comparison sampler can say whether something does, not
    // how far away it is.
    .{ .slot = 2, .name = "local_depths", .kind = .combined_image_sampler, .stages = .{ .fragment_bit = true } },
    // The sun's map read the same way, for the same search.
    .{ .slot = 3, .name = "sun_depths", .kind = .combined_image_sampler, .stages = .{ .fragment_bit = true } },
    // The coarse cascades' maps, both ways.
    .{ .slot = 4, .name = "sun_coarse_map", .kind = .combined_image_sampler, .stages = .{ .fragment_bit = true } },
    .{ .slot = 5, .name = "sun_coarse_depths", .kind = .combined_image_sampler, .stages = .{ .fragment_bit = true } },
    // Each sun layer's least and greatest depth over blocks of `bound_block`
    // texels, which settle a blocker search whose answer is all or nothing
    // (`shadow_bounds.slang`), for each image.
    .{ .slot = 6, .name = "sun_bounds", .kind = .combined_image_sampler, .stages = .{ .fragment_bit = true } },
    .{ .slot = 7, .name = "sun_coarse_bounds", .kind = .combined_image_sampler, .stages = .{ .fragment_bit = true } },
};

// The side of the block one bound covers, in texels of the sun's maps. Wider
// than the 51 texels the widest search reads, so any search lies over at most
// two blocks along each axis. Both sun maps must be multiples of it.
pub const bound_block: u32 = 64;
// Each of the two steps that make the bounds reduces blocks of this side.
const bound_step: u32 = 8;
const bounds_format: vk.Format = .r32g32_sfloat;

// The bounds steps' own set: what a step reads, a sun layer's depth through a
// per-layer view or the first step's image.
const bounds_bindings = [_]descriptors.Binding{
    .{ .slot = 0, .name = "source", .kind = .combined_image_sampler, .stages = .{ .fragment_bit = true } },
};
const BoundsSets = descriptors.Sets(&bounds_bindings);

pub const Sets = descriptors.Sets(&bindings);

// The sun's maps hold each cascade's bake before last beside the last, so the
// lookup can fade from one to the other. The near cascade has the fine image
// to itself; the three coarser ones take two layers each of the coarse one,
// which is a quarter of the fine one's area per layer.
pub const sun_layers = 2;
pub const sun_coarse_layers = 6;

// Which of the two sun images a bake writes.
pub const SunImage = enum { fine, coarse };

// What a masked caster needs to run the cutoff test.
//
// Pushed rather than read out of the material array. Two floats against binding
// that array into the bake and carrying a material index through as a varying,
// and it leaves the bake independent of that array's layout.
pub const Mask = extern struct {
    alpha_cutoff: f32,
    factor_alpha: f32,
};

// The bake's push block: the matrix the vertex stage rasterizes through, then
// the mask the fragment stage tests. The bake's shader is created against this
// block and the record path fills it in two parts, the matrix once per map or
// layer and the mask once per masked material.
//
// The matrix is pushed rather than read from the sun's uniform block so that
// one set of pipelines draws into the sun map and into every local layer, each
// through its own projection.
//
// The matrix is aligned to 16 as the shader lays a matrix out, which rounds the
// block to 80 bytes: Slang reports that size for it, and the range covers it.
pub const PushConstants = extern struct {
    view_projection: uniforms.Mat4 align(16),
    mask: Mask,
};

pub const view_offset: u32 = @offsetOf(PushConstants, "view_projection");
pub const mask_offset: u32 = @offsetOf(PushConstants, "mask");

// One range over both stages rather than one per stage. Vulkan specification,
// VkPipelineLayoutCreateInfo and the shader interface: each stage's whole
// push block has to lie in a range for that stage, and Slang declares one
// block for both entry points. A single range also lets each of the two
// partial updates name the same stages, which vkCmdPushConstants requires of
// every range its bytes overlap.
pub const push_constant_range: vk.PushConstantRange = .{
    .stage_flags = .{ .vertex_bit = true, .fragment_bit = true },
    .offset = 0,
    .size = @sizeOf(PushConstants),
};

// Which of the four pipelines a caster is drawn with. Both axes change what the
// device does: the vertex input and entry point follow the mesh's streams, and
// the presence of a fragment stage follows the material's alpha mode.
pub const Variant = struct {
    skinned: bool,
    masked: bool,
};

const variant_count = 4;

pub fn pipelineIndex(variant: Variant) usize {
    return @as(usize, @intFromBool(variant.skinned)) * 2 + @intFromBool(variant.masked);
}

// Whether a material's primitives are baked at all, and if so whether they are
// tested per fragment.
//
// BLEND does not cast. A surface that is partly transparent has no one depth to
// record, and the map holds exactly one value per texel, so the choice is
// between a full shadow and none. glTF 2.0 section 3.9.4 makes BLEND the mode
// for glass and foliage cards drawn as sheets, and a full shadow is the more
// wrong of the two.
//
// MASK casts through the fragment stage. Drawn solid it would cast the shadow of
// the quad a cutout is printed on rather than of the shape the cutout shows,
// which is the whole of what the mode exists to express.
pub fn casterVariant(alpha: AlphaMode, skinned: bool) ?Variant {
    return switch (alpha) {
        .blend => null,
        .mask => .{ .skinned = skinned, .masked = true },
        .@"opaque" => .{ .skinned = skinned, .masked = false },
    };
}

// The attributes a caster's vertex stage reads, and no others: position and UV
// at locations 0 and 1, joints and weights at 4 and 5 when skinned. The normal
// and the tangent share binding 0 with them and stay undeclared, because a depth
// map records where a surface is and nothing about how it faces.
pub fn vertexInput(skinned: bool) pipeline.VertexInput {
    return pipeline.vertexInput(.{ .skinned = skinned }).reading(&.{ 0, 1, 4, 5 });
}

// The slope-scaled depth bias the casters are rasterized with.
//
// Two, and derived rather than tuned. Vulkan scales this factor by the polygon's
// maximum depth slope, which is its depth change across one texel along the
// steeper axis (see `pipeline.DepthBias` for the section). The comparison is a
// 2x2 footprint, so the texel a fragment is tested against lies up to one texel
// away along each axis, and the depth error such a displacement can produce is
// the sum over the two axes: twice the maximum slope.
//
// The constant factor stays zero, and that is not the same decision. Its unit on
// a floating-point depth attachment is defined per primitive from the exponent
// range that primitive spans, so a value tuned against one caster is a different
// offset on the next. The constant half of the defence is carried instead by the
// normal offset, which `SunShadowSettings.normalOffsetWorld` derives from the
// map's own texel size and which the lookup applies.
const slope_bias: f32 = 2;

// Set per bake rather than in the pipeline, because the sun and the local maps
// need different clamps. At a low sun, faces nearly parallel to its rays get a
// slope offset large enough to detach the shadow from its caster's base, so the
// sun caps the offset in world units; the local maps keep it unclamped, since
// their perspective depth has no single world-unit scale to cap it by.
pub const depth_direction: pipeline.DepthDirection = .forward;
pub const depth_bias: pipeline.DepthBias = .dynamic;

// No culling, for the corpus rather than for a preference. A glTF scene is full
// of open single-sided surfaces, cloth and leaves and shells modelled without a
// back, and culling a face class punches a hole in the shadow of every one of
// them. The pipelines are created with fixed culling, so the bake cannot inherit
// a dynamic cull mode the main pass left behind either.
const culling: pipeline.Culling = .{ .fixed = .{} };

// What a bake shader has to supply for this pass to be built from it.
//
// Three entry points against four pipelines, because the two axes are not
// symmetric. The vertex stage varies over the mesh's skinning and the fragment
// stage exists only for the masked half, so an opaque caster is built with no
// fragment stage at all rather than with one that discards nothing.
//
// The two vertex names are separate fields rather than an array over the
// skinning axis. The bake's `pipelineIndex` runs over both axes at once, so an
// array here would be indexed differently from the pipelines it feeds and would
// invite the two to be confused; the scene's four variants are the case where
// one index really does serve both.
pub const Shader = struct {
    spirv: []const u32,
    vertex_entry: [*:0]const u8,
    skinned_vertex_entry: [*:0]const u8,
    masked_fragment_entry: [*:0]const u8,
    // `shadow_bounds.slang`, a module of its own: the first step from depth,
    // the second from the first's bounds.
    bounds_spirv: []const u32,
    bounds_vertex_entry: [*:0]const u8,
    depth_bounds_fragment_entry: [*:0]const u8,
    bounds_fragment_entry: [*:0]const u8,
};

pub const InitError = error{
    // A requested map does not fit the device's two-dimensional image limit,
    // or has no extent at all.
    MapSizeUnsupported,

    // More local layers than the light block carries matrices for
    // (`uniforms.max_shadow_layers`): the ones past it could be baked and
    // never read.
    LocalLayersUnsupported,
} || attachment.FormatError || image.InitError || image.LayerViewError ||
    descriptors.InitError || pipeline.CreateError || Allocator.Error;

// The local lights' array: the extent of each layer, and how many layers.
//
// Zero layers is a scene with no local shadows. The image is still created
// with one, because the set's binding has to name a view for its descriptor to
// be valid, and the lookup never reads it: no light is given a layer.
pub const LocalMaps = struct {
    map_size: u32,
    layers: u32,
};

// The three set layouts the bake's pipeline layout names, in set order. Set 1 is
// named and never bound: a bake shader declares nothing out of it, and it is
// there so that the material's texture set keeps index 2 and the binding stays
// valid across the two pipeline layouts.
pub const Layouts = struct {
    frame: vk.DescriptorSetLayout,
    scene: vk.DescriptorSetLayout,
    material: vk.DescriptorSetLayout,
};

pub const ShadowPass = struct {
    context: *const Context,
    // The one the descriptor sets and the layer views were allocated from,
    // kept so that `deinit` returns them to it rather than to whichever
    // allocator is in reach.
    allocator: Allocator,
    // The sun's near map, two layers: the one baked last and the one before
    // it, which the lookup fades between (`sun_layers`).
    map: image.Image,
    // One per layer of `map`, for rendering into it.
    sun_views: [sun_layers]vk.ImageView,
    // The coarser cascades' maps, two layers each.
    coarse: image.Image,
    coarse_views: [sun_coarse_layers]vk.ImageView,
    local: image.Image,
    // One per layer of `local`, for rendering into it a layer at a time.
    // `local.view` spans them all and is what the descriptor names.
    local_views: []vk.ImageView,
    // What was asked for, which is zero when `local` holds its one unread
    // layer.
    local_layers: u32,
    sampler: vk.Sampler,
    depth_sampler: vk.Sampler,
    module: vk.ShaderModule,
    layout: vk.PipelineLayout,
    pipelines: [variant_count]vk.Pipeline,
    sets: Sets,

    // The sun layers' bounds, one image per sun image with a layer for each of
    // its layers, rewritten by `end` after every bake.
    bounds: image.Image,
    bounds_views: [sun_layers]vk.ImageView,
    coarse_bounds: image.Image,
    coarse_bounds_views: [sun_coarse_layers]vk.ImageView,
    // The first step's result, an eighth of each sun image's side, reused by
    // every bake of that image.
    step: image.Image,
    coarse_step: image.Image,
    bounds_module: vk.ShaderModule,
    bounds_layout: vk.PipelineLayout,
    depth_bounds_pipeline: vk.Pipeline,
    bounds_pipeline: vk.Pipeline,
    // The fine image's layers first, then the coarse one's, then the two
    // step images.
    bounds_sets: BoundsSets,

    pub fn init(
        context: *const Context,
        memory_allocator: *memory.MemoryAllocator,
        allocator: Allocator,
        map_size: u32,
        coarse_size: u32,
        local_maps: LocalMaps,
        layouts: Layouts,
        shader: Shader,
    ) InitError!ShadowPass {
        const limit = context.properties.limits.max_image_dimension_2d;
        if (map_size == 0 or map_size > limit) return error.MapSizeUnsupported;
        if (coarse_size == 0 or coarse_size > limit) return error.MapSizeUnsupported;
        if (map_size % bound_block != 0 or coarse_size % bound_block != 0) return error.MapSizeUnsupported;
        if (local_maps.map_size == 0 or local_maps.map_size > limit) return error.MapSizeUnsupported;
        if (local_maps.layers > uniforms.max_shadow_layers) return error.LocalLayersUnsupported;

        const format = try attachment.depthFormat(context);

        var map = try image.Image.init(context, memory_allocator, .{
            .width = map_size,
            .height = map_size,
            .format = format,
            .usage = attachment.depth_usage,
            .kind = .depth,
            .shape = .{ .array_2d = sun_layers },
        });
        errdefer map.deinit();
        var sun_views: [sun_layers]vk.ImageView = undefined;
        var sun_views_created: usize = 0;
        errdefer for (sun_views[0..sun_views_created]) |view| context.device.destroyImageView(view, null);
        for (&sun_views, 0..) |*view, layer| {
            view.* = try map.createLayerView(@intCast(layer));
            sun_views_created += 1;
        }

        var coarse = try image.Image.init(context, memory_allocator, .{
            .width = coarse_size,
            .height = coarse_size,
            .format = format,
            .usage = attachment.depth_usage,
            .kind = .depth,
            .shape = .{ .array_2d = sun_coarse_layers },
        });
        errdefer coarse.deinit();
        var coarse_views: [sun_coarse_layers]vk.ImageView = undefined;
        var coarse_views_created: usize = 0;
        errdefer for (coarse_views[0..coarse_views_created]) |view| context.device.destroyImageView(view, null);
        for (&coarse_views, 0..) |*view, layer| {
            view.* = try coarse.createLayerView(@intCast(layer));
            coarse_views_created += 1;
        }

        var local = try image.Image.init(context, memory_allocator, .{
            .width = local_maps.map_size,
            .height = local_maps.map_size,
            .format = format,
            .usage = attachment.depth_usage,
            .kind = .depth,
            .shape = .{ .array_2d = @max(local_maps.layers, 1) },
        });
        errdefer local.deinit();

        const local_views = try allocator.alloc(vk.ImageView, local_maps.layers);
        errdefer allocator.free(local_views);
        var views_created: usize = 0;
        errdefer for (local_views[0..views_created]) |view| context.device.destroyImageView(view, null);
        for (local_views, 0..) |*view, layer| {
            view.* = try local.createLayerView(@intCast(layer));
            views_created += 1;
        }

        const sampler = try createSampler(context, format);
        errdefer context.device.destroySampler(sampler, null);
        const depth_sampler = try createDepthSampler(context);
        errdefer context.device.destroySampler(depth_sampler, null);

        const module = try pipeline.createModule(context, shader.spirv);
        errdefer context.device.destroyShaderModule(module, null);

        var sets = try Sets.init(context, allocator, 1);
        errdefer sets.deinit(context, allocator);

        const layout = try pipeline.createLayout(context, .{
            .descriptor_sets = &.{ layouts.frame, layouts.scene, layouts.material },
            .push_constants = &.{push_constant_range},
        });
        errdefer context.device.destroyPipelineLayout(layout, null);

        var pipelines: [variant_count]vk.Pipeline = undefined;
        var created: usize = 0;
        errdefer for (pipelines[0..created]) |built| context.device.destroyPipeline(built, null);

        for ([_]bool{ false, true }) |skinned| {
            for ([_]bool{ false, true }) |masked| {
                // The rollback above walks the built prefix, so the loop has to
                // fill the array in index order.
                std.debug.assert(pipelineIndex(.{ .skinned = skinned, .masked = masked }) == created);
                pipelines[created] = try pipeline.create(context, .{
                    // Solid: the bake tests depth and adds to it, which is what
                    // makes the map the nearest caster rather than the last one
                    // drawn.
                    .mode = .solid,
                    .depth_direction = depth_direction,
                    .vertex_input = vertexInput(skinned),
                    .culling = culling,
                    .formats = .{ .depth = format },
                    .layout = layout,
                    .depth_bias = depth_bias,
                    .stages = .{
                        .vertex = .{
                            .module = module,
                            .entry_point = if (skinned)
                                shader.skinned_vertex_entry
                            else
                                shader.vertex_entry,
                        },
                        // An opaque caster has no fragment stage at all, so
                        // nothing stands between the rasterizer and the depth
                        // write.
                        .fragment = if (masked) .{
                            .module = module,
                            .entry_point = shader.masked_fragment_entry,
                        } else null,
                    },
                });
                created += 1;
            }
        }

        var bounds = try boundsImage(context, memory_allocator, map_size, sun_layers);
        errdefer bounds.deinit();
        var bounds_views: [sun_layers]vk.ImageView = undefined;
        var bounds_views_created: usize = 0;
        errdefer for (bounds_views[0..bounds_views_created]) |view| context.device.destroyImageView(view, null);
        for (&bounds_views, 0..) |*view, layer| {
            view.* = try bounds.createLayerView(@intCast(layer));
            bounds_views_created += 1;
        }
        var coarse_bounds = try boundsImage(context, memory_allocator, coarse_size, sun_coarse_layers);
        errdefer coarse_bounds.deinit();
        var coarse_bounds_views: [sun_coarse_layers]vk.ImageView = undefined;
        var coarse_bounds_views_created: usize = 0;
        errdefer for (coarse_bounds_views[0..coarse_bounds_views_created]) |view| context.device.destroyImageView(view, null);
        for (&coarse_bounds_views, 0..) |*view, layer| {
            view.* = try coarse_bounds.createLayerView(@intCast(layer));
            coarse_bounds_views_created += 1;
        }

        var step = try stepImage(context, memory_allocator, map_size);
        errdefer step.deinit();
        var coarse_step = try stepImage(context, memory_allocator, coarse_size);
        errdefer coarse_step.deinit();

        const bounds_module = try pipeline.createModule(context, shader.bounds_spirv);
        errdefer context.device.destroyShaderModule(bounds_module, null);
        var bounds_sets = try BoundsSets.init(context, allocator, sun_layers + sun_coarse_layers + 2);
        errdefer bounds_sets.deinit(context, allocator);
        const bounds_layout = try pipeline.createLayout(context, .{
            .descriptor_sets = &.{bounds_sets.layout},
            .push_constants = &.{},
        });
        errdefer context.device.destroyPipelineLayout(bounds_layout, null);
        const depth_bounds_pipeline = try pipeline.create(context, boundsConfig(bounds_layout, bounds_module, shader.bounds_vertex_entry, shader.depth_bounds_fragment_entry));
        errdefer context.device.destroyPipeline(depth_bounds_pipeline, null);
        const bounds_pipeline = try pipeline.create(context, boundsConfig(bounds_layout, bounds_module, shader.bounds_vertex_entry, shader.bounds_fragment_entry));
        errdefer context.device.destroyPipeline(bounds_pipeline, null);

        var self: ShadowPass = .{
            .context = context,
            .allocator = allocator,
            .map = map,
            .sun_views = sun_views,
            .coarse = coarse,
            .coarse_views = coarse_views,
            .local = local,
            .local_views = local_views,
            .local_layers = local_maps.layers,
            .sampler = sampler,
            .depth_sampler = depth_sampler,
            .module = module,
            .layout = layout,
            .pipelines = pipelines,
            .sets = sets,
            .bounds = bounds,
            .bounds_views = bounds_views,
            .coarse_bounds = coarse_bounds,
            .coarse_bounds_views = coarse_bounds_views,
            .step = step,
            .coarse_step = coarse_step,
            .bounds_module = bounds_module,
            .bounds_layout = bounds_layout,
            .depth_bounds_pipeline = depth_bounds_pipeline,
            .bounds_pipeline = bounds_pipeline,
            .bounds_sets = bounds_sets,
        };
        self.write();
        self.writeBounds();
        return self;
    }

    // Vulkan specification, vkDestroyPipeline and the rest: every submission
    // naming any of these must have completed. The caller drains the device.
    pub fn deinit(self: *ShadowPass) void {
        const device = self.context.device;
        device.destroyPipeline(self.bounds_pipeline, null);
        device.destroyPipeline(self.depth_bounds_pipeline, null);
        device.destroyPipelineLayout(self.bounds_layout, null);
        self.bounds_sets.deinit(self.context, self.allocator);
        device.destroyShaderModule(self.bounds_module, null);
        self.coarse_step.deinit();
        self.step.deinit();
        for (self.coarse_bounds_views) |view| device.destroyImageView(view, null);
        self.coarse_bounds.deinit();
        for (self.bounds_views) |view| device.destroyImageView(view, null);
        self.bounds.deinit();
        for (self.pipelines) |built| device.destroyPipeline(built, null);
        device.destroyPipelineLayout(self.layout, null);
        self.sets.deinit(self.context, self.allocator);
        device.destroyShaderModule(self.module, null);
        device.destroySampler(self.depth_sampler, null);
        device.destroySampler(self.sampler, null);
        for (self.local_views) |view| device.destroyImageView(view, null);
        self.allocator.free(self.local_views);
        self.local.deinit();
        for (self.coarse_views) |view| device.destroyImageView(view, null);
        self.coarse.deinit();
        for (self.sun_views) |view| device.destroyImageView(view, null);
        self.map.deinit();
        self.* = undefined;
    }

    // Points the maps' own set at the images. Once, at init: neither image nor
    // the sampler is replaced for the life of the pass, so this is not on any
    // frame path. One sampler serves both: a sampler does not depend on the
    // type of the view it is used with.
    fn write(self: *const ShadowPass) void {
        const infos = [bindings.len]vk.DescriptorImageInfo{
            .{ .sampler = self.sampler, .image_view = self.map.view, .image_layout = pass.sampled_layout },
            .{ .sampler = self.sampler, .image_view = self.local.view, .image_layout = pass.sampled_layout },
            .{ .sampler = self.depth_sampler, .image_view = self.local.view, .image_layout = pass.sampled_layout },
            .{ .sampler = self.depth_sampler, .image_view = self.map.view, .image_layout = pass.sampled_layout },
            .{ .sampler = self.sampler, .image_view = self.coarse.view, .image_layout = pass.sampled_layout },
            .{ .sampler = self.depth_sampler, .image_view = self.coarse.view, .image_layout = pass.sampled_layout },
            .{ .sampler = self.depth_sampler, .image_view = self.bounds.view, .image_layout = pass.sampled_layout },
            .{ .sampler = self.depth_sampler, .image_view = self.coarse_bounds.view, .image_layout = pass.sampled_layout },
        };
        var writes: [bindings.len]vk.WriteDescriptorSet = undefined;
        for (&writes, bindings, &infos) |*write_, binding, *info| {
            write_.* = .{
                .dst_set = self.sets.set(0),
                .dst_binding = binding.slot,
                .dst_array_element = 0,
                .descriptor_count = 1,
                .descriptor_type = binding.kind,
                .p_image_info = @ptrCast(info),
                .p_buffer_info = &no_buffers,
                .p_texel_buffer_view = &no_texel_buffers,
            };
        }
        self.context.device.updateDescriptorSets(&writes, null);
    }

    // Points each bounds set at what its step reads: a sun layer's depth, or a
    // step image. Once, at init, as `write`.
    fn writeBounds(self: *const ShadowPass) void {
        const count = sun_layers + sun_coarse_layers + 2;
        var infos: [count]vk.DescriptorImageInfo = undefined;
        var writes: [count]vk.WriteDescriptorSet = undefined;
        for (&infos, &writes, 0..) |*info, *write_, index| {
            const view = if (index < sun_layers)
                self.sun_views[index]
            else if (index < sun_layers + sun_coarse_layers)
                self.coarse_views[index - sun_layers]
            else if (index == sun_layers + sun_coarse_layers)
                self.step.view
            else
                self.coarse_step.view;
            info.* = .{ .sampler = self.depth_sampler, .image_view = view, .image_layout = pass.sampled_layout };
            write_.* = .{
                .dst_set = self.bounds_sets.set(@intCast(index)),
                .dst_binding = bounds_bindings[0].slot,
                .dst_array_element = 0,
                .descriptor_count = 1,
                .descriptor_type = bounds_bindings[0].kind,
                .p_image_info = @ptrCast(info),
                .p_buffer_info = &no_buffers,
                .p_texel_buffer_view = &no_texel_buffers,
            };
        }
        self.context.device.updateDescriptorSets(&writes, null);
    }

    pub fn descriptorSetLayout(self: *const ShadowPass) vk.DescriptorSetLayout {
        return self.sets.layout;
    }

    pub fn descriptorSet(self: *const ShadowPass) vk.DescriptorSet {
        return self.sets.set(0);
    }

    // What the fit has to be computed against: the projection covers the whole
    // map, so the texel size and the staleness threshold both follow from this
    // number. Asked of the pass rather than carried beside it, so the two cannot
    // name different resolutions.
    pub fn mapSize(self: *const ShadowPass) u32 {
        return self.map.width;
    }

    pub fn coarseMapSize(self: *const ShadowPass) u32 {
        return self.coarse.width;
    }

    // The local layers' extent, and how many there are to give out. Asked of
    // the pass for the same reason as `mapSize`.
    pub fn localMapSize(self: *const ShadowPass) u32 {
        return self.local.width;
    }

    pub fn localLayers(self: *const ShadowPass) u32 {
        return self.local_layers;
    }

    pub fn pipelineFor(self: *const ShadowPass, variant: Variant) vk.Pipeline {
        return self.pipelines[pipelineIndex(variant)];
    }

    fn sunImage(self: *const ShadowPass, which: SunImage) *const image.Image {
        return switch (which) {
            .fine => &self.map,
            .coarse => &self.coarse,
        };
    }

    fn sunView(self: *const ShadowPass, which: SunImage, layer: u32) vk.ImageView {
        return switch (which) {
            .fine => self.sun_views[layer],
            .coarse => self.coarse_views[layer],
        };
    }

    pub fn sunLayerCount(which: SunImage) u32 {
        return switch (which) {
            .fine => sun_layers,
            .coarse => sun_coarse_layers,
        };
    }

    // Opens the bake into one layer of one sun image; every other layer keeps
    // what it holds. Between this and `end` the caller records casters; with no
    // caster recorded at all the layer is left cleared, which reads as fully
    // lit everywhere and is the correct content for a scene that casts nothing.
    pub fn begin(self: *const ShadowPass, command_buffer: vk.CommandBuffer, which: SunImage, layer: u32, bias_clamp: f32) void {
        std.debug.assert(layer < sunLayerCount(which));
        const target = self.sunImage(which);
        const extent_: vk.Extent2D = .{ .width = target.width, .height = target.height };
        self.context.device.cmdSetDepthBias(command_buffer, 0, bias_clamp, slope_bias);
        const barriers = beginBarriers(target.handle, layer, 1);
        self.context.device.cmdPipelineBarrier2(command_buffer, &.{
            .image_memory_barrier_count = barriers.len,
            .p_image_memory_barriers = &barriers,
        });

        // The map's own extent, not the camera's. This is the reason the bake
        // cannot be recorded inside the main pass: they rasterize at different
        // resolutions into different attachments.
        self.context.device.cmdSetViewport(command_buffer, 0, &.{pass.viewport(extent_)});
        self.context.device.cmdSetScissor(command_buffer, 0, &.{pass.scissor(extent_)});

        const depth = depthAttachment(self.sunView(which, layer));
        self.context.device.cmdBeginRendering(command_buffer, &.{
            .render_area = .{ .offset = .{ .x = 0, .y = 0 }, .extent = extent_ },
            .layer_count = 1,
            .view_mask = 0,
            .color_attachment_count = 0,
            .p_color_attachments = &no_colour_attachments,
            .p_depth_attachment = &depth,
        });
    }

    // Closes the bake and rewrites the layer's bounds from it, so the two
    // never describe different bakes.
    pub fn end(self: *const ShadowPass, command_buffer: vk.CommandBuffer, which: SunImage, layer: u32) void {
        const device = self.context.device;
        device.cmdEndRendering(command_buffer);

        const barriers = endBarriers(self.sunImage(which).handle, layer, 1);
        device.cmdPipelineBarrier2(command_buffer, &.{
            .image_memory_barrier_count = barriers.len,
            .p_image_memory_barriers = &barriers,
        });

        const target = switch (which) {
            .fine => &self.bounds,
            .coarse => &self.coarse_bounds,
        };
        const step_image = switch (which) {
            .fine => &self.step,
            .coarse => &self.coarse_step,
        };
        const layer_set = if (which == .fine) layer else sun_layers + layer;
        const step_set: u32 = sun_layers + sun_coarse_layers + @as(u32, if (which == .fine) 0 else 1);

        self.boundsStep(command_buffer, step_image.handle, 0, step_image.view, step_image.width, self.depth_bounds_pipeline, layer_set);
        const view = switch (which) {
            .fine => self.bounds_views[layer],
            .coarse => self.coarse_bounds_views[layer],
        };
        self.boundsStep(command_buffer, target.handle, layer, view, target.width, self.bounds_pipeline, step_set);
    }

    // One step: the covering triangle into `view` (layer `layer` of `handle`),
    // reading what set `set` names, left sampled for whatever reads it next.
    fn boundsStep(self: *const ShadowPass, command_buffer: vk.CommandBuffer, handle: vk.Image, layer: u32, view: vk.ImageView, side: u32, selected: vk.Pipeline, set: u32) void {
        const device = self.context.device;
        const extent_: vk.Extent2D = .{ .width = side, .height = side };
        const opening = boundsBarrier(handle, layer, .opening);
        device.cmdPipelineBarrier2(command_buffer, &.{
            .image_memory_barrier_count = 1,
            .p_image_memory_barriers = @ptrCast(&opening),
        });
        const colour = vk.RenderingAttachmentInfo{
            .image_view = view,
            .image_layout = .color_attachment_optimal,
            .resolve_mode = .{},
            .resolve_image_layout = .undefined,
            // Every texel is written by the covering triangle.
            .load_op = .dont_care,
            .store_op = .store,
            .clear_value = undefined,
        };
        device.cmdBeginRendering(command_buffer, &.{
            .render_area = .{ .offset = .{ .x = 0, .y = 0 }, .extent = extent_ },
            .layer_count = 1,
            .view_mask = 0,
            .color_attachment_count = 1,
            .p_color_attachments = @ptrCast(&colour),
        });
        device.cmdSetViewport(command_buffer, 0, &.{pass.viewport(extent_)});
        device.cmdSetScissor(command_buffer, 0, &.{pass.scissor(extent_)});
        device.cmdBindPipeline(command_buffer, .graphics, selected);
        device.cmdBindDescriptorSets(command_buffer, .graphics, self.bounds_layout, 0, &.{self.bounds_sets.set(set)}, &.{});
        device.cmdDraw(command_buffer, 3, 1, 0, 0);
        device.cmdEndRendering(command_buffer);
        const closing = boundsBarrier(handle, layer, .closing);
        device.cmdPipelineBarrier2(command_buffer, &.{
            .image_memory_barrier_count = 1,
            .p_image_memory_barriers = @ptrCast(&closing),
        });
    }

    // Opens the local bake: every layer at once, because one barrier over the
    // array is cheaper than one per layer and the bake re-renders all of them.
    // A layer no light was given is cleared by `beginLayer` or left
    // discarded, and in both cases no lookup reads it. Between this and
    // `endLocal` the caller brackets each layer with `beginLayer` and
    // `endLayer`.
    pub fn beginLocal(self: *const ShadowPass, command_buffer: vk.CommandBuffer) void {
        self.context.device.cmdSetDepthBias(command_buffer, 0, 0, slope_bias);
        const barriers = beginBarriers(self.local.handle, 0, self.local.shape.layerCount());
        self.context.device.cmdPipelineBarrier2(command_buffer, &.{
            .image_memory_barrier_count = barriers.len,
            .p_image_memory_barriers = &barriers,
        });
        const extent_ = self.localExtent();
        self.context.device.cmdSetViewport(command_buffer, 0, &.{pass.viewport(extent_)});
        self.context.device.cmdSetScissor(command_buffer, 0, &.{pass.scissor(extent_)});
    }

    // One layer's rendering. No barrier between layers: each is a separate
    // subresource, so two layers' writes never touch the same memory.
    pub fn beginLayer(self: *const ShadowPass, command_buffer: vk.CommandBuffer, layer: u32) void {
        std.debug.assert(layer < self.local_layers);
        const depth = depthAttachment(self.local_views[layer]);
        self.context.device.cmdBeginRendering(command_buffer, &.{
            .render_area = .{ .offset = .{ .x = 0, .y = 0 }, .extent = self.localExtent() },
            .layer_count = 1,
            .view_mask = 0,
            .color_attachment_count = 0,
            .p_color_attachments = &no_colour_attachments,
            .p_depth_attachment = &depth,
        });
    }

    pub fn endLayer(self: *const ShadowPass, command_buffer: vk.CommandBuffer) void {
        self.context.device.cmdEndRendering(command_buffer);
    }

    pub fn endLocal(self: *const ShadowPass, command_buffer: vk.CommandBuffer) void {
        const barriers = endBarriers(self.local.handle, 0, self.local.shape.layerCount());
        self.context.device.cmdPipelineBarrier2(command_buffer, &.{
            .image_memory_barrier_count = barriers.len,
            .p_image_memory_barriers = &barriers,
        });
    }

    fn localExtent(self: *const ShadowPass) vk.Extent2D {
        return .{ .width = self.local.width, .height = self.local.height };
    }
};

fn boundsImage(context: *const Context, memory_allocator: *memory.MemoryAllocator, map_size: u32, layers: u32) image.InitError!image.Image {
    return image.Image.init(context, memory_allocator, .{
        .width = map_size / bound_block,
        .height = map_size / bound_block,
        .format = bounds_format,
        .usage = .{ .color_attachment_bit = true, .sampled_bit = true },
        .shape = .{ .array_2d = layers },
    });
}

fn stepImage(context: *const Context, memory_allocator: *memory.MemoryAllocator, map_size: u32) image.InitError!image.Image {
    return image.Image.init(context, memory_allocator, .{
        .width = map_size / bound_step,
        .height = map_size / bound_step,
        .format = bounds_format,
        .usage = .{ .color_attachment_bit = true, .sampled_bit = true },
    });
}

fn boundsConfig(layout: vk.PipelineLayout, module: vk.ShaderModule, vertex_entry: [*:0]const u8, fragment_entry: [*:0]const u8) pipeline.Config {
    return .{
        .mode = .solid,
        .vertex_input = .none,
        .culling = .{ .fixed = .{} },
        .formats = .{ .colour = bounds_format, .colour_count = 1 },
        .layout = layout,
        .stages = .{
            .vertex = .{ .module = module, .entry_point = vertex_entry },
            .fragment = .{ .module = module, .entry_point = fragment_entry },
        },
    };
}

const BoundsTransition = enum { opening, closing };

// Opening: after the last read of the layer (the previous frame's lookups, or
// the previous bake's second step), discarding it for the draw that rewrites
// every texel. Closing: the draw's writes made visible to the next reader in
// a fragment shader.
fn boundsBarrier(handle: vk.Image, layer: u32, transition: BoundsTransition) vk.ImageMemoryBarrier2 {
    const range: vk.ImageSubresourceRange = .{
        .aspect_mask = .{ .color_bit = true },
        .base_mip_level = 0,
        .level_count = 1,
        .base_array_layer = layer,
        .layer_count = 1,
    };
    return switch (transition) {
        .opening => .{
            .src_stage_mask = .{ .fragment_shader_bit = true },
            .src_access_mask = .{ .shader_read_bit = true },
            .dst_stage_mask = .{ .color_attachment_output_bit = true },
            .dst_access_mask = .{ .color_attachment_write_bit = true },
            .old_layout = .undefined,
            .new_layout = .color_attachment_optimal,
            .src_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
            .dst_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
            .image = handle,
            .subresource_range = range,
        },
        .closing => .{
            .src_stage_mask = .{ .color_attachment_output_bit = true },
            .src_access_mask = .{ .color_attachment_write_bit = true },
            .dst_stage_mask = .{ .fragment_shader_bit = true },
            .dst_access_mask = .{ .shader_read_bit = true },
            .old_layout = .color_attachment_optimal,
            .new_layout = pass.sampled_layout,
            .src_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
            .dst_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
            .image = handle,
            .subresource_range = range,
        },
    };
}

fn depthRange(first: u32, layers: u32) vk.ImageSubresourceRange {
    return .{
        .aspect_mask = .{ .depth_bit = true },
        .base_mip_level = 0,
        .level_count = 1,
        .base_array_layer = first,
        .layer_count = layers,
    };
}

// One image for every frame in flight, so a bake has to be ordered after the
// previous frame's sampling of it. That is a write-after-read, and it is the
// whole reason this barrier exists; the layout change is incidental, because
// `undefined` as the old layout discards contents the clear is about to replace.
// The barrier covers `layers` layers from `first`, and only those: `undefined`
// discards what it covers, so the sun's other layer is left out of it.
pub fn beginBarriers(handle: vk.Image, first: u32, layers: u32) [1]vk.ImageMemoryBarrier2 {
    return .{.{
        .src_stage_mask = .{ .fragment_shader_bit = true },
        .src_access_mask = .{ .shader_read_bit = true },
        .dst_stage_mask = .{ .early_fragment_tests_bit = true, .late_fragment_tests_bit = true },
        .dst_access_mask = .{ .depth_stencil_attachment_write_bit = true },
        .old_layout = .undefined,
        .new_layout = .depth_attachment_optimal,
        .src_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
        .dst_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
        .image = handle,
        .subresource_range = depthRange(first, layers),
    }};
}

// Makes the bake's depth writes available to the main pass's sampler. Unlike the
// camera's depth attachment, this one is stored: what it holds is the pass's
// whole output rather than a by-product of drawing colour.
pub fn endBarriers(handle: vk.Image, first: u32, layers: u32) [1]vk.ImageMemoryBarrier2 {
    return .{.{
        .src_stage_mask = .{ .early_fragment_tests_bit = true, .late_fragment_tests_bit = true },
        .src_access_mask = .{ .depth_stencil_attachment_write_bit = true },
        .dst_stage_mask = .{ .fragment_shader_bit = true },
        .dst_access_mask = .{ .shader_read_bit = true },
        .old_layout = .depth_attachment_optimal,
        .new_layout = pass.sampled_layout,
        .src_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
        .dst_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
        .image = handle,
        .subresource_range = depthRange(first, layers),
    }};
}

// Cleared to the far plane and stored. `SunShadowFit` builds its projection with
// a near of zero and a far of twice the slacked radius, and zmath's
// `orthographicRh` maps that range onto depth 0 to 1, so an untouched texel
// holds a caster infinitely far away and every comparison against it passes.
// `LocalShadowFit`'s perspective maps its near and the light's range onto the
// same 0 to 1, so the same holds for a local layer.
pub fn depthAttachment(view: vk.ImageView) vk.RenderingAttachmentInfo {
    return .{
        .image_view = view,
        .image_layout = .depth_attachment_optimal,
        .resolve_mode = .{},
        .resolve_image_layout = .undefined,
        .load_op = .clear,
        .store_op = .store,
        .clear_value = .{ .depth_stencil = .{ .depth = 1, .stencil = 0 } },
    };
}

// The comparison sampler the main pass reads the map through.
//
// `compare_enable` is what makes a fetch return the result of a test rather than
// a depth, and with a linear filter the four texels of the footprint are each
// tested and the results averaged, which is one tap of percentage-closer
// filtering for the cost of one fetch.
//
// The comparison is `less_or_equal` because the reference is the shaded point's
// own depth and the stored value is the nearest caster's: the point is lit when
// it is not behind that caster.
//
// Outside the fit there is no information, and the border is what a lookup lands
// on there. Opaque white is depth 1, the far plane, so every reference compares
// as lit rather than as shadowed by an empty texel.
fn createSampler(context: *const Context, format: vk.Format) vk.DeviceWrapper.CreateSamplerError!vk.Sampler {
    // A device that cannot filter this format linearly gets a single test
    // instead of an averaged four. Asked rather than assumed: the alternative is
    // a sampler the validation layer rejects on a device that lacks it.
    const features = attachment.formatFeatures(context, format);
    const filter: vk.Filter = if (features.sampled_image_filter_linear_bit) .linear else .nearest;

    return context.device.createSampler(&.{
        .mag_filter = filter,
        .min_filter = filter,
        // One level. The map is rasterized at one resolution and read at one,
        // and a chain would need a filter that has no meaning over depths.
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
}

// Nearest and clamped: a depth averaged between a caster and the far plane is
// a caster that does not exist. Clamped rather than bordered so a search tap
// past a layer's edge repeats the edge.
fn createDepthSampler(context: *const Context) vk.DeviceWrapper.CreateSamplerError!vk.Sampler {
    return context.device.createSampler(&.{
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
}

// Vulkan specification, VkRenderingInfo and VkWriteDescriptorSet: the members
// not selected are ignored, but the pointers are not optional.
const no_colour_attachments = [_]vk.RenderingAttachmentInfo{};
const no_buffers = [_]vk.DescriptorBufferInfo{};
const no_texel_buffers = [_]vk.BufferView{};
