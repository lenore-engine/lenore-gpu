const std = @import("std");
const build_options = @import("build_options");
const vk = @import("vulkan");
const res = @import("lenore-resources");
const Context = @import("../device/context.zig").Context;
const vertex = @import("../object/vertex.zig");

const Allocator = std.mem.Allocator;
const VertexStreams = res.VertexStreams;
const AlphaMode = res.MaterialInfo.Rendering.AlphaMode;

pub const CreateError = vk.DeviceWrapper.CreateShaderModuleError ||
    vk.DeviceWrapper.CreatePipelineLayoutError ||
    vk.DeviceWrapper.CreateGraphicsPipelinesError ||
    vk.DeviceWrapper.CreateComputePipelinesError;

// How a primitive reaches its attachments. They differ in more than blending:
// a blended primitive does not write depth, because it is drawn after the opaque
// set in an order that is only approximately back to front, and depth writes
// would let one transparent surface hide another.
pub const Mode = enum {
    // Writes the nearest depth while replacing colour when one is present. A
    // depth-only pipeline uses this same state with no colour attachment.
    solid,
    blended,

    // Shades opaque geometry after a depth prepass. Equality makes the fragment
    // stage run only for the surface whose depth the prepass retained, and no
    // write follows because the attachment already holds the final value.
    //
    // Not a mode any material maps to. The renderer substitutes it while
    // building the solid half of the camera's scene pipelines; callers drawing
    // geometry that was not in that prepass keep `solid` and add their depth in
    // the main pass.
    pretested,

    // The background, drawn at the far plane between the two sets above. It
    // composites by the depth test alone: nothing blends, and nothing is
    // written back, because the only value it could write is the one the clear
    // already put there.
    //
    // Not a mode any material maps to. `modeFor` cannot produce it, and the
    // table of scene pipelines names its own two rather than counting the
    // members here.
    background,

    // The bloom chain's upsample: the filtered coarser level summed onto the
    // level under it. The shader has already scaled its result by that level's
    // weight, so the blend unit's whole part is the sum.
    //
    // The one mode with no depth in it at all. The chain is colour only, and
    // where the others answer what a primitive does about depth, this one
    // answers that there is none to do anything about.
    additive,

    // Drawn over a finished picture: premultiplied source over destination,
    // and no depth either.
    //
    // Not `blended`, and the difference is the source factor rather than a
    // preference. A blended primitive carries straight alpha and the blend unit
    // multiplies it in; these carry colour already multiplied, which is the
    // encoding that makes compositing associative, so multiplying again would
    // darken every translucent pixel by its own coverage.
    //
    // The alpha factors are not the `one`/`zero` the modes above use either.
    // Those overwrite the destination's alpha, which is right for an opaque
    // target being written once and wrong for something drawn on top: it would
    // punch the destination's coverage down to the overlay's wherever the
    // overlay is translucent.
    overlay,
};

// glTF's third alpha mode has no pipeline of its own. A masked primitive
// discards in the shader against the material's cutoff and is an opaque draw
// otherwise, so it shares the solid pipeline.
pub fn modeFor(alpha: AlphaMode) Mode {
    return switch (alpha) {
        .@"opaque", .mask => .solid,
        .blend => .blended,
    };
}

// Dynamic rendering takes the attachment formats at creation instead of a
// render pass object.
// The most colour attachments a pipeline here declares. Vulkan specification,
// table "Required Limits": maxColorAttachments is at least 4 in core Vulkan.
const max_colour_attachments = 4;

pub const Formats = struct {
    // Null for a pass that writes no colour. The shadow bake is one: the depth
    // the rasterizer writes is its whole output, and declaring an attachment
    // nothing writes would demand a fragment shader to write it.
    colour: ?vk.Format = null,
    // How many colour attachments of that format, all written alike: the
    // temporal resolve writes its picture and its history in one draw.
    colour_count: u32 = 1,
    // One more colour attachment after those, of its own format, which only a
    // `solid` primitive writes: every other mode leaves what is there. The 3D
    // frame's style target is one (`3d/targets.zig`): what an opaque surface
    // says of itself, which the sky and what blends over it do not change.
    extra: ?vk.Format = null,
    // Null for a pass that declares no depth attachment. The post pass is one:
    // it covers the screen with a triangle and has nothing to occlude.
    depth: ?vk.Format = null,
};

// A created shader module together with the entry point to take from it. One
// module carries several: a Slang file marked up with `[shader(...)]`
// attributes emits every entry point it declares into one binary, so the two
// stages below routinely name the same module and differ only here.
pub const Stage = struct {
    module: vk.ShaderModule,
    entry_point: [*:0]const u8,
    // Creation borrows this and its map entries and data until the call returns.
    specialization: ?*const vk.SpecializationInfo = null,
};

pub const Stages = struct {
    vertex: Stage,
    // Null for a pipeline that writes no colour and needs no per-fragment test.
    // The opaque half of the shadow bake is one, and leaving the stage out is
    // not merely an economy: a fragment shader is what would stand between the
    // rasterizer and the depth write.
    fragment: ?Stage = null,
};

// The factors the rasterizer offsets a fragment's depth by, held together
// because the factors need depth bias enabled to have an effect. Null
// in `Config` is the disabled state, so there is no enable flag beside values
// that would then be ignored.
//
// Vulkan specification, Rasterization, "Depth Bias Computation"
// (primsrast-depthbias-computation): the slope factor scales the maximum depth
// slope of the polygon, the constant factor scales the depth attachment's
// parameter r, and the two scaled terms are summed. Both are passed through
// unchanged.
//
// The two are not interchangeable, and the reason lands on whoever picks the
// numbers. The slope term is in units of the primitive's own depth gradient.
// The constant term is in units of r, which for a floating-point depth
// attachment the same section defines per primitive as 2^(e - n), where e is the
// maximum exponent over the z values the primitive spans; there is no single
// minimum resolvable difference for such an attachment.
pub const DepthBias = union(enum) {
    fixed: struct {
        constant: f32 = 0,
        slope: f32,
    },
    // The pass supplies all three values before drawing, so one pipeline can
    // serve maps whose projections need different clamps.
    dynamic,
};

// Cull mode is fixed for a pass whose geometry does not vary by material and
// dynamic for the scene pass, where a double-sided material disables it per
// draw. Keeping that distinction in pipeline state prevents a later pipeline
// from inheriting a dynamic mode set for an earlier one.
pub const Culling = union(enum) {
    fixed: vk.CullModeFlags,
    dynamic,
};

pub const DepthDirection = enum { reversed, forward };

pub const Config = struct {
    mode: Mode,
    depth_direction: DepthDirection = .reversed,
    // What the vertex stage reads. `VertexInput.none` for one that reads no
    // buffer. Required rather than defaulted: a stage that does read a buffer
    // and forgets to say so is refused at draw time by the validation layer and
    // by nothing sooner, which is a long way from the line that caused it.
    vertex_input: VertexInput,
    culling: Culling,
    formats: Formats,
    layout: vk.PipelineLayout,
    stages: Stages,
    // Null leaves the rasterizer's depth untouched, which is what every pass
    // writing into the camera's depth buffer wants: the value it writes is the
    // one it is later tested against.
    depth_bias: ?DepthBias = null,
};

// Whether the driver is asked to keep what it compiled a pipeline into, so
// `statistics` can be asked for it afterwards.
//
// One answer for the whole build rather than a field on every configuration:
// which pipelines an instrument reads is not a property of any one of them, and
// a per-pipeline flag would let a build capture some and then be asked about the
// rest. Vulkan specification, VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR: the
// statistics exist only for a pipeline created with the flag, and setting it may
// cost pipeline creation time, so a build asks for it with `-Dshader-stats` when
// someone is going to read the answer.
pub const capture_statistics = build_options.capture_shader_statistics;

// The widest declaration any pipeline in this module makes, which is the mesh's
// whole set of streams: base, skin, colour and second UV, contributing four
// attributes, two, one and one. A consumer describing its own vertex stays
// inside the same bounds.
pub const max_bindings = 4;
pub const max_attributes = 8;

// What a pipeline reads per vertex, in the form the driver takes it.
//
// A described input rather than a set of mesh streams, because a pipeline's
// vertex is not always a mesh's. `vertexInput` builds one from the streams a
// mesh carries, a consumer with its own vertex builds one from its own offsets,
// and a stage that reads no buffer uses `none`. All three then reach `create`
// the same way.
pub const VertexInput = struct {
    bindings: [max_bindings]vk.VertexInputBindingDescription,
    binding_count: u32,
    attributes: [max_attributes]vk.VertexInputAttributeDescription,
    attribute_count: u32,

    // A vertex stage that reads no buffer, which every fullscreen triangle is:
    // the position comes from the vertex index. Declaring a binding nothing
    // binds is a draw-time error rather than a create-time one, so this is what
    // such a pipeline says instead of leaving the field out.
    pub const none: VertexInput = .{
        .bindings = undefined,
        .binding_count = 0,
        .attributes = undefined,
        .attribute_count = 0,
    };

    pub fn boundStreams(self: *const VertexInput) []const vk.VertexInputBindingDescription {
        return self.bindings[0..self.binding_count];
    }

    pub fn declaredAttributes(self: *const VertexInput) []const vk.VertexInputAttributeDescription {
        return self.attributes[0..self.attribute_count];
    }

    // The same streams with only the attributes at `locations`, for a stage
    // that reads part of a vertex. The bindings stay whole, because a stride is
    // the mesh's whatever a stage reads of it. A location this input does not
    // declare is skipped, so one list serves the variants with and without an
    // optional stream.
    pub fn reading(self: VertexInput, locations: []const u32) VertexInput {
        var input = self;
        input.attribute_count = 0;
        for (self.declaredAttributes()) |attribute| {
            if (std.mem.indexOfScalar(u32, locations, attribute.location) == null) continue;
            input.attributes[input.attribute_count] = attribute;
            input.attribute_count += 1;
        }
        return input;
    }
};

// The bindings and attributes for exactly the streams a mesh carries. The
// binding numbers and locations are the vertex types' own, so this and
// `Mesh.bind` agree by reading the same declarations rather than by two lists
// kept in step.
pub fn vertexInput(streams: VertexStreams) VertexInput {
    var input: VertexInput = .{
        .bindings = undefined,
        .binding_count = 0,
        .attributes = undefined,
        .attribute_count = 0,
    };

    // The base stream is not optional: a mesh with no position is not a mesh.
    addStream(&input, vertex.GpuVertex);
    if (streams.skinned) addStream(&input, vertex.GpuSkinVertex);
    if (streams.colour) addStream(&input, vertex.GpuColourVertex);
    if (streams.uv1) addStream(&input, vertex.GpuUv1Vertex);

    return input;
}

fn addStream(input: *VertexInput, comptime Stream: type) void {
    input.bindings[input.binding_count] = Stream.binding_description;
    input.binding_count += 1;
    for (Stream.attribute_descriptions) |attribute| {
        input.attributes[input.attribute_count] = attribute;
        input.attribute_count += 1;
    }
}

// Every mode drawn into the camera's target tests depth. Solid adds the nearest
// value, either in the prepass or for a draw that was not part of it. Pretested
// shades only the value the prepass retained and leaves it unchanged. A blended
// surface tests against that same value but cannot write one of its own: doing
// so would hide blended surfaces behind it, which sorting cannot repair.
//
// The background also accepts equality, for a different boundary. It is drawn
// at the far plane, and the pixels it belongs in are exactly those still holding
// the clear, which is that same value; a strict comparison would reject all of
// them and draw nothing at all.
//
// The additive and overlay modes state no depth behaviour because they have
// none. `create` hands this structure to the driver only when the rendering
// info declares a depth attachment, and neither the bloom chain nor the overlay
// declares one.
pub fn depthStencilState(mode: Mode, direction: DepthDirection) vk.PipelineDepthStencilStateCreateInfo {
    return .{
        .depth_test_enable = switch (mode) {
            .additive, .overlay => .false,
            .solid, .blended, .pretested, .background => .true,
        },
        .depth_write_enable = if (mode == .solid) .true else .false,
        .depth_compare_op = switch (mode) {
            .solid, .blended => if (direction == .reversed) .greater else .less,
            .pretested => .equal,
            .background => if (direction == .reversed) .greater_or_equal else .less_or_equal,
            .additive, .overlay => .always,
        },
        .depth_bounds_test_enable = .false,
        .stencil_test_enable = .false,
        .front = std.mem.zeroes(vk.StencilOpState),
        .back = std.mem.zeroes(vk.StencilOpState),
        .min_depth_bounds = 0,
        .max_depth_bounds = 1,
    };
}

// Source alpha over destination, with the destination's alpha left alone: the
// HDR target is opaque and its alpha is composited against nothing.
//
// The additive mode is the exception in the colour factors, and it reads no
// alpha at all: what the bloom chain's upsample wants is the plain sum of the
// tent-filtered coarser level and the level already in the attachment. Its
// weight is not here either. It is a uniform the shader applies, so the value
// stays where a test can evaluate it rather than becoming blend state that
// nothing offline can read back.
//
// The modes that do not blend still carry factors. A disabled blend ignores
// them, and giving each its own set would be several states to read where the
// enable bit is the only difference that reaches the device.
pub fn blendAttachment(mode: Mode) vk.PipelineColorBlendAttachmentState {
    return .{
        .blend_enable = switch (mode) {
            .blended, .additive, .overlay => .true,
            .solid, .pretested, .background => .false,
        },
        .src_color_blend_factor = switch (mode) {
            .additive, .overlay => .one,
            .solid, .blended, .pretested, .background => .src_alpha,
        },
        // The overlay scales the destination by the second source output rather
        // than by the first's alpha, because subpixel text covers each colour
        // channel by a different amount and one alpha cannot say three things.
        // The fragment stage writes that output for every draw, and for a solid
        // fill it is the alpha in all three channels, so the arithmetic is the
        // same as a single-source blend without a second pipeline to select.
        .dst_color_blend_factor = switch (mode) {
            .additive => .one,
            .overlay => .one_minus_src1_color,
            .solid, .blended, .pretested, .background => .one_minus_src_alpha,
        },
        .color_blend_op = .add,
        .src_alpha_blend_factor = .one,
        .dst_alpha_blend_factor = switch (mode) {
            .overlay => .one_minus_src1_alpha,
            .solid, .blended, .pretested, .background, .additive => .zero,
        },
        .alpha_blend_op = .add,
        .color_write_mask = .{ .r_bit = true, .g_bit = true, .b_bit = true, .a_bit = true },
    };
}

// An embedded SPIR-V file as the words `createModule` takes:
// `spirvWords(@embedFile("name"))`.
//
// `@embedFile` yields bytes with no alignment of their own, so they are copied
// into an aligned constant and the reinterpretation is valid rather than merely
// likely. A length that is not a whole number of words is refused at compile
// time: dividing would drop the partial word and hand the driver a module
// shorter than the file, which reads as a corrupt shader rather than as a
// truncated build output.
pub fn spirvWords(comptime bytes: []const u8) []const u32 {
    if (bytes.len % @sizeOf(u32) != 0) @compileError("SPIR-V is a whole number of four-byte words");
    const aligned: [bytes.len]u8 align(@alignOf(u32)) = bytes[0..bytes.len].*;
    return @as([*]const u32, @ptrCast(&aligned))[0 .. bytes.len / @sizeOf(u32)];
}

pub fn createModule(context: *const Context, spirv: []const u32) CreateError!vk.ShaderModule {
    // Vulkan specification, VkShaderModuleCreateInfo: the code is a multiple of
    // four bytes and four-byte aligned. Taking words rather than bytes makes
    // both true by construction.
    return context.device.createShaderModule(&.{
        .code_size = spirv.len * @sizeOf(u32),
        .p_code = spirv.ptr,
    }, null);
}

pub const LayoutConfig = struct {
    descriptor_sets: []const vk.DescriptorSetLayout = &.{},
    push_constants: []const vk.PushConstantRange = &.{},
};

pub fn createLayout(context: *const Context, config: LayoutConfig) CreateError!vk.PipelineLayout {
    return context.device.createPipelineLayout(&.{
        .set_layout_count = @intCast(config.descriptor_sets.len),
        .p_set_layouts = config.descriptor_sets.ptr,
        .push_constant_range_count = @intCast(config.push_constants.len),
        .p_push_constant_ranges = config.push_constants.ptr,
    }, null);
}

// glTF 2.0, section 3.7.4 "Instantiation": a positive-determinant node has
// counter-clockwise winding. Vulkan determines facing from signed area in
// framebuffer coordinates (Basic Polygon Rasterization); `vulkanClip` negates
// clip y before the positive-height viewport maps it to framebuffer rows, so
// that winding is `counter_clockwise` here. Draws with a negative determinant
// must reverse the culled side or use the opposite front-face state.
pub fn rasterizationState(
    culling: Culling,
    bias: ?DepthBias,
) vk.PipelineRasterizationStateCreateInfo {
    return .{
        .depth_clamp_enable = .false,
        .rasterizer_discard_enable = .false,
        .polygon_mode = .fill,
        .cull_mode = switch (culling) {
            .fixed => |mode| mode,
            .dynamic => .{},
        },
        .front_face = .counter_clockwise,
        .depth_bias_enable = if (bias == null) .false else .true,
        .depth_bias_constant_factor = if (bias) |state| switch (state) {
            .fixed => |values| values.constant,
            .dynamic => 0,
        } else 0,
        // Fixed bias is unclamped; dynamic bias takes the pass's clamp.
        .depth_bias_clamp = 0,
        .depth_bias_slope_factor = if (bias) |state| switch (state) {
            .fixed => |values| values.slope,
            .dynamic => 0,
        } else 0,
        .line_width = 1,
    };
}

const fixed_dynamic_states = [_]vk.DynamicState{ .viewport, .scissor };
// The winding travels with the culled side. A draw whose transform mirrors it
// needs the opposite front face whether or not it culls anything, because the
// fragment stage learns which side it is shading from the same state, so a
// pipeline that can vary one varies both. Both commands are required by
// `VK_GRAPHICS_VERSION_1_3` in vk.xml, so neither asks for anything this device
// was not already built with.
const facing_dynamic_states = fixed_dynamic_states ++
    [_]vk.DynamicState{ .cull_mode, .front_face };

const bias_dynamic_states = fixed_dynamic_states ++ [_]vk.DynamicState{.depth_bias};
const facing_bias_dynamic_states = facing_dynamic_states ++ [_]vk.DynamicState{.depth_bias};

// A fixed pipeline ignores the cull mode and winding left by an earlier dynamic
// draw. A dynamic one must receive `vkCmdSetCullMode` and `vkCmdSetFrontFace`
// before each draw whose state can differ. Dynamic bias likewise requires
// `vkCmdSetDepthBias` before drawing into a map with a different clamp.
pub fn dynamicStates(culling: Culling, bias: ?DepthBias) []const vk.DynamicState {
    const dynamic_bias = if (bias) |state| state == .dynamic else false;
    return switch (culling) {
        .fixed => if (dynamic_bias) &bias_dynamic_states else &fixed_dynamic_states,
        .dynamic => if (dynamic_bias) &facing_bias_dynamic_states else &facing_dynamic_states,
    };
}

pub fn create(context: *const Context, config: Config) CreateError!vk.Pipeline {
    var stages: [2]vk.PipelineShaderStageCreateInfo = undefined;
    stages[0] = .{
        .stage = .{ .vertex_bit = true },
        .module = config.stages.vertex.module,
        .p_name = config.stages.vertex.entry_point,
        .p_specialization_info = config.stages.vertex.specialization,
    };
    var stage_count: u32 = 1;
    if (config.stages.fragment) |fragment| {
        stages[1] = .{
            .stage = .{ .fragment_bit = true },
            .module = fragment.module,
            .p_name = fragment.entry_point,
            .p_specialization_info = fragment.specialization,
        };
        stage_count = 2;
    }

    const input = config.vertex_input;
    const vertex_input_state = vk.PipelineVertexInputStateCreateInfo{
        .vertex_binding_description_count = input.binding_count,
        .p_vertex_binding_descriptions = &input.bindings,
        .vertex_attribute_description_count = input.attribute_count,
        .p_vertex_attribute_descriptions = &input.attributes,
    };

    const input_assembly = vk.PipelineInputAssemblyStateCreateInfo{
        .topology = .triangle_list,
        .primitive_restart_enable = .false,
    };

    // Counts only. The values are dynamic state and come from the pass, which
    // is what lets one pipeline survive a resize.
    const viewport_state = vk.PipelineViewportStateCreateInfo{
        .viewport_count = 1,
        .scissor_count = 1,
    };

    const rasterization = rasterizationState(config.culling, config.depth_bias);

    const multisample = vk.PipelineMultisampleStateCreateInfo{
        .rasterization_samples = .{ .@"1_bit" = true },
        .sample_shading_enable = .false,
        .min_sample_shading = 1,
        .alpha_to_coverage_enable = .false,
        .alpha_to_one_enable = .false,
    };

    const depth_stencil = depthStencilState(config.mode, config.depth_direction);
    std.debug.assert(config.formats.extra == null or config.formats.colour != null);
    const base_count: u32 = if (config.formats.colour == null) 0 else config.formats.colour_count;
    const colour_count: u32 = base_count + @intFromBool(config.formats.extra != null);
    std.debug.assert(config.formats.colour_count >= 1 and colour_count <= max_colour_attachments);
    var blend_attachments: [max_colour_attachments]vk.PipelineColorBlendAttachmentState =
        @splat(blendAttachment(config.mode));
    if (config.formats.extra != null and config.mode != .solid) blend_attachments[base_count].color_write_mask = .{};

    // A pipeline with no colour attachment has nothing to blend, and the state
    // is still handed over with a count of zero rather than left out: a valid
    // structure describing no attachments is accepted wherever the state is
    // read at all, and it is one branch fewer than reasoning about when the
    // pointer may be null.
    const blend_state = vk.PipelineColorBlendStateCreateInfo{
        .logic_op_enable = .false,
        .logic_op = .copy,
        .attachment_count = colour_count,
        .p_attachments = &blend_attachments,
        .blend_constants = .{ 0, 0, 0, 0 },
    };

    const dynamic_states = dynamicStates(config.culling, config.depth_bias);
    const dynamic_state = vk.PipelineDynamicStateCreateInfo{
        .dynamic_state_count = @intCast(dynamic_states.len),
        .p_dynamic_states = dynamic_states.ptr,
    };

    // Named rather than passed inline: the structure holds a pointer to it and
    // it has to outlive the call below.
    var colour_formats: [max_colour_attachments]vk.Format = @splat(config.formats.colour orelse .undefined);
    if (config.formats.extra) |extra| colour_formats[base_count] = extra;
    const rendering = vk.PipelineRenderingCreateInfo{
        .view_mask = 0,
        .color_attachment_count = colour_count,
        .p_color_attachment_formats = &colour_formats,
        .depth_attachment_format = config.formats.depth orelse .undefined,
        .stencil_attachment_format = .undefined,
    };

    var pipeline: vk.Pipeline = undefined;
    _ = try context.device.createGraphicsPipelines(.null_handle, &.{.{
        .p_next = @ptrCast(&rendering),
        .flags = .{ .capture_statistics_bit_khr = capture_statistics },
        .stage_count = stage_count,
        .p_stages = &stages,
        .p_vertex_input_state = &vertex_input_state,
        .p_input_assembly_state = &input_assembly,
        .p_viewport_state = &viewport_state,
        .p_rasterization_state = &rasterization,
        .p_multisample_state = &multisample,
        // Vulkan specification, VkGraphicsPipelineCreateInfo: the depth stencil
        // state is read only when the rendering info declares a depth or
        // stencil attachment, and this pipeline may declare neither.
        .p_depth_stencil_state = if (config.formats.depth == null) null else &depth_stencil,
        .p_color_blend_state = &blend_state,
        .p_dynamic_state = &dynamic_state,
        .layout = config.layout,
        .render_pass = .null_handle,
        .subpass = 0,
        .base_pipeline_handle = .null_handle,
        .base_pipeline_index = -1,
    }}, null, (&pipeline)[0..1]);

    return pipeline;
}

pub const ComputeConfig = struct {
    layout: vk.PipelineLayout,
    stage: Stage,
};

// A compute pipeline is one stage and a layout. None of the state above applies:
// there is no vertex input, no rasterizer and no attachment, so the config that
// selects them has no compute counterpart rather than a set of ignored fields.
//
// The workgroup size is not here either. Vulkan takes it from the module's
// LocalSize execution mode, so it is declared in the shader and a dispatch has to
// divide by the same number; see the morph prepass, which holds the two together.
pub fn createCompute(context: *const Context, config: ComputeConfig) CreateError!vk.Pipeline {
    var pipeline: vk.Pipeline = undefined;
    _ = try context.device.createComputePipelines(.null_handle, &.{.{
        .flags = .{ .capture_statistics_bit_khr = capture_statistics },
        .stage = .{
            .stage = .{ .compute_bit = true },
            .module = config.stage.module,
            .p_name = config.stage.entry_point,
            .p_specialization_info = config.stage.specialization,
        },
        .layout = config.layout,
        .base_pipeline_handle = .null_handle,
        .base_pipeline_index = -1,
    }}, null, (&pipeline)[0..1]);

    return pipeline;
}

// What the driver compiled a pipeline into, as VK_KHR_pipeline_executable_properties
// reports it. One pipeline may hold several executables: a graphics pipeline on
// this class of device usually has one per stage, and a driver is free to merge
// or split them, so the count is asked for rather than assumed.
//
// Only a pipeline created with `Config.capture_statistics` has any of this, and
// only a device with the extension can be asked at all. Both are the caller's to
// establish; `Context.shader_statistics_enabled` answers the second.
pub const StatisticsError = vk.DeviceWrapper.GetPipelineExecutablePropertiesKHRError ||
    vk.DeviceWrapper.GetPipelineExecutableStatisticsKHRError ||
    Allocator.Error;

// A name or description as the specification declares it: a fixed array padded
// with zeroes rather than a slice. Trimmed at the first zero, and whole when
// there is none.
pub fn describedName(field: []const u8) []const u8 {
    const end = std.mem.indexOfScalar(u8, field, 0) orelse field.len;
    return field[0..end];
}

// The executables of one pipeline. The caller owns the slice.
pub fn executables(
    context: *const Context,
    allocator: Allocator,
    handle: vk.Pipeline,
) StatisticsError![]vk.PipelineExecutablePropertiesKHR {
    const info = vk.PipelineInfoKHR{ .pipeline = handle };
    var count: u32 = 0;
    _ = try context.device.getPipelineExecutablePropertiesKHR(&info, &count, null);
    const result = try allocator.alloc(vk.PipelineExecutablePropertiesKHR, count);
    errdefer allocator.free(result);
    // Every entry is written by the driver, and the struct carries a type tag
    // the caller never sets. Cleared rather than left undefined so that a driver
    // writing fewer entries than it counted leaves zeroes and not stack noise.
    @memset(result, .{
        .stages = .{},
        .name = @splat(0),
        .description = @splat(0),
        .subgroup_size = 0,
    });
    _ = try context.device.getPipelineExecutablePropertiesKHR(&info, &count, result.ptr);
    return result[0..count];
}

// One executable's statistics: on this driver the register counts and the size
// of the compiled code. What is reported is the driver's choice, so nothing here
// names an individual statistic.
pub fn statistics(
    context: *const Context,
    allocator: Allocator,
    handle: vk.Pipeline,
    executable_index: u32,
) StatisticsError![]vk.PipelineExecutableStatisticKHR {
    const info = vk.PipelineExecutableInfoKHR{
        .pipeline = handle,
        .executable_index = executable_index,
    };
    var count: u32 = 0;
    _ = try context.device.getPipelineExecutableStatisticsKHR(&info, &count, null);
    const result = try allocator.alloc(vk.PipelineExecutableStatisticKHR, count);
    errdefer allocator.free(result);
    @memset(result, .{
        .name = @splat(0),
        .description = @splat(0),
        .format = .uint64_khr,
        .value = .{ .u_64 = 0 },
    });
    _ = try context.device.getPipelineExecutableStatisticsKHR(&info, &count, result.ptr);
    return result[0..count];
}
