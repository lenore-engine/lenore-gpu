// The 3D frame's blended surfaces, drawn after the sky inside the opaque
// pass's rendering: tested against the depth the opaque pass wrote and not
// writing their own, blended by straight alpha in the order the world sorted
// them, farthest first.
//
// Shaded as the opaque surfaces are, by the same shader and set layout; only
// the pipeline state differs. A blended surface reads the shadow map like any
// other and casts nothing into it.

const vk = @import("vulkan");
const res = @import("lenore-resources");
const Context = @import("../device/context.zig").Context;
const pipeline = @import("../binding/pipeline.zig");
const renderer = @import("../renderer.zig");
const frame_set = @import("frame_set.zig");
const materials = @import("materials.zig");
const opaque_pass = @import("opaque.zig");
const shadow = @import("shadow.zig");

pub const Transparent = struct {
    context: *const Context,
    // The opaque pass's: the same four sets in the same places.
    layout: vk.PipelineLayout,
    pipelines: [opaque_pass.variant_count]vk.Pipeline,

    pub fn init(
        context: *const Context,
        shader: opaque_pass.Shader,
        surfaces: *const opaque_pass.Opaque,
        colour_format: vk.Format,
        depth_format: vk.Format,
    ) pipeline.CreateError!Transparent {
        const module = try pipeline.createModule(context, shader.spirv);
        defer context.device.destroyShaderModule(module, null);

        var pipelines: [opaque_pass.variant_count]vk.Pipeline = undefined;
        var made: usize = 0;
        errdefer for (pipelines[0..made]) |made_pipeline| context.device.destroyPipeline(made_pipeline, null);
        for (0..opaque_pass.variant_count) |variant| {
            const streams: res.VertexStreams = .{ .skinned = variant >= 4, .uv1 = variant % 4 >= 2, .colour = variant % 2 == 1 };
            pipelines[opaque_pass.variantIndex(streams)] = try pipeline.create(context, .{
                .mode = .blended,
                .vertex_input = pipeline.vertexInput(streams),
                .culling = .dynamic,
                .formats = .{ .colour = colour_format, .depth = depth_format },
                .layout = surfaces.layout,
                .stages = .{
                    .vertex = .{ .module = module, .entry_point = shader.vertex_entry[variant] },
                    .fragment = .{ .module = module, .entry_point = shader.fragment_entry },
                },
            });
            made += 1;
        }
        return .{ .context = context, .layout = surfaces.layout, .pipelines = pipelines };
    }

    // The layout is the opaque pass's and is released with it.
    pub fn deinit(self: *Transparent) void {
        for (self.pipelines) |each| self.context.device.destroyPipeline(each, null);
        self.* = undefined;
    }

    // Draws every blended batch whose material is written, in the given
    // order. Inside the opaque pass's rendering, after the sky.
    pub fn record(
        self: *const Transparent,
        command_buffer: vk.CommandBuffer,
        frames: *const frame_set.FrameSet,
        frame: usize,
        material_sets: *const materials.Materials,
        shadow_map: *const shadow.ShadowMap,
        batches: []const renderer.RecordBatch,
    ) void {
        const device = self.context.device;
        var bound = false;
        var last_pipeline: ?vk.Pipeline = null;
        var last_material: ?u32 = null;
        var last_cull_mode: ?u32 = null;
        var last_front_face: ?vk.FrontFace = null;
        for (batches) |batch| {
            const mode = material_sets.mode(batch.material_index) orelse continue;
            if (mode != .blended) continue;
            // Bound on the first blended batch only: the sky drew in between,
            // with a layout of its own, and a frame with nothing blended
            // binds nothing.
            if (!bound) {
                frames.bind(self.context, command_buffer, self.layout, frame);
                device.cmdBindDescriptorSets(command_buffer, .graphics, self.layout, 1, &.{material_sets.arraySet()}, &.{});
                device.cmdBindDescriptorSets(command_buffer, .graphics, self.layout, 3, &.{shadow_map.set()}, &.{});
                bound = true;
            }
            const selected = self.pipelines[opaque_pass.variantIndex(batch.mesh.streams)];
            if (last_pipeline != selected) {
                device.cmdBindPipeline(command_buffer, .graphics, selected);
                last_pipeline = selected;
            }
            const cull_mode = batch.cull_mode.toInt();
            if (last_cull_mode != cull_mode) {
                device.cmdSetCullMode(command_buffer, batch.cull_mode);
                last_cull_mode = cull_mode;
            }
            if (last_front_face != batch.front_face) {
                device.cmdSetFrontFace(command_buffer, batch.front_face);
                last_front_face = batch.front_face;
            }
            if (last_material != batch.material_index) {
                device.cmdBindDescriptorSets(command_buffer, .graphics, self.layout, 2, &.{material_sets.textureSet(batch.material_index)}, &.{});
                last_material = batch.material_index;
            }
            batch.mesh.bind(self.context, command_buffer, renderer.batchVertexSource(batch));
            shadow.draw(self.context, command_buffer, batch);
        }
    }
};
