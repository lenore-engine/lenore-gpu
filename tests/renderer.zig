const std = @import("std");
const res = @import("lenore-resources");
const gpu = @import("lenore-gpu");

const testing = std.testing;

test "a material index addresses one of the allocated material sets" {
    try gpu.renderer.validateMaterialIndex(2, 0);
    try gpu.renderer.validateMaterialIndex(2, 1);

    // Count is an exclusive bound. The first index past it is the boundary an
    // off-by-one would admit to `DescriptorSets.set`, where ReleaseFast has no
    // assertion left to stop the out-of-bounds read.
    try testing.expectError(
        error.MaterialIndexOutOfRange,
        gpu.renderer.validateMaterialIndex(2, 2),
    );
    try testing.expectError(
        error.MaterialIndexOutOfRange,
        gpu.renderer.validateMaterialIndex(0, 0),
    );
}

test "a renderer frame index addresses a tracked frame slot" {
    try gpu.renderer.validateFrameIndex(2, 0);
    try gpu.renderer.validateFrameIndex(2, 1);
    try testing.expectError(error.FrameIndexOutOfRange, gpu.renderer.validateFrameIndex(2, 2));
    try testing.expectError(error.FrameIndexOutOfRange, gpu.renderer.validateFrameIndex(0, 0));
}

// Material 0 is solid, material 1 has never been pointed at its textures, and
// material 2 blends.
const modes = [_]?gpu.renderer.MaterialRecord{
    .{ .alpha = .@"opaque", .mask = .{ .alpha_cutoff = 0.5, .factor_alpha = 1 } },
    null,
    .{ .alpha = .blend, .mask = .{ .alpha_cutoff = 0.5, .factor_alpha = 1 } },
};

test "a record batch names configured state and a live instance range" {
    // Exact fit at the end of the uploaded instance slice.
    try gpu.renderer.validateRecordBatch(&modes, 5, 0, .{ .back_bit = true }, 3, 2, false);
    try gpu.renderer.validateRecordBatch(&modes, 5, 0, .{}, 0, 5, false);

    try testing.expectError(
        error.MaterialIndexOutOfRange,
        gpu.renderer.validateRecordBatch(&modes, 5, 3, .{}, 0, 1, false),
    );
    try testing.expectError(
        error.MaterialNotConfigured,
        gpu.renderer.validateRecordBatch(&modes, 5, 1, .{}, 0, 1, false),
    );
    try testing.expectError(
        error.EmptyBatch,
        gpu.renderer.validateRecordBatch(&modes, 5, 0, .{}, 0, 0, false),
    );
    try testing.expectError(
        error.UnsupportedCullMode,
        gpu.renderer.validateRecordBatch(
            &modes,
            5,
            0,
            .{ .front_bit = true, .back_bit = true },
            0,
            1,
            false,
        ),
    );
    try testing.expectError(
        error.InstanceRangeOutOfBounds,
        gpu.renderer.validateRecordBatch(&modes, 5, 0, .{}, 4, 2, false),
    );
    // Subtraction after testing `first` avoids overflow even for an arbitrary
    // boundary value supplied by composition.
    try testing.expectError(
        error.InstanceRangeOutOfBounds,
        gpu.renderer.validateRecordBatch(&modes, 5, 0, .{}, std.math.maxInt(u32), 1, false),
    );
}

test "a solid batch is refused once the list has reached its blended run" {
    // What the ordering buys is that a blended surface is composited over the
    // scene behind it. A solid batch recorded afterwards would be composited
    // over the blended one instead, and its depth write would then reject the
    // blended fragments already in the attachment.
    try testing.expectError(
        error.SolidBatchAfterBlended,
        gpu.renderer.validateRecordBatch(&modes, 5, 0, .{}, 0, 1, true),
    );

    // A blended batch after a blended one is the ordinary case.
    try gpu.renderer.validateRecordBatch(&modes, 5, 2, .{}, 0, 1, true);
    // And a blended batch may open the run.
    try gpu.renderer.validateRecordBatch(&modes, 5, 2, .{}, 0, 1, false);
}

test "the layer order is checked against the material, not the batch's position" {
    // An unconfigured material is refused whichever layer the list has reached,
    // so the ordering check cannot mask a missing descriptor set.
    try testing.expectError(
        error.MaterialNotConfigured,
        gpu.renderer.validateRecordBatch(&modes, 5, 1, .{}, 0, 1, true),
    );
    // And an index past the table is still out of range, which has to be caught
    // before the mode is read out of it.
    try testing.expectError(
        error.MaterialIndexOutOfRange,
        gpu.renderer.validateRecordBatch(&modes, 5, 3, .{}, 0, 1, true),
    );
}

// Never dereferenced. `planRecording` reads a batch's material index, cull mode
// and instance range, and its mesh only when it names ranges, which these do
// not, so the pointer only has to address real storage; a mesh is a device
// object and there is none here.
var unread_mesh: gpu.Mesh = undefined;

fn batch(material_index: u32) gpu.renderer.RecordBatch {
    return .{
        .mesh = &unread_mesh,
        .material_index = material_index,
        .cull_mode = .{ .back_bit = true },
        .front_face = .counter_clockwise,
        .first_instance = 0,
        .instance_count = 1,
    };
}

// One live frame slot with room for the batches above, every descriptor
// configured, and a five-level chain for a look to be resolved against.
const ready_frames = [_]usize{4};
const ready: gpu.renderer.RecordState = .{
    .material_records = &modes,
    .frame_instance_counts = &ready_frames,
    .material_buffer_ready = true,
    .environment_ready = true,
    .lightmap_ready = true,
    .bloom_levels = 5,
};

test "the background is planned at the batch the blended run opens with" {
    // The walk that validates the list is also what answers where the layers
    // meet, and this is the only place the two are checked against each other.
    // `backgroundSlot` is tested on a first-blended index it is handed, and
    // `validateRecordBatch` on one batch at a time; neither says that the index
    // reaching the slot is the one the list really has.
    const mixed = [_]gpu.renderer.RecordBatch{ batch(0), batch(0), batch(2), batch(2) };
    const planned = try gpu.renderer.planRecording(ready, .{
        .frame_index = 0,
        .batches = &mixed,
        .visible = mixed.len,
        .background = .environment,
        .bloom = null,
        .post = .{},
    });
    try testing.expectEqual(@as(?usize, 2), planned.background_slot);

    // The list the plan carries is the list that was checked. `record` takes no
    // second one, so this is what stands between the checks and the draws.
    try testing.expectEqual(&mixed[0], &planned.batches[0]);
    try testing.expectEqual(mixed.len, planned.batches.len);
    try testing.expectEqual(@as(usize, 0), planned.frame_index);
}

test "a list of one layer puts the background at that layer's edge" {
    const solid = [_]gpu.renderer.RecordBatch{ batch(0), batch(0) };
    const blended = [_]gpu.renderer.RecordBatch{ batch(2), batch(2) };

    // Nothing blends, so the background goes behind nothing and after
    // everything.
    const over_solid = try gpu.renderer.planRecording(ready, .{
        .frame_index = 0,
        .batches = &solid,
        .visible = solid.len,
        .background = .environment,
        .bloom = null,
        .post = .{},
    });
    try testing.expectEqual(@as(?usize, 2), over_solid.background_slot);

    // Everything blends, so the background is what the whole list composites
    // over.
    const under_blended = try gpu.renderer.planRecording(ready, .{
        .frame_index = 0,
        .batches = &blended,
        .visible = blended.len,
        .background = .environment,
        .bloom = null,
        .post = .{},
    });
    try testing.expectEqual(@as(?usize, 0), under_blended.background_slot);

    // And a list that asked for no background gets none wherever its layers
    // meet.
    const flat = try gpu.renderer.planRecording(ready, .{
        .frame_index = 0,
        .batches = &blended,
        .visible = blended.len,
        .background = .clear,
        .bloom = null,
        .post = .{},
    });
    try testing.expectEqual(@as(?usize, null), flat.background_slot);
}

test "a list is refused while the scene set names no lighting cache" {
    // The same precondition as the environment: every fragment samples it, so
    // an unwritten descriptor is undefined behaviour and not a dark picture.
    // A scene that stores no light binds an empty cache rather than none.
    const solid = [_]gpu.renderer.RecordBatch{batch(0)};
    var unfed = ready;
    unfed.lightmap_ready = false;
    try testing.expectError(error.LightmapNotConfigured, gpu.renderer.planRecording(unfed, .{
        .frame_index = 0,
        .batches = &solid,
        .visible = solid.len,
        .background = .clear,
        .bloom = null,
        .post = .{},
    }));
}

test "an empty list with no background asks nothing of the renderer's state" {
    // A frame that draws neither a batch nor a background reads no material
    // array, no environment and no instance slice, so it plans against a
    // renderer that has none of them. This is the state a corpus walk is in
    // between two models.
    const bare: gpu.renderer.RecordState = .{
        .material_records = &.{},
        .frame_instance_counts = &.{},
        .material_buffer_ready = false,
        .environment_ready = false,
        .lightmap_ready = false,
        .bloom_levels = 1,
    };
    const planned = try gpu.renderer.planRecording(bare, .{
        .frame_index = 7,
        .batches = &.{},
        .visible = 0,
        .background = .clear,
        .bloom = null,
        .post = .{},
    });
    try testing.expectEqual(@as(?usize, null), planned.background_slot);
    try testing.expectEqual(@as(usize, 0), planned.batches.len);

    // The background is the one draw that needs the environment without needing
    // a batch, and asking for it over an empty list is what says so.
    try testing.expectError(error.EnvironmentNotConfigured, gpu.renderer.planRecording(bare, .{
        .frame_index = 7,
        .batches = &.{},
        .visible = 0,
        .background = .environment,
        .bloom = null,
        .post = .{},
    }));
}

test "the resolved look is what the post constants are built from" {
    // Both halves of this are tested on their own: `bloomResolve` turns settings
    // into a look, and `postPushConstants` turns a look into a weight. Neither
    // says that the look the plan resolved is the one its constants carry, and a
    // plan that dropped it would compose a chain it had just recorded at a
    // weight of zero.
    const lit = try gpu.renderer.planRecording(ready, .{
        .frame_index = 0,
        .batches = &.{},
        .visible = 0,
        .background = .clear,
        .bloom = .{},
        .post = .{},
    });
    const look = lit.look orelse return error.TestExpectedLook;
    try testing.expectEqual(try gpu.bloom.resolve(.{}, ready.bloom_levels), look);
    try testing.expectEqual(look.composite, lit.post_constants.bloom);
    try testing.expect(lit.post_constants.bloom > 0);

    // And a frame that asked for no chain composites nothing. Zero here is the
    // weight beside the pipeline that never samples the chain, not a chain
    // scaled to nothing.
    const dark = try gpu.renderer.planRecording(ready, .{
        .frame_index = 0,
        .batches = &.{},
        .visible = 0,
        .background = .clear,
        .bloom = null,
        .post = .{},
    });
    try testing.expectEqual(@as(?gpu.bloom.Look, null), dark.look);
    try testing.expectEqual(@as(f32, 0), dark.post_constants.bloom);
}

test "a frame with nothing to draw still resolves the look it was given" {
    // Resolution is not skipped for a trivial frame. If it were, a look the
    // shader cannot evaluate would be reported on whichever later frame first
    // had a batch in it, which is a report against the wrong settings.
    try testing.expectError(error.InvalidScatter, gpu.renderer.planRecording(ready, .{
        .frame_index = 0,
        .batches = &.{},
        .visible = 0,
        .background = .clear,
        // The series the composite divides by does not converge at one.
        .bloom = .{ .scatter = 1 },
        .post = .{},
    }));

    try testing.expectError(error.InvalidExposure, gpu.renderer.planRecording(ready, .{
        .frame_index = 0,
        .batches = &.{},
        .visible = 0,
        .background = .clear,
        .bloom = null,
        .post = .{ .exposure = -1 },
    }));
}

test "a plan is refused for state the recording would index without checking" {
    const drawing = [_]gpu.renderer.RecordBatch{batch(0)};

    var missing_buffer = ready;
    missing_buffer.material_buffer_ready = false;
    try testing.expectError(error.MaterialBufferNotConfigured, gpu.renderer.planRecording(missing_buffer, .{
        .frame_index = 0,
        .batches = &drawing,
        .visible = drawing.len,
        .background = .clear,
        .bloom = null,
        .post = .{},
    }));

    var missing_environment = ready;
    missing_environment.environment_ready = false;
    try testing.expectError(error.EnvironmentNotConfigured, gpu.renderer.planRecording(missing_environment, .{
        .frame_index = 0,
        .batches = &drawing,
        .visible = drawing.len,
        .background = .clear,
        .bloom = null,
        .post = .{},
    }));

    // The frame slot indexes the instance counts, and the count it finds is the
    // bound every batch's instance range is checked against.
    try testing.expectError(error.FrameIndexOutOfRange, gpu.renderer.planRecording(ready, .{
        .frame_index = 1,
        .batches = &drawing,
        .visible = drawing.len,
        .background = .clear,
        .bloom = null,
        .post = .{},
    }));

    // The ordering rule reaches the plan, not just the single-batch check.
    const out_of_order = [_]gpu.renderer.RecordBatch{ batch(2), batch(0) };
    try testing.expectError(error.SolidBatchAfterBlended, gpu.renderer.planRecording(ready, .{
        .frame_index = 0,
        .batches = &out_of_order,
        .visible = out_of_order.len,
        .background = .environment,
        .bloom = null,
        .post = .{},
    }));
}

test "the three glTF alpha modes collapse onto the two pipelines" {
    // MASK has no pipeline of its own: a masked fragment either survives the
    // cutoff and behaves exactly like an opaque one or is discarded.
    try testing.expectEqual(gpu.pipeline.Mode.solid, gpu.pipeline.modeFor(.@"opaque"));
    try testing.expectEqual(gpu.pipeline.Mode.solid, gpu.pipeline.modeFor(.mask));
    try testing.expectEqual(gpu.pipeline.Mode.blended, gpu.pipeline.modeFor(.blend));
}

test "a mesh draws through the pipeline its own streams call for" {
    // Each axis is the only thing standing between a mesh and a wrong draw. The
    // skinned pipeline is the only one declaring binding 1 and the only entry
    // point reading the joint array, so missing it draws the bind pose; the
    // second-UV pipeline is the only one declaring binding 3, so missing it
    // leaves a slot on set 1 sampling zeros.
    try testing.expectEqual(
        gpu.renderer.SceneVariant{ .skinned = false, .uv1 = false, .colour = false },
        gpu.renderer.sceneVariantFor(.{}),
    );
    try testing.expectEqual(
        gpu.renderer.SceneVariant{ .skinned = true, .uv1 = false, .colour = false },
        gpu.renderer.sceneVariantFor(.{ .skinned = true }),
    );
    try testing.expectEqual(
        gpu.renderer.SceneVariant{ .skinned = false, .uv1 = true, .colour = false },
        gpu.renderer.sceneVariantFor(.{ .uv1 = true }),
    );
    try testing.expectEqual(
        gpu.renderer.SceneVariant{ .skinned = true, .uv1 = true, .colour = false },
        gpu.renderer.sceneVariantFor(.{ .skinned = true, .uv1 = true }),
    );
}

test "every stream is an axis of the variant, and none masks another" {
    // Section 3.9.2 puts COLOR_0 in the base-colour product, so it selects an
    // entry point of its own rather than being carried and ignored: a mesh with
    // the stream draws through a different pipeline from one without.
    try testing.expect(!std.meta.eql(
        gpu.renderer.sceneVariantFor(.{}),
        gpu.renderer.sceneVariantFor(.{ .colour = true }),
    ));

    for (0..8) |bits| {
        const streams: res.VertexStreams = @bitCast(@as(u3, @intCast(bits)));
        const variant = gpu.renderer.sceneVariantFor(streams);
        try testing.expectEqual(streams.skinned, variant.skinned);
        try testing.expectEqual(streams.uv1, variant.uv1);
        try testing.expectEqual(streams.colour, variant.colour);
        // The vertex input a pipeline of this variant declares is the mesh's
        // own set of streams, which is what keeps `Mesh.bind` and the pipeline
        // naming the same bindings.
        try testing.expectEqual(streams, variant.streams());
    }
}

test "a variant's vertex input declares the second UV stream exactly when it asks for it" {
    // Why `SceneVariant.streams` exists: the vertex input and the entry point at
    // pipeline creation are built from this one value, so they cannot name
    // different sets of bindings. Which entry point actually reads location 7 is
    // settled against the compiler's reflection in `shader_reflection.zig`; what
    // is checked here is that the input behind it declares the attribute.
    const uv1_location = gpu.vertex.GpuUv1Vertex.attribute_descriptions[0].location;
    for (0..8) |bits| {
        const streams: res.VertexStreams = @bitCast(@as(u3, @intCast(bits)));
        const declared = gpu.renderer.sceneVariantFor(streams).streams();

        const input = gpu.pipeline.vertexInput(declared);
        const has_uv1 = for (input.declaredAttributes()) |attribute| {
            if (attribute.location == uv1_location) break true;
        } else false;
        try testing.expectEqual(streams.uv1, has_uv1);
    }
}

test "every variant and mode lands on its own slot in the pipeline table" {
    // The creation loop fills the array in index order and its rollback walks
    // the built prefix, so the whole table rests on this being a bijection. Both
    // failures it guards against are startup failures on a device and reach no
    // test otherwise: a collision leaves one slot never written, and an index
    // past the end writes off the array.
    var filled: [gpu.renderer.scene_pipeline_count]bool = @splat(false);
    for ([_]gpu.renderer.SceneVariant{
        .{ .skinned = false, .uv1 = false, .colour = false },
        .{ .skinned = false, .uv1 = false, .colour = true },
        .{ .skinned = false, .uv1 = true, .colour = false },
        .{ .skinned = false, .uv1 = true, .colour = true },
        .{ .skinned = true, .uv1 = false, .colour = false },
        .{ .skinned = true, .uv1 = false, .colour = true },
        .{ .skinned = true, .uv1 = true, .colour = false },
        .{ .skinned = true, .uv1 = true, .colour = true },
    }) |variant| {
        for (gpu.renderer.scene_modes) |mode| {
            const index = gpu.renderer.scenePipelineIndex(variant, mode);
            try testing.expect(index < gpu.renderer.scene_pipeline_count);
            try testing.expect(!filled[index]);
            filled[index] = true;
        }
    }
    for (filled) |slot| try testing.expect(slot);

    // The table's axis is not the whole enum. The background is a pipeline of
    // its own, and a row of it here would be four more entries that no draw can
    // ask for: `modeFor` maps every glTF alpha mode onto the two above.
    try testing.expectEqual(@as(usize, 2), gpu.renderer.scene_modes.len);
    for (gpu.renderer.scene_modes) |mode| try testing.expect(mode != .background);
}

test "the shaded solid pipeline tests the depth prepass instead of rewriting it" {
    try testing.expectEqual(gpu.pipeline.Mode.pretested, gpu.renderer.scenePipelineMode(.solid));
    try testing.expectEqual(gpu.pipeline.Mode.blended, gpu.renderer.scenePipelineMode(.blended));
}

test "only blended scene shading specializes the probe lookup" {
    try testing.expect(gpu.renderer.SceneShading.specializationFor(.solid) == null);
    const specialization = gpu.renderer.SceneShading.specializationFor(.blended) orelse
        return error.MissingSpecialization;
    try testing.expectEqual(@as(u32, 1), specialization.map_entry_count);
    const entry = specialization.p_map_entries.?[0];
    try testing.expectEqual(@as(u32, 0), entry.constant_id);
    try testing.expectEqual(@as(u32, 0), entry.offset);
    try testing.expectEqual(@as(usize, 4), entry.size);
    try testing.expectEqual(@sizeOf(gpu.vk.Bool32), entry.size);
    try testing.expectEqual(entry.size, specialization.data_size);
    const value: *const gpu.vk.Bool32 = @ptrCast(@alignCast(specialization.p_data.?));
    try testing.expectEqual(gpu.vk.Bool32.true, value.*);
}

test "every vertex and mask variant lands on its own depth pipeline" {
    var filled: [gpu.renderer.depth_pipeline_count]bool = @splat(false);
    for (0..8) |bits| {
        const streams: res.VertexStreams = @bitCast(@as(u3, @intCast(bits)));
        const variant = gpu.renderer.sceneVariantFor(streams);
        for ([_]bool{ false, true }) |masked| {
            const index = gpu.renderer.depthPipelineIndex(variant, masked);
            try testing.expect(index < gpu.renderer.depth_pipeline_count);
            try testing.expect(!filled[index]);
            filled[index] = true;
        }
    }
    for (filled) |slot| try testing.expect(slot);
}

test "the four variants take four different slots on the vertex axis" {
    // A pipeline per variant is only worth building if the variants reach
    // different entry points, and this is the half of that the module owns: the
    // index a variant's vertex stage is read out of. Two axes collapsing onto
    // one slot would build pipelines that differ in vertex input alone, which
    // is a shader reading a binding its input does not declare.
    //
    // Which names sit in those slots is the table's property and is checked
    // where the table is authored.
    var seen: [gpu.renderer.scene_variants]bool = @splat(false);
    for ([_]res.VertexStreams{
        .{},
        .{ .skinned = true },
        .{ .uv1 = true },
        .{ .skinned = true, .uv1 = true },
    }) |streams| {
        const index = gpu.renderer.sceneVariantIndex(gpu.renderer.sceneVariantFor(streams));
        try testing.expect(index < gpu.renderer.scene_variants);
        try testing.expect(!seen[index]);
        seen[index] = true;
    }
}

test "a variant's vertex slot is the one its pipeline is built into" {
    // The two indices are one arithmetic, and this is what says so. A vertex
    // entry read out of one order and a pipeline written into another is every
    // draw transformed by the wrong variant with nothing reporting it.
    for ([_]gpu.renderer.SceneVariant{
        .{ .skinned = false, .uv1 = false, .colour = false },
        .{ .skinned = false, .uv1 = false, .colour = true },
        .{ .skinned = false, .uv1 = true, .colour = false },
        .{ .skinned = false, .uv1 = true, .colour = true },
        .{ .skinned = true, .uv1 = false, .colour = false },
        .{ .skinned = true, .uv1 = false, .colour = true },
        .{ .skinned = true, .uv1 = true, .colour = false },
        .{ .skinned = true, .uv1 = true, .colour = true },
    }) |variant| {
        for (gpu.renderer.scene_modes, 0..) |mode, offset| {
            try testing.expectEqual(
                gpu.renderer.sceneVariantIndex(variant) * gpu.renderer.scene_modes.len + offset,
                gpu.renderer.scenePipelineIndex(variant, mode),
            );
        }
    }
}

test "the plan carries the visible prefix to draw and the whole list to bake" {
    // The two lists a frame records, and the only place the split is checked.
    // Everything after the boundary reaches the bake and nothing else.
    const all = [_]gpu.renderer.RecordBatch{ batch(0), batch(2), batch(0), batch(2) };
    const planned = try gpu.renderer.planRecording(ready, .{
        .frame_index = 0,
        .batches = &all,
        .visible = 2,
        .background = .clear,
        .bloom = null,
        .post = .{},
    });

    try testing.expectEqual(@as(usize, 2), planned.batches.len);
    try testing.expectEqual(all.len, planned.all.len);
    try testing.expectEqual(@as(usize, 2), planned.casters[0].len);
    try testing.expectEqual(@as(usize, 2), planned.casters[1].len);
    // All name the caller's storage rather than a copy, and the visible list is
    // the front of the whole one.
    try testing.expectEqual(&all[0], &planned.batches[0]);
    try testing.expectEqual(&all[0], &planned.all[0]);
    try testing.expectEqual(&all[2], &planned.casters[1][0]);
}

test "a cascade's casters are a run of each half, and a run past its half is refused" {
    const all = [_]gpu.renderer.RecordBatch{ batch(0), batch(0), batch(2), batch(0), batch(0) };
    const planned = try gpu.renderer.planRecording(ready, .{
        .frame_index = 0,
        .batches = &all,
        .visible = 3,
        .casters = .{ .visible = 1, .culled = 1 },
        .background = .clear,
        .bloom = null,
        .post = .{},
    });
    try testing.expectEqual(&all[0], &planned.casters[0][0]);
    try testing.expectEqual(@as(usize, 1), planned.casters[0].len);
    try testing.expectEqual(&all[3], &planned.casters[1][0]);
    try testing.expectEqual(@as(usize, 1), planned.casters[1].len);

    try testing.expectError(error.VisibleCountOutOfRange, gpu.renderer.planRecording(ready, .{
        .frame_index = 0,
        .batches = &all,
        .visible = 3,
        .casters = .{ .visible = 0, .culled = 3 },
        .background = .clear,
        .bloom = null,
        .post = .{},
    }));
}

test "the layer rule is checked in the visible prefix and not behind it" {
    // A solid batch after a blended one cannot be composited, so the prefix
    // refuses it. Past the boundary the bake writes depth and blends nothing,
    // and the culled half arrives in whatever order culling left it.
    const behind = [_]gpu.renderer.RecordBatch{ batch(0), batch(2), batch(0) };
    const planned = try gpu.renderer.planRecording(ready, .{
        .frame_index = 0,
        .batches = &behind,
        // Only the first batch is on screen, so the blended-then-solid pair sits
        // entirely in the culled half.
        .visible = 1,
        .background = .clear,
        .bloom = null,
        .post = .{},
    });
    try testing.expectEqual(@as(usize, 1), planned.batches.len);

    // The same list with the boundary moved past the offending pair is refused,
    // which is what says the rule is about the prefix and not about the order
    // the batches happen to be in.
    try testing.expectError(error.SolidBatchAfterBlended, gpu.renderer.planRecording(ready, .{
        .frame_index = 0,
        .batches = &behind,
        .visible = behind.len,
        .background = .clear,
        .bloom = null,
        .post = .{},
    }));
}

test "a culled batch is still checked for what the bake indexes" {
    // The bake reads a material record for every caster and addresses the same
    // instance ring, so being off screen exempts a batch from the layer rule and
    // from nothing else.
    const unconfigured = [_]gpu.renderer.RecordBatch{ batch(0), batch(1) };
    try testing.expectError(error.MaterialNotConfigured, gpu.renderer.planRecording(ready, .{
        .frame_index = 0,
        .batches = &unconfigured,
        .visible = 1,
        .background = .clear,
        .bloom = null,
        .post = .{},
    }));

    var past_the_ring = [_]gpu.renderer.RecordBatch{ batch(0), batch(0) };
    past_the_ring[1].first_instance = 4;
    try testing.expectError(error.InstanceRangeOutOfBounds, gpu.renderer.planRecording(ready, .{
        .frame_index = 0,
        .batches = &past_the_ring,
        .visible = 1,
        .background = .clear,
        .bloom = null,
        .post = .{},
    }));
}

test "the background is placed against the visible count and not the list length" {
    // The background sits between the layers of the pass that draws it, and that
    // pass ends at the boundary. Placing it at the end of the whole list would
    // put it behind batches no camera pass records.
    const solid_then_culled = [_]gpu.renderer.RecordBatch{ batch(0), batch(0), batch(0) };
    const planned = try gpu.renderer.planRecording(ready, .{
        .frame_index = 0,
        .batches = &solid_then_culled,
        .visible = 1,
        .background = .environment,
        .bloom = null,
        .post = .{},
    });
    // One visible solid batch and no blended one, so the background follows it.
    try testing.expectEqual(@as(?usize, 1), planned.background_slot);
}

test "a visible count past the list is refused" {
    const drawn = [_]gpu.renderer.RecordBatch{batch(0)};
    try testing.expectError(error.VisibleCountOutOfRange, gpu.renderer.planRecording(ready, .{
        .frame_index = 0,
        .batches = &drawn,
        .visible = drawn.len + 1,
        .background = .clear,
        .bloom = null,
        .post = .{},
    }));
}

test "a range is checked against the mesh's indices and vertices" {
    // Thirty indices over twelve vertices. Two ranges that tile both exactly,
    // and an empty one at the very end, which draws nothing and reads nothing.
    try gpu.renderer.validateDrawRanges(30, 12, &.{
        .{ .first_index = 0, .index_count = 6, .vertex_offset = 0, .vertex_count = 4 },
        .{ .first_index = 6, .index_count = 24, .vertex_offset = 4, .vertex_count = 8 },
        .{ .first_index = 30, .index_count = 0, .vertex_offset = 12, .vertex_count = 0 },
    });
    try gpu.renderer.validateDrawRanges(0, 0, &.{});

    const past = [_]gpu.renderer.DrawRange{
        // One index past the end.
        .{ .first_index = 25, .index_count = 6, .vertex_offset = 0, .vertex_count = 4 },
        // One vertex past the end.
        .{ .first_index = 0, .index_count = 6, .vertex_offset = 9, .vertex_count = 4 },
        // Before the first vertex.
        .{ .first_index = 0, .index_count = 6, .vertex_offset = -1, .vertex_count = 4 },
        // Sums that wrap in 32 bits. Written as subtractions, they cannot.
        .{ .first_index = std.math.maxInt(u32), .index_count = 2, .vertex_offset = 0, .vertex_count = 4 },
        .{ .first_index = 0, .index_count = 6, .vertex_offset = 4, .vertex_count = std.math.maxInt(u32) },
        // Starting past the last vertex, where the subtraction above would
        // wrap if the start were not tested first.
        .{ .first_index = 0, .index_count = 6, .vertex_offset = 13, .vertex_count = 4 },
        .{ .first_index = 0, .index_count = 6, .vertex_offset = std.math.maxInt(i32), .vertex_count = 4 },
        // Indices drawn over a span of no vertices, starting at the end: every
        // fetch would be past it, whatever the indices hold.
        .{ .first_index = 0, .index_count = 6, .vertex_offset = 12, .vertex_count = 0 },
    };
    for (past) |range|
        try testing.expectError(error.DrawRangeOutOfMesh, gpu.renderer.validateDrawRanges(30, 12, &.{range}));

    // A mesh drawn without indices has nothing for a range to be a window of,
    // whatever the range says.
    try testing.expectError(error.DrawRangeWithoutIndices, gpu.renderer.validateDrawRanges(0, 12, &.{
        .{ .first_index = 0, .index_count = 0, .vertex_offset = 0, .vertex_count = 0 },
    }));
}

// Read for its two counts and nothing else.
var ranged_mesh: gpu.Mesh = undefined;

test "a plan checks the ranges of every batch, the bake's included" {
    ranged_mesh.index_count = 30;
    ranged_mesh.vertex_count = 12;
    const inside = [_]gpu.renderer.DrawRange{
        .{ .first_index = 0, .index_count = 6, .vertex_offset = 0, .vertex_count = 4 },
        .{ .first_index = 6, .index_count = 24, .vertex_offset = 4, .vertex_count = 8 },
    };
    const outside = [_]gpu.renderer.DrawRange{
        .{ .first_index = 0, .index_count = 6, .vertex_offset = 0, .vertex_count = 4 },
        .{ .first_index = 27, .index_count = 6, .vertex_offset = 4, .vertex_count = 8 },
    };

    var drawn = [_]gpu.renderer.RecordBatch{ batch(0), batch(0) };
    drawn[0].mesh = &ranged_mesh;
    drawn[0].ranges = &inside;
    const planned = try gpu.renderer.planRecording(ready, .{
        .frame_index = 0,
        .batches = &drawn,
        .visible = 1,
        .background = .clear,
        .bloom = null,
        .post = .{},
    });
    try testing.expectEqual(@as(usize, 2), planned.batches[0].ranges.len);

    // The second range reaches past the indices. Refused in view, and refused
    // behind the boundary too: the bake draws every batch, ranges and all.
    drawn[0].ranges = &outside;
    try testing.expectError(error.DrawRangeOutOfMesh, gpu.renderer.planRecording(ready, .{
        .frame_index = 0,
        .batches = &drawn,
        .visible = 1,
        .background = .clear,
        .bloom = null,
        .post = .{},
    }));
    drawn[0].ranges = &.{};
    drawn[1].mesh = &ranged_mesh;
    drawn[1].ranges = &outside;
    try testing.expectError(error.DrawRangeOutOfMesh, gpu.renderer.planRecording(ready, .{
        .frame_index = 0,
        .batches = &drawn,
        .visible = 1,
        .background = .clear,
        .bloom = null,
        .post = .{},
    }));
}
