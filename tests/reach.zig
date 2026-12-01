const std = @import("std");
const gpu = @import("lenore-gpu");

// What the compiler would otherwise never look at.
//
// A test reaches only what it calls, and most of this module's surface needs a
// device to call. Referencing a function compiles its body, so this is what
// makes `zig build test` from this directory a real check on the whole module
// rather than on the arithmetic that happens to be host-side.
//
// Proven by breaking a body and watching this fail: without it, `Mesh.bind`
// could be made nonsense and the test step stayed green.
//
// Anything here that gains a test which actually calls it should lose its line.

test "the device-facing surface is compiled" {
    _ = &gpu.atmosphere.AtmospherePass.init;
    _ = &gpu.atmosphere.AtmospherePass.deinit;
    _ = &gpu.atmosphere.AtmospherePass.bound;
    _ = &gpu.atmosphere.AtmospherePass.relight;
    _ = &gpu.atmosphere.AtmospherePass.record;
    _ = &gpu.atmosphere.AtmospherePass.recordReadback;
    _ = &gpu.Renderer.setAtmosphere;
    _ = &gpu.Renderer.relightSky;
    _ = &gpu.Renderer.relightMoon;
    _ = &gpu.Renderer.setMoonMap;
    _ = &gpu.Renderer.setAirglow;
    _ = &gpu.Renderer.recordSky;
    _ = &gpu.Renderer.recordSkyReadback;
    _ = &gpu.motion.create;
    _ = &gpu.motion.writeResult;
    _ = &gpu.timing.GpuTimer.init;
    _ = &gpu.timing.GpuTimer.deinit;
    _ = &gpu.timing.GpuTimer.reset;
    _ = &gpu.timing.GpuTimer.write;
    _ = &gpu.timing.GpuTimer.read;

    // Both need a device and a pipeline created with the capture flag, so
    // nothing here can call them.
    _ = &gpu.pipeline.executables;
    _ = &gpu.pipeline.statistics;

    _ = &gpu.Context.init;
    _ = &gpu.Context.deinit;
    _ = &gpu.Context.deviceName;
    _ = &gpu.Context.waitIdle;
    _ = &gpu.context.validationErrorCount;

    _ = &gpu.Surface.init;
    _ = &gpu.Surface.deinit;

    _ = &gpu.Swapchain.init;
    _ = &gpu.post.beginCleared;
    _ = &gpu.Swapchain.deinit;
    _ = &gpu.Swapchain.recreate;
    _ = &gpu.Swapchain.acquireNextImage;
    _ = &gpu.Swapchain.present;
    _ = &gpu.Swapchain.recordClear;

    _ = &gpu.Frame.init;
    _ = &gpu.Frame.deinit;
    _ = &gpu.Frame.waitForGpu;
    _ = &gpu.Frame.beginCommands;
    _ = &gpu.Frame.submit;

    _ = &gpu.MemoryAllocator.init;
    _ = &gpu.MemoryAllocator.deinit;
    _ = &gpu.MemoryAllocator.allocateBuffer;
    _ = &gpu.MemoryAllocator.allocateOptimalImage;
    _ = &gpu.MemoryAllocator.free;
    _ = &gpu.MemoryAllocator.trim;
    _ = &gpu.MemoryAllocator.liveBlockCount;

    _ = &gpu.acceleration.recordBottomLevel;
    _ = &gpu.acceleration.recordBottomLevelBoxes;
    _ = &gpu.acceleration.recordTopLevel;
    _ = &gpu.acceleration.AccelerationStructure.deinit;
    _ = &gpu.acceleration.AccelerationStructure.deviceAddress;
    _ = &gpu.acceleration.AccelerationStructure.size;
    _ = &gpu.acceleration.PendingBuild.finish;
    _ = &gpu.acceleration.PendingBuild.deinit;

    _ = &gpu.Buffer.init;
    _ = &gpu.Buffer.deinit;
    _ = &gpu.Buffer.upload;
    _ = &gpu.Buffer.uploadAt;
    _ = &gpu.Buffer.mapped;
    _ = &gpu.Buffer.describe;
    _ = &gpu.Buffer.recordCopyFrom;

    const acceleration_bindings = [_]gpu.descriptors.Binding{
        .{
            .slot = 0,
            .name = "scene",
            .kind = .acceleration_structure_khr,
            .stages = .{ .compute_bit = true },
        },
    };
    const AccelerationSets = gpu.descriptors.Sets(&acceleration_bindings);
    _ = &gpu.descriptors.AccelerationSource.one;
    _ = &AccelerationSets.accelerationWrites;
    _ = &AccelerationSets.writeAccelerationStructures;

    _ = &gpu.Image.init;
    _ = &gpu.Image.deinit;
    _ = &gpu.Image.recordLayoutTransition;
    _ = &gpu.Image.recordCopyFrom;
    _ = &gpu.Image.createLayerView;

    _ = &gpu.StagingPool.init;
    _ = &gpu.StagingPool.deinit;
    _ = &gpu.StagingPool.reserve;
    _ = &gpu.StagingPool.recycle;
    _ = &gpu.StagingPool.blockCount;
    _ = &gpu.StagingPool.residentBytes;
    _ = &gpu.StagingPool.blockCapacity;

    _ = &gpu.Transfer.begin;
    _ = &gpu.Transfer.deinit;
    _ = &gpu.Transfer.reserve;
    _ = &gpu.Transfer.flush;
    _ = &gpu.Transfer.finish;
    _ = &gpu.Transfer.commandBuffer;
    _ = &gpu.Transfer.abandoned;

    _ = &gpu.TextureCache.init;
    _ = &gpu.TextureCache.deinit;
    _ = &gpu.TextureCache.count;
    // Releasing routes an image into the frame ring and falls back to a drain,
    // both of which are device calls. Nothing else in this module's own suite
    // compiles either path.
    _ = &gpu.TextureCache.release;
    _ = &gpu.TextureCache.pin;

    // `Retirement` itself is tested against a value that needs no device, so
    // what is left here is the concrete union: every variant destroys through a
    // device, and the dispatch is compiled nowhere else in this suite. A variant
    // added without a `deinit` fails at this line.
    _ = &gpu.retirement.Resource.deinit;
    _ = &gpu.retirement.ResourceRetirement.init;
    _ = &gpu.retirement.ResourceRetirement.deinit;
    _ = &gpu.retirement.ResourceRetirement.beginFrame;
    _ = &gpu.retirement.ResourceRetirement.retire;
    // The degradation the two release paths share. Its fallback drains a device,
    // so nothing host-side reaches it.
    _ = &gpu.retirement.retireOrDestroy;

    _ = &gpu.sampler.SamplerCache.init;
    _ = &gpu.sampler.SamplerCache.deinit;
    _ = &gpu.sampler.SamplerCache.get;
    _ = &gpu.sampler.SamplerCache.count;

    _ = &gpu.materials.MaterialStorage.init;
    _ = &gpu.materials.MaterialStorage.deinit;
    _ = &gpu.materials.MaterialStorage.upload;
    _ = &gpu.materials.MaterialStorage.byteSize;
    _ = &gpu.materials.MaterialStorage.descriptor;

    _ = &gpu.Mesh.deinit;
    _ = &gpu.Mesh.bind;
    _ = &gpu.Mesh.draw;

    _ = &gpu.Renderer.beginPost;
    _ = &gpu.Renderer.endPost;

    _ = &gpu.ui.UiPass.init;
    _ = &gpu.ui.UiPass.deinit;
    _ = &gpu.ui.UiPass.storage;
    _ = &gpu.ui.UiPass.record;
    _ = &gpu.ui.Registry.init;
    _ = &gpu.ui.Registry.deinit;
    _ = &gpu.ui.Registry.add;
    _ = &gpu.ui.Registry.remove;
    _ = &gpu.ui.Registry.resolve;
    _ = &gpu.ui.Registry.count;

    _ = &gpu.morph.MorphPass.init;
    _ = &gpu.morph.MorphPass.deinit;
    _ = &gpu.morph.MorphPass.register;
    _ = &gpu.morph.MorphPass.registrationCount;
    _ = &gpu.morph.MorphPass.reset;
    _ = &gpu.morph.MorphPass.writeWeights;
    _ = &gpu.morph.MorphPass.vertexSource;
    _ = &gpu.morph.MorphPass.record;
    _ = &gpu.morph.MorphPass.descriptorSetLayout;

    _ = &gpu.probes.ProbeField.init;
    _ = &gpu.probes.ProbeField.deinit;
    _ = &gpu.probes.ProbeField.settle;
    _ = &gpu.probes.ProbeField.inspectRays;
    _ = &gpu.probes.ProbeField.inspectCoefficients;
    _ = &gpu.probes.ProbeField.prepare;
    _ = &gpu.probes.ProbeField.abandon;
    _ = &gpu.probes.ProbeField.recordPreparation;
    _ = &gpu.probes.ProbeField.recordShown;
    _ = &gpu.probes.ProbeField.shBuffer;
    _ = &gpu.probes.ProbeField.momentBuffer;

    _ = &gpu.screen_shadow.ScreenShadowPass.init;
    _ = &gpu.screen_shadow.ScreenShadowPass.deinit;
    _ = &gpu.screen_shadow.ScreenShadowPass.recreate;
    _ = &gpu.screen_shadow.ScreenShadowPass.record;
    _ = &gpu.screen_shadow.ScreenShadowPass.writeResult;
    _ = &gpu.frame3d.Targets.init;
    _ = &gpu.frame3d.Targets.deinit;
    _ = &gpu.frame3d.Targets.resize;
    _ = &gpu.frame3d.Targets.colourFormat;
    _ = &gpu.frame3d.Targets.mainFormats;
    _ = &gpu.frame3d.Targets.depthFormat;
    _ = &gpu.frame3d.FrameSet.init;
    _ = &gpu.frame3d.FrameSet.deinit;
    _ = &gpu.frame3d.FrameSet.capacity;
    _ = &gpu.frame3d.FrameSet.update;
    _ = &gpu.frame3d.FrameSet.dynamicOffsets;
    _ = &gpu.frame3d.FrameSet.bind;
    _ = &gpu.frame3d.FrameSet.layout;
    _ = &gpu.frame3d.Materials.init;
    _ = &gpu.frame3d.Materials.deinit;
    _ = &gpu.frame3d.Materials.setBuffer;
    _ = &gpu.frame3d.Materials.setTextures;
    _ = &gpu.frame3d.Materials.clear;
    _ = &gpu.frame3d.Materials.mode;
    _ = &gpu.frame3d.Materials.masked;
    _ = &gpu.frame3d.Materials.arraySet;
    _ = &gpu.frame3d.Materials.textureSet;
    _ = &gpu.frame3d.Materials.arrayLayout;
    _ = &gpu.frame3d.Materials.textureLayout;
    _ = &gpu.frame3d.ShadowMap.init;
    _ = &gpu.frame3d.ShadowMap.deinit;
    _ = &gpu.frame3d.ShadowMap.record;
    _ = &gpu.frame3d.ShadowMap.set;
    _ = &gpu.frame3d.ShadowMap.setLayout;
    _ = &gpu.frame3d.Opaque.init;
    _ = &gpu.frame3d.Opaque.deinit;
    _ = &gpu.frame3d.Opaque.begin;
    _ = &gpu.frame3d.Opaque.record;
    _ = &gpu.frame3d.Opaque.end;
    _ = &gpu.frame3d.Transparent.init;
    _ = &gpu.frame3d.Transparent.deinit;
    _ = &gpu.frame3d.Transparent.record;
    _ = &gpu.frame3d.Frame.init;
    _ = &gpu.frame3d.Frame.deinit;
    _ = &gpu.frame3d.Frame.resize;
    _ = &gpu.frame3d.Frame.setMaterialBuffer;
    _ = &gpu.frame3d.Frame.setMaterialTextures;
    _ = &gpu.frame3d.Frame.clearMaterials;
    _ = &gpu.frame3d.Frame.update;
    _ = &gpu.frame3d.Frame.recordShadow;
    _ = &gpu.frame3d.Frame.recordShadowMoving;
    _ = &gpu.frame3d.Frame.shadowReady;
    _ = &gpu.frame3d.Frame.recordOverhead;
    _ = &gpu.frame3d.Frame.recordOverheadMoving;
    _ = &gpu.frame3d.Frame.beginGlaze;
    _ = &gpu.frame3d.Frame.endGlaze;
    _ = &gpu.frame3d.Glaze.set;
    _ = &gpu.frame3d.Glaze.setLayout;
    _ = &gpu.frame3d.Frame.overheadReady;
    _ = &gpu.frame3d.Frame.recordMain;
    _ = &gpu.frame3d.Frame.endMain;
    _ = &gpu.frame3d.Frame.beginOutput;
    _ = &gpu.frame3d.Frame.endOutput;
    _ = &gpu.frame3d.Frame.colourTarget;
    _ = &gpu.Renderer.recordScreenShadow;
    _ = &gpu.ao.AoPass.init;
    _ = &gpu.ao.AoPass.deinit;
    _ = &gpu.ao.AoPass.recreate;
    _ = &gpu.ao.AoPass.recordEstimate;
    _ = &gpu.ao.AoPass.recordBlur;
    _ = &gpu.ao.AoPass.recordClear;
    _ = &gpu.temporal.TemporalPass.init;
    _ = &gpu.temporal.TemporalPass.deinit;
    _ = &gpu.temporal.TemporalPass.recreate;
    _ = &gpu.temporal.TemporalPass.record;
    _ = &gpu.ao.AoPass.resultView;
    _ = &gpu.ao.AoPass.resultSampler;
    _ = &gpu.probe_light.ProbeLightPass.init;
    _ = &gpu.probe_light.ProbeLightPass.deinit;
    _ = &gpu.probe_light.ProbeLightPass.recreate;
    _ = &gpu.probe_light.ProbeLightPass.record;
    _ = &gpu.probe_light.ProbeLightPass.recordClear;
    _ = &gpu.probe_light.ProbeLightPass.setField;
    _ = &gpu.probe_light.ProbeLightPass.writeResults;
    _ = &gpu.clouds.CloudPass.init;
    _ = &gpu.clouds.CloudPass.deinit;
    _ = &gpu.clouds.CloudPass.recreate;
    _ = &gpu.clouds.CloudPass.recordMarch;
    _ = &gpu.clouds.CloudPass.recordShadow;
    _ = &gpu.clouds.writeShadow;
    _ = &gpu.clouds.CloudPass.recordResolve;
    _ = &gpu.clouds.CloudPass.recordClear;
    _ = &gpu.clouds.CloudPass.writeResult;

    _ = &gpu.shadow.ShadowPass.init;
    _ = &gpu.shadow.ShadowPass.deinit;
    _ = &gpu.shadow.ShadowPass.descriptorSetLayout;
    _ = &gpu.shadow.ShadowPass.descriptorSet;
    _ = &gpu.shadow.ShadowPass.mapSize;
    _ = &gpu.shadow.ShadowPass.pipelineFor;
    _ = &gpu.shadow.ShadowPass.begin;
    _ = &gpu.shadow.ShadowPass.end;
    _ = &gpu.shadow.ShadowPass.localMapSize;
    _ = &gpu.shadow.ShadowPass.localLayers;
    _ = &gpu.shadow.ShadowPass.beginLocal;
    _ = &gpu.shadow.ShadowPass.beginLayer;
    _ = &gpu.shadow.ShadowPass.endLayer;
    _ = &gpu.shadow.ShadowPass.endLocal;

    _ = &gpu.sky.record;

    _ = &gpu.meter.MeterPass.init;
    _ = &gpu.meter.MeterPass.deinit;
    _ = &gpu.meter.MeterPass.recreate;
    _ = &gpu.meter.MeterPass.record;
    _ = &gpu.meter.MeterPass.read;

    _ = &gpu.bloom.BloomPass.init;
    _ = &gpu.bloom.BloomPass.deinit;
    _ = &gpu.bloom.BloomPass.recreate;
    _ = &gpu.bloom.BloomPass.record;
    _ = &gpu.bloom.BloomPass.levelCount;
    _ = &gpu.bloom.BloomPass.compositeView;
    _ = &gpu.bloom.BloomPass.compositeSampler;
    _ = &gpu.overlay_glow.OverlayGlow.init;
    _ = &gpu.overlay_glow.OverlayGlow.deinit;
    _ = &gpu.overlay_glow.OverlayGlow.recreate;
    _ = &gpu.overlay_glow.OverlayGlow.targetExtent;
    _ = &gpu.overlay_glow.OverlayGlow.begin;
    _ = &gpu.overlay_glow.OverlayGlow.end;

    _ = &gpu.upload.Batch.begin;
    _ = &gpu.upload.Batch.deinit;
    _ = &gpu.upload.Batch.addTextureSet;
    _ = &gpu.upload.Batch.finish;

    // The generic entry points, through the callers below. See why there.
    _ = &reachMeshInit;
    _ = &reachHostWrittenMesh;
    _ = &reachAddMesh;
    _ = &reachAddTexture;

    _ = &gpu.resources.ResourceStorage.deinit;
    _ = &gpu.resources.ResourceStorage.mesh;
    _ = &gpu.resources.ResourceStorage.textureSet;
    _ = &gpu.resources.ResourceStorage.meshCount;
    _ = &gpu.resources.ResourceStorage.textureSetCount;

    _ = &gpu.commands.OneShotPool.init;
    _ = &gpu.commands.OneShotPool.deinit;
    _ = &gpu.commands.beginOneShot;
    _ = &gpu.commands.submitOneShotAndWait;

    _ = &gpu.Renderer.bindSceneExtra;
    _ = &gpu.Renderer.init;
    _ = &gpu.Renderer.deinit;
    _ = &gpu.Renderer.resize;
    _ = &gpu.Renderer.update;
    _ = &gpu.Renderer.plan;
    // The frame's stages, in the order they are recorded. Named one by one and
    // not through a whole-frame entry point, because there is no longer one:
    // composition sequences them.
    _ = &gpu.Renderer.recordShadowBake;
    _ = &gpu.Renderer.recordLocalShadowBake;
    _ = &gpu.Renderer.beginDepthPrepass;
    _ = &gpu.Renderer.recordDepthPrepass;
    _ = &gpu.Renderer.endDepthPrepass;
    _ = &gpu.Renderer.recordOcclusionEstimate;
    _ = &gpu.Renderer.recordOcclusionBlur;
    _ = &gpu.Renderer.recordCloudMarch;
    _ = &gpu.Renderer.recordCloudShadow;
    _ = &gpu.Renderer.recordCloudResolve;
    _ = &gpu.Renderer.setCloudLayer;
    _ = &gpu.Renderer.recordTemporal;
    _ = &gpu.Renderer.resetTemporalHistory;
    _ = &gpu.Renderer.temporalImages;
    _ = &gpu.Renderer.beginMain;
    _ = &gpu.Renderer.recordScene;
    _ = &gpu.Renderer.endMain;
    _ = &gpu.Renderer.recordBloom;
    _ = &gpu.Renderer.recordMeter;
    _ = &gpu.Renderer.meterCells;
    _ = &gpu.Renderer.probeInspection;
    _ = &gpu.Renderer.recordProbeLight;
    _ = &gpu.probe_light.ProbeLightPass.readInspection;
    _ = &gpu.Renderer.recordPost;
    _ = &gpu.Renderer.setMaterialBuffer;
    _ = &gpu.Renderer.setEnvironment;
    _ = &gpu.Renderer.setLightmap;
    _ = &gpu.Renderer.setClouds;
    _ = &gpu.Renderer.setHighClouds;
    _ = &gpu.Renderer.setStars;
    _ = &gpu.Renderer.setStarMap;
    _ = &gpu.star_field.Field.init;
    _ = &gpu.star_field.Field.deinit;
    _ = &gpu.Renderer.setProbeField;
    _ = &gpu.Renderer.setMaterialTextures;
    _ = &gpu.Renderer.clearMaterials;
    _ = &gpu.Renderer.shadowBakes;
    _ = &gpu.Renderer.backgroundDraws;
    _ = &gpu.Renderer.shadowMapSize;
    _ = &gpu.Renderer.localShadowBakes;
    _ = &gpu.Renderer.localShadowMapSize;
    _ = &gpu.Renderer.localShadowLayers;
    _ = &gpu.Renderer.targetExtent;
    _ = &gpu.Renderer.mainPassTarget;
    _ = &gpu.Renderer.mainPassFormats;

    _ = &gpu.attachment.createHdr;
    _ = &gpu.attachment.createDepth;

    _ = &gpu.Swapchain.currentExtent;
    _ = &gpu.Swapchain.matchesExtent;
    _ = &gpu.Swapchain.renderFinishedSemaphore;
    _ = &gpu.TextureCache.acquireKtx2;
    _ = &gpu.environment.Environment.neutral;
    _ = &gpu.environment.write;
    _ = &gpu.lightmap.Lightmap.none;
    _ = &gpu.lightmap.Lightmap.scalar;
    _ = &gpu.resources.ResourceStorage.removeMesh;
    _ = &gpu.resources.ResourceStorage.removeTextureSet;
    _ = &gpu.memory.Allocation.mappedBytes;
    _ = &gpu.image.LayoutTransition.toShaderRead;
    _ = &gpu.image.mipExtent;
}

// Taking the address of a generic function does not instantiate it, so a line
// for one in the list above compiles nothing. Proven the same way as the rest of
// this file: with `addMesh` listed there and nothing else calling it, its body
// was made nonsense and `zig build test` stayed green.
//
// A caller fixes the comptime arguments, and compiling the caller is what
// compiles the instantiation. One instantiation per function is enough for what
// this file checks, which is that the body is analysed at all.

fn reachMeshInit(
    context: *const gpu.Context,
    memory_allocator: *gpu.MemoryAllocator,
    transfer: *gpu.Transfer,
    upload: gpu.mesh.Upload(u32),
) !gpu.Mesh {
    return gpu.Mesh.init(u32, context, memory_allocator, transfer, upload);
}

fn reachHostWrittenMesh(
    context: *const gpu.Context,
    memory_allocator: *gpu.MemoryAllocator,
    request: gpu.mesh.HostWritten,
) !gpu.Mesh {
    return gpu.Mesh.initHostWritten(u16, context, memory_allocator, request);
}

fn reachAddMesh(batch: *gpu.upload.Batch, upload: gpu.mesh.Upload(u32)) !gpu.resources.MeshHandle {
    return batch.addMesh(u32, upload);
}

fn reachAddTexture(batch: *gpu.upload.Batch, request: gpu.upload.TextureRequest) !gpu.texture_cache.Bound {
    return batch.addTexture(.base_colour, request);
}

// The pipeline table. Every method creates or destroys device objects, and the
// examples that use it are built from the umbrella rather than from here.
test "the shader effect table is compiled" {
    const Table = gpu.effect.ShaderEffect(.{
        .modules = .{"only"},
        .layouts = .{"only"},
        .pipelines = .{
            .step = gpu.effect.Spec{ .module = "only", .layout = "only", .stage = .{
                .compute = "computeMain",
            } },
            .present = gpu.effect.Spec{ .module = "only", .layout = "only", .stage = .{ .graphics = .{
                .vertex = "vertexMain",
                .fragment = "fragmentMain",
                .mode = .background,
                .culling = .{ .fixed = .{} },
            } } },
        },
    });
    _ = &Table.init;
    _ = &Table.deinit;
    _ = &Table.get;
    _ = &Table.layoutFor;
}

// An application pass in the 3D frame. Every method creates, destroys or
// records device work. Both targets and a pass's own set are named, so the
// formats switch and the set resolution are analysed in full.
test "the application pass table is compiled" {
    const Constants = extern struct { tint: [4]f32 };
    inline for (.{ gpu.frame3d.PassTarget.main, gpu.frame3d.PassTarget.glaze }) |target| {
        const Pass = gpu.frame3d.Pass(.{
            .target = target,
            .sets = .{ .frame, .overhead, .application, .glaze, .shadow },
            .push_constants = Constants,
            .pipelines = .{
                .draw = gpu.effect.Spec{ .stage = .{ .graphics = .{
                    .vertex = "vertexMain",
                    .fragment = "fragmentMain",
                    .mode = .overlay,
                    .culling = .{ .fixed = .{} },
                } } },
            },
        });
        // `bind` and `push` take the pipeline's name at comptime, so they are
        // generic and a reference compiles neither body: these calls do.
        const Reach = struct {
            fn record(pass: *const Pass, context: *const gpu.Context, commands: gpu.vk.CommandBuffer, frame: *const gpu.frame3d.Frame, set: gpu.vk.DescriptorSet) void {
                pass.bind(context, commands, .draw, frame, 0, .{set});
                pass.push(context, commands, .draw, &.{ .tint = @splat(0) });
            }
        };
        _ = &Pass.init;
        _ = &Pass.deinit;
        _ = &Reach.record;
    }
}
