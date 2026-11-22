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
    _ = &gpu.AtmospherePass.init;
    _ = &gpu.AtmospherePass.deinit;
    _ = &gpu.AtmospherePass.bound;
    _ = &gpu.AtmospherePass.relight;
    _ = &gpu.AtmospherePass.record;
    _ = &gpu.AtmospherePass.recordReadback;
    _ = &gpu.Renderer.setAtmosphere;
    _ = &gpu.Renderer.relightSky;
    _ = &gpu.Renderer.relightMoon;
    _ = &gpu.Renderer.setMoonMap;
    _ = &gpu.Renderer.setAirglow;
    _ = &gpu.Renderer.recordSky;
    _ = &gpu.Renderer.recordSkyReadback;
    _ = &gpu.Motion.create;
    _ = &gpu.Motion.writeResult;
    _ = &gpu.GpuTimer.init;
    _ = &gpu.GpuTimer.deinit;
    _ = &gpu.GpuTimer.reset;
    _ = &gpu.GpuTimer.write;
    _ = &gpu.GpuTimer.read;

    // Both need a device and a pipeline created with the capture flag, so
    // nothing here can call them.
    _ = &gpu.pipelineExecutables;
    _ = &gpu.pipelineStatistics;

    _ = &gpu.Context.init;
    _ = &gpu.Context.deinit;
    _ = &gpu.Context.deviceName;
    _ = &gpu.Context.waitIdle;
    _ = &gpu.validationErrorCount;

    _ = &gpu.Surface.init;
    _ = &gpu.Surface.deinit;

    _ = &gpu.Swapchain.init;
    _ = &gpu.PostPass.beginCleared;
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

    _ = &gpu.recordBottomLevelAcceleration;
    _ = &gpu.recordBottomLevelAccelerationBoxes;
    _ = &gpu.recordTopLevelAcceleration;
    _ = &gpu.AccelerationStructure.deinit;
    _ = &gpu.AccelerationStructure.deviceAddress;
    _ = &gpu.AccelerationStructure.size;
    _ = &gpu.PendingAccelerationBuild.finish;
    _ = &gpu.PendingAccelerationBuild.deinit;

    _ = &gpu.Buffer.init;
    _ = &gpu.Buffer.deinit;
    _ = &gpu.Buffer.upload;
    _ = &gpu.Buffer.uploadAt;
    _ = &gpu.Buffer.mapped;
    _ = &gpu.Buffer.describe;
    _ = &gpu.Buffer.recordCopyFrom;

    const acceleration_bindings = [_]gpu.DescriptorBinding{
        .{
            .slot = 0,
            .name = "scene",
            .kind = .acceleration_structure_khr,
            .stages = .{ .compute_bit = true },
        },
    };
    const AccelerationSets = gpu.DescriptorSets(&acceleration_bindings);
    _ = &gpu.DescriptorAccelerationSource.one;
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
    _ = &gpu.RetiredResource.deinit;
    _ = &gpu.ResourceRetirement.init;
    _ = &gpu.ResourceRetirement.deinit;
    _ = &gpu.ResourceRetirement.beginFrame;
    _ = &gpu.ResourceRetirement.retire;
    // The degradation the two release paths share. Its fallback drains a device,
    // so nothing host-side reaches it.
    _ = &gpu.retireOrDestroy;

    _ = &gpu.SamplerCache.init;
    _ = &gpu.SamplerCache.deinit;
    _ = &gpu.SamplerCache.get;
    _ = &gpu.SamplerCache.count;

    _ = &gpu.MaterialStorage.init;
    _ = &gpu.MaterialStorage.deinit;
    _ = &gpu.MaterialStorage.upload;
    _ = &gpu.MaterialStorage.byteSize;
    _ = &gpu.MaterialStorage.descriptor;

    _ = &gpu.Mesh.deinit;
    _ = &gpu.Mesh.bind;
    _ = &gpu.Mesh.draw;

    _ = &gpu.Renderer.beginPost;
    _ = &gpu.Renderer.endPost;

    _ = &gpu.UiPass.init;
    _ = &gpu.UiPass.deinit;
    _ = &gpu.UiPass.storage;
    _ = &gpu.UiPass.record;
    _ = &gpu.UiRegistry.init;
    _ = &gpu.UiRegistry.deinit;
    _ = &gpu.UiRegistry.add;
    _ = &gpu.UiRegistry.remove;
    _ = &gpu.UiRegistry.resolve;
    _ = &gpu.UiRegistry.count;

    _ = &gpu.MorphPass.init;
    _ = &gpu.MorphPass.deinit;
    _ = &gpu.MorphPass.register;
    _ = &gpu.MorphPass.registrationCount;
    _ = &gpu.MorphPass.reset;
    _ = &gpu.MorphPass.writeWeights;
    _ = &gpu.MorphPass.vertexSource;
    _ = &gpu.MorphPass.record;
    _ = &gpu.MorphPass.descriptorSetLayout;

    _ = &gpu.ProbeField.init;
    _ = &gpu.ProbeField.deinit;
    _ = &gpu.ProbeField.settle;
    _ = &gpu.ProbeField.inspectRays;
    _ = &gpu.ProbeField.inspectCoefficients;
    _ = &gpu.ProbeField.prepare;
    _ = &gpu.ProbeField.abandon;
    _ = &gpu.ProbeField.recordPreparation;
    _ = &gpu.ProbeField.recordShown;
    _ = &gpu.ProbeField.shBuffer;
    _ = &gpu.ProbeField.momentBuffer;

    _ = &gpu.ScreenShadowPass.init;
    _ = &gpu.ScreenShadowPass.deinit;
    _ = &gpu.ScreenShadowPass.recreate;
    _ = &gpu.ScreenShadowPass.record;
    _ = &gpu.ScreenShadowPass.writeResult;
    _ = &gpu.Frame3D.Targets.init;
    _ = &gpu.Frame3D.Targets.deinit;
    _ = &gpu.Frame3D.Targets.resize;
    _ = &gpu.Frame3D.Targets.colourFormat;
    _ = &gpu.Frame3D.Targets.mainFormats;
    _ = &gpu.Frame3D.Targets.depthFormat;
    _ = &gpu.Frame3D.FrameSet.init;
    _ = &gpu.Frame3D.FrameSet.deinit;
    _ = &gpu.Frame3D.FrameSet.capacity;
    _ = &gpu.Frame3D.FrameSet.update;
    _ = &gpu.Frame3D.FrameSet.dynamicOffsets;
    _ = &gpu.Frame3D.FrameSet.bind;
    _ = &gpu.Frame3D.FrameSet.layout;
    _ = &gpu.Frame3D.Materials.init;
    _ = &gpu.Frame3D.Materials.deinit;
    _ = &gpu.Frame3D.Materials.setBuffer;
    _ = &gpu.Frame3D.Materials.setTextures;
    _ = &gpu.Frame3D.Materials.clear;
    _ = &gpu.Frame3D.Materials.mode;
    _ = &gpu.Frame3D.Materials.masked;
    _ = &gpu.Frame3D.Materials.arraySet;
    _ = &gpu.Frame3D.Materials.textureSet;
    _ = &gpu.Frame3D.Materials.arrayLayout;
    _ = &gpu.Frame3D.Materials.textureLayout;
    _ = &gpu.Frame3D.ShadowMap.init;
    _ = &gpu.Frame3D.ShadowMap.deinit;
    _ = &gpu.Frame3D.ShadowMap.record;
    _ = &gpu.Frame3D.ShadowMap.set;
    _ = &gpu.Frame3D.ShadowMap.setLayout;
    _ = &gpu.Frame3D.Opaque.init;
    _ = &gpu.Frame3D.Opaque.deinit;
    _ = &gpu.Frame3D.Opaque.begin;
    _ = &gpu.Frame3D.Opaque.record;
    _ = &gpu.Frame3D.Opaque.end;
    _ = &gpu.Frame3D.Transparent.init;
    _ = &gpu.Frame3D.Transparent.deinit;
    _ = &gpu.Frame3D.Transparent.record;
    _ = &gpu.Frame3D.Frame.init;
    _ = &gpu.Frame3D.Frame.deinit;
    _ = &gpu.Frame3D.Frame.resize;
    _ = &gpu.Frame3D.Frame.setMaterialBuffer;
    _ = &gpu.Frame3D.Frame.setMaterialTextures;
    _ = &gpu.Frame3D.Frame.clearMaterials;
    _ = &gpu.Frame3D.Frame.update;
    _ = &gpu.Frame3D.Frame.recordShadow;
    _ = &gpu.Frame3D.Frame.recordShadowMoving;
    _ = &gpu.Frame3D.Frame.shadowReady;
    _ = &gpu.Frame3D.Frame.recordOverhead;
    _ = &gpu.Frame3D.Frame.recordOverheadMoving;
    _ = &gpu.Frame3D.Frame.beginGlaze;
    _ = &gpu.Frame3D.Frame.endGlaze;
    _ = &gpu.Frame3D.Glaze.set;
    _ = &gpu.Frame3D.Glaze.setLayout;
    _ = &gpu.Frame3D.Frame.overheadReady;
    _ = &gpu.Frame3D.Frame.recordMain;
    _ = &gpu.Frame3D.Frame.endMain;
    _ = &gpu.Frame3D.Frame.beginOutput;
    _ = &gpu.Frame3D.Frame.endOutput;
    _ = &gpu.Frame3D.Frame.colourTarget;
    _ = &gpu.Renderer.recordScreenShadow;
    _ = &gpu.AoPass.init;
    _ = &gpu.AoPass.deinit;
    _ = &gpu.AoPass.recreate;
    _ = &gpu.AoPass.recordEstimate;
    _ = &gpu.AoPass.recordBlur;
    _ = &gpu.AoPass.recordClear;
    _ = &gpu.TemporalPass.init;
    _ = &gpu.TemporalPass.deinit;
    _ = &gpu.TemporalPass.recreate;
    _ = &gpu.TemporalPass.record;
    _ = &gpu.AoPass.resultView;
    _ = &gpu.AoPass.resultSampler;
    _ = &gpu.ProbeLight.ProbeLightPass.init;
    _ = &gpu.ProbeLight.ProbeLightPass.deinit;
    _ = &gpu.ProbeLight.ProbeLightPass.recreate;
    _ = &gpu.ProbeLight.ProbeLightPass.record;
    _ = &gpu.ProbeLight.ProbeLightPass.recordClear;
    _ = &gpu.ProbeLight.ProbeLightPass.setField;
    _ = &gpu.ProbeLight.ProbeLightPass.writeResults;
    _ = &gpu.CloudPass.CloudPass.init;
    _ = &gpu.CloudPass.CloudPass.deinit;
    _ = &gpu.CloudPass.CloudPass.recreate;
    _ = &gpu.CloudPass.CloudPass.recordMarch;
    _ = &gpu.CloudPass.CloudPass.recordShadow;
    _ = &gpu.CloudPass.writeShadow;
    _ = &gpu.CloudPass.CloudPass.recordResolve;
    _ = &gpu.CloudPass.CloudPass.recordClear;
    _ = &gpu.CloudPass.CloudPass.writeResult;

    _ = &gpu.ShadowPass.init;
    _ = &gpu.ShadowPass.deinit;
    _ = &gpu.ShadowPass.descriptorSetLayout;
    _ = &gpu.ShadowPass.descriptorSet;
    _ = &gpu.ShadowPass.mapSize;
    _ = &gpu.ShadowPass.pipelineFor;
    _ = &gpu.ShadowPass.begin;
    _ = &gpu.ShadowPass.end;
    _ = &gpu.ShadowPass.localMapSize;
    _ = &gpu.ShadowPass.localLayers;
    _ = &gpu.ShadowPass.beginLocal;
    _ = &gpu.ShadowPass.beginLayer;
    _ = &gpu.ShadowPass.endLayer;
    _ = &gpu.ShadowPass.endLocal;

    _ = &gpu.Sky.record;

    _ = &gpu.MeterPass.init;
    _ = &gpu.MeterPass.deinit;
    _ = &gpu.MeterPass.recreate;
    _ = &gpu.MeterPass.record;
    _ = &gpu.MeterPass.read;

    _ = &gpu.BloomPass.init;
    _ = &gpu.BloomPass.deinit;
    _ = &gpu.BloomPass.recreate;
    _ = &gpu.BloomPass.record;
    _ = &gpu.BloomPass.levelCount;
    _ = &gpu.BloomPass.compositeView;
    _ = &gpu.BloomPass.compositeSampler;
    _ = &gpu.OverlayGlow.init;
    _ = &gpu.OverlayGlow.deinit;
    _ = &gpu.OverlayGlow.recreate;
    _ = &gpu.OverlayGlow.targetExtent;
    _ = &gpu.OverlayGlow.begin;
    _ = &gpu.OverlayGlow.end;

    _ = &gpu.UploadBatch.begin;
    _ = &gpu.UploadBatch.deinit;
    _ = &gpu.UploadBatch.addTextureSet;
    _ = &gpu.UploadBatch.finish;

    // The generic entry points, through the callers below. See why there.
    _ = &reachMeshInit;
    _ = &reachHostWrittenMesh;
    _ = &reachAddMesh;
    _ = &reachAddTexture;

    _ = &gpu.ResourceStorage.deinit;
    _ = &gpu.ResourceStorage.mesh;
    _ = &gpu.ResourceStorage.textureSet;
    _ = &gpu.ResourceStorage.meshCount;
    _ = &gpu.ResourceStorage.textureSetCount;

    _ = &gpu.OneShotPool.init;
    _ = &gpu.OneShotPool.deinit;
    _ = &gpu.beginOneShot;
    _ = &gpu.submitOneShotAndWait;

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
    _ = &gpu.ProbeLight.ProbeLightPass.readInspection;
    _ = &gpu.Renderer.recordPost;
    _ = &gpu.Renderer.setMaterialBuffer;
    _ = &gpu.Renderer.setEnvironment;
    _ = &gpu.Renderer.setLightmap;
    _ = &gpu.Renderer.setClouds;
    _ = &gpu.Renderer.setHighClouds;
    _ = &gpu.Renderer.setStars;
    _ = &gpu.Renderer.setStarMap;
    _ = &gpu.StarField.init;
    _ = &gpu.StarField.deinit;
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

    _ = &gpu.Attachment.createHdr;
    _ = &gpu.Attachment.createDepth;

    _ = &gpu.Swapchain.currentExtent;
    _ = &gpu.Swapchain.matchesExtent;
    _ = &gpu.Swapchain.renderFinishedSemaphore;
    _ = &gpu.TextureCache.acquireKtx2;
    _ = &gpu.Environment.neutral;
    _ = &gpu.writeEnvironment;
    _ = &gpu.Lightmap.none;
    _ = &gpu.Lightmap.scalar;
    _ = &gpu.ResourceStorage.removeMesh;
    _ = &gpu.ResourceStorage.removeTextureSet;
    _ = &gpu.MemoryAllocation.mappedBytes;
    _ = &gpu.LayoutTransition.toShaderRead;
    _ = &gpu.mipExtent;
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
    upload: gpu.MeshUpload(u32),
) !gpu.Mesh {
    return gpu.Mesh.init(u32, context, memory_allocator, transfer, upload);
}

fn reachHostWrittenMesh(
    context: *const gpu.Context,
    memory_allocator: *gpu.MemoryAllocator,
    request: gpu.MeshHostWritten,
) !gpu.Mesh {
    return gpu.Mesh.initHostWritten(u16, context, memory_allocator, request);
}

fn reachAddMesh(batch: *gpu.UploadBatch, upload: gpu.MeshUpload(u32)) !gpu.MeshHandle {
    return batch.addMesh(u32, upload);
}

fn reachAddTexture(batch: *gpu.UploadBatch, request: gpu.TextureRequest) !gpu.BoundTexture {
    return batch.addTexture(.base_colour, request);
}

// The pipeline table. Every method creates or destroys device objects, and the
// examples that use it are built from the umbrella rather than from here.
test "the shader effect table is compiled" {
    const Table = gpu.ShaderEffect(.{
        .modules = .{"only"},
        .layouts = .{"only"},
        .pipelines = .{
            .step = gpu.ShaderEffectSpec{ .module = "only", .layout = "only", .stage = .{
                .compute = "computeMain",
            } },
            .present = gpu.ShaderEffectSpec{ .module = "only", .layout = "only", .stage = .{ .graphics = .{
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
