const acceleration = @import("object/acceleration.zig");
const attachment = @import("pass/attachment.zig");
const buffer = @import("object/buffer.zig");
const commands = @import("device/commands.zig");
const context = @import("device/context.zig");
const descriptors = @import("binding/descriptors.zig");
const effect = @import("binding/effect.zig");
const frame = @import("device/frame.zig");
const frame_set = @import("binding/frame_set.zig");
const image = @import("object/image.zig");
const ktx2 = @import("object/ktx2.zig");
const materials = @import("binding/materials.zig");
const memory = @import("memory/allocator.zig");
const mesh = @import("object/mesh.zig");
const morph = @import("pass/morph.zig");
const vertex = @import("object/vertex.zig");
const pass = @import("pass/scene.zig");
const pipeline = @import("binding/pipeline.zig");
const timing = @import("device/timing.zig");
const per_frame = @import("binding/per_frame.zig");
const post = @import("pass/post.zig");
const pool = @import("store/pool.zig");
const ref_cache = @import("store/ref_cache.zig");
const retirement = @import("store/retirement.zig");
const sampler = @import("object/sampler.zig");
const renderer = @import("renderer.zig");
const resource_storage = @import("store/resources.zig");
const staging = @import("staging/pool.zig");
const environment = @import("object/environment.zig");
const texture_cache = @import("object/texture_cache.zig");
const transfer = @import("staging/transfer.zig");
const uniforms = @import("binding/uniforms.zig");
const upload = @import("staging/upload.zig");
const storage = @import("store/owning.zig");
const surface = @import("device/surface.zig");
const swapchain = @import("device/swapchain.zig");

pub const Context = context.Context;
pub const Queue = context.Queue;
pub const validationErrorCount = context.validationErrorCount;
pub const QueueAllocation = context.QueueAllocation;
pub const QueueSupport = context.QueueSupport;
pub const chooseQueues = context.chooseQueues;
pub const Frame = frame.Frame;
pub const FrameSet = frame_set.FrameSet;
pub const FrameSetBindings = frame_set.bindings;
pub const FrameContents = frame_set.FrameSet.Frame;
pub const validateFrameContents = frame_set.validate;
pub const writeJointPoses = frame_set.writeJointPoses;
pub const Instance = frame_set.Instance;
pub const Joint = frame_set.Joint;
pub const FrameCapacity = frame_set.Capacity;
pub const Surface = surface.Surface;
pub const Swapchain = swapchain.Swapchain;
pub const PresentModePreference = swapchain.PresentModePreference;
pub const SwapchainAlpha = swapchain.Alpha;

pub const MemoryAllocator = memory.MemoryAllocator;
pub const MemoryConfig = memory.Config;
pub const BufferMemoryClass = memory.BufferClass;
pub const MemoryAllocation = memory.Allocation;

pub const AccelerationStructure = acceleration.AccelerationStructure;
pub const PendingAccelerationBuild = acceleration.PendingBuild;
pub const AccelerationInstance = acceleration.Instance;
pub const AccelerationTriangleGeometry = acceleration.TriangleGeometry;
pub const AccelerationBoxGeometry = acceleration.BoxGeometry;
pub const AccelerationIndexData = acceleration.IndexData;
pub const recordBottomLevelAcceleration = acceleration.recordBottomLevel;
pub const recordBottomLevelAccelerationBoxes = acceleration.recordBottomLevelBoxes;
pub const recordTopLevelAcceleration = acceleration.recordTopLevel;

pub const Buffer = buffer.Buffer;
pub const CopyRegion = buffer.CopyRegion;
pub const BufferDescriptor = buffer.Descriptor;
pub const BufferCreateRequest = buffer.CreateRequest;
pub const validateBufferCreate = buffer.validateCreate;
pub const validateBufferCopy = buffer.validateCopy;

pub const Image = image.Image;
pub const ImageConfig = image.Config;
pub const ImageInitError = image.InitError;
pub const ImageMipViewError = image.MipViewError;
pub const MipCopy = image.MipCopy;
pub const ImageKind = image.Kind;
pub const ImageShape = image.Shape;
pub const imageFormatSupports = image.formatSupports;
pub const imageUsageSupported = image.usageSupported;
pub const LayoutTransition = image.LayoutTransition;
pub const mipExtent = image.mipExtent;

pub const Ktx2File = ktx2.File;
pub const Ktx2Kind = ktx2.Kind;
pub const Ktx2Level = ktx2.Level;
pub const parseKtx2 = ktx2.parse;
pub const ktx2CubeFaces = ktx2.cube_faces;
pub const isKtx2 = ktx2.isKtx2;

pub const MaterialData = materials.MaterialData;
pub const MaterialStorage = materials.MaterialStorage;
pub const MaterialTextureSlot = materials.TextureSlot;
pub const MaterialArrayBindings = materials.bindings;
pub const Shading = @import("shading.zig");

pub const SamplerCache = sampler.SamplerCache;
pub const samplerCreateInfo = sampler.createInfo;

pub const Mesh = mesh.Mesh;
pub const MeshUpload = mesh.Upload;
pub const MorphUpload = mesh.MorphUpload;
pub const MeshVertexSource = mesh.VertexSource;
pub const meshVertexUsage = mesh.vertexUsage;
pub const MeshHostWritten = mesh.HostWritten;
pub const MeshHostWrittenError = mesh.HostWrittenError;
pub const validateHostWrittenMesh = mesh.validateHostWritten;

pub const MorphPass = morph.MorphPass;
pub const MorphCapacity = morph.Capacity;
pub const MorphPushConstants = morph.PushConstants;
pub const morph_bindings = morph.bindings;
pub const morphDependency = morph.dependency;
pub const morphGroupSize = morph.group_size;
pub const morphGroupsFor = morph.groupsFor;
pub const morphDestinationElements = morph.destinationElements;
pub const morphReserveWeights = morph.reserveWeights;
pub const morphValidateRegistration = morph.validateRegistration;
pub const morphValidateWeightCount = morph.validateWeightCount;
pub const morphPushConstantRange = morph.push_constant_range;
pub const GpuVertex = vertex.GpuVertex;
pub const GpuSkinVertex = vertex.GpuSkinVertex;
pub const GpuColourVertex = vertex.GpuColourVertex;
pub const GpuUv1Vertex = vertex.GpuUv1Vertex;
pub const packVertex = vertex.packVertex;
pub const packSkinVertex = vertex.packSkinVertex;
pub const packColourVertex = vertex.packColourVertex;
pub const packUv1Vertex = vertex.packUv1Vertex;
pub const packDirection = vertex.packDirection;
pub const packSnorm3x10_1x2 = vertex.packSnorm3x10_1x2;

pub const CameraUniform = uniforms.Camera;
pub const LightUniform = uniforms.Light;
pub const LightsUniform = uniforms.Lights;
pub const SunShadowUniform = uniforms.SunShadow;
pub const max_lights = uniforms.max_lights;
pub const max_occluders = uniforms.max_occluders;
pub const OccluderBox = uniforms.OccluderBox;
pub const BoxOcclusion = uniforms.BoxOcclusion;
pub const BoxOcclusionParams = uniforms.BoxOcclusionParams;
pub const max_shadow_layers = uniforms.max_shadow_layers;
pub const max_sun_cascades = uniforms.max_sun_cascades;
pub const no_shadow_layer = uniforms.no_shadow_layer;
pub const LocalShadowUniform = uniforms.LocalShadow;
pub const AmbientUniform = uniforms.Ambient;
pub const Halo = uniforms.Halo;
pub const Clouds = uniforms.Clouds;
pub const HighClouds = uniforms.HighClouds;
pub const ProbeGridUniform = uniforms.ProbeGrid;
pub const DebugView = uniforms.DebugView;
pub const Mat4 = uniforms.Mat4;
pub const mat4 = uniforms.mat4;
pub const vulkanClip = uniforms.vulkanClip;
pub const jitterClip = uniforms.jitterClip;
pub const vulkanClipCamera = uniforms.vulkanClipCamera;
pub const FramebufferCamera = uniforms.FramebufferCamera;
pub const Uniforms = uniforms;

const shadow = @import("pass/shadow.zig");
pub const ShadowPass = shadow.ShadowPass;
pub const Shadow = shadow;

const sky = @import("pass/sky.zig");
pub const Sky = sky;
pub const Background = sky.Background;

const ui = @import("pass/ui.zig");
pub const Ui = ui;
pub const UiPass = ui.UiPass;
pub const UiShader = ui.Shader;
pub const UiCapacity = ui.Capacity;
pub const UiRegistry = ui.Registry;
pub const UiImageKind = ui.ImageKind;
pub const UiPushConstants = ui.PushConstants;
pub const ui_bindings = ui.bindings;
pub const uiVertexInput = ui.vertex_input;
pub const uiIndexType = ui.index_type;
pub const uiPushConstantRange = ui.push_constant_range;
pub const uiSampledLayout = ui.sampled_layout;
pub const uiScissorFor = ui.scissorFor;
pub const uiInverseExtent = ui.inverseExtent;

const meter = @import("pass/meter.zig");
pub const MeterPass = meter.MeterPass;
pub const MeterShader = meter.Shader;
pub const MeterCells = meter.Cells;
pub const meter_bindings = meter.bindings;
pub const meter_cell_side = meter.cell_side;
pub const meter_tap_side = meter.tap_side;
pub const meter_cell_count = meter.cell_count;

const probes = @import("pass/probes.zig");
pub const Probes = probes;
pub const ProbeField = probes.ProbeField;
pub const ProbesShader = probes.Shader;
pub const ProbeRay = probes.ProbeRay;
pub const ProbeCoefficients = probes.ProbeCoefficients;

pub const Frame3D = @import("3d/root.zig");

pub const Motion = @import("pass/motion.zig");

const ao = @import("pass/ao.zig");
const probe_light = @import("pass/probe_light.zig");
pub const ScreenShadow = @import("pass/screen_shadow.zig");
pub const ScreenShadowPass = ScreenShadow.ScreenShadowPass;
pub const ScreenShadowShader = ScreenShadow.Shader;
pub const Ao = ao;
pub const AoPass = ao.AoPass;
pub const Temporal = @import("pass/temporal.zig");
pub const TemporalPass = Temporal.TemporalPass;
pub const TemporalShader = Temporal.Shader;
pub const AoShader = ao.Shader;
pub const ProbeLightShader = probe_light.Shader;
pub const ProbeLight = probe_light;
pub const ProbeLightFrame = probe_light.Frame;

const clouds_pass = @import("pass/clouds.zig");
pub const CloudShader = clouds_pass.Shader;
pub const CloudPass = clouds_pass;
pub const CloudFrame = clouds_pass.Frame;

const bloom = @import("pass/bloom.zig");
pub const Bloom = bloom;
pub const BloomPass = bloom.BloomPass;
pub const BloomSettings = bloom.Settings;
pub const BloomSettingsError = bloom.SettingsError;
pub const BloomLook = bloom.Look;
pub const BloomPushConstants = bloom.PushConstants;
pub const BloomLevelTransition = bloom.LevelTransition;
pub const bloom_bindings = bloom.bindings;
pub const bloom_max_levels = bloom.max_levels;
pub const bloomResolve = bloom.resolve;
pub const bloomBaseExtent = bloom.baseExtent;
pub const bloomChainDepth = bloom.chainDepth;
pub const bloomTexelSize = bloom.texelSize;
pub const bloomLevelBarrier = bloom.levelBarrierFor;
pub const bloomPushConstantRange = bloom.push_constant_range;

pub const UploadBatch = upload.Batch;
pub const Uploaded = upload.Uploaded;
pub const TextureRequest = upload.TextureRequest;
pub const TextureSlot = upload.TextureSlot;
pub const TextureSetRequest = upload.TextureSetRequest;
pub const MaterialSlot = upload.MaterialSlot;

pub const Renderer = renderer.Renderer;
pub const RendererMaterialError = renderer.MaterialError;
pub const RendererFrameError = renderer.FrameError;
pub const RendererUpdateError = renderer.UpdateError;
pub const RendererRecordError = renderer.RecordError;
pub const validateRendererMaterialIndex = renderer.validateMaterialIndex;
pub const validateRendererFrameIndex = renderer.validateFrameIndex;
pub const validateRendererRecordBatch = renderer.validateRecordBatch;
pub const validateDrawRanges = renderer.validateDrawRanges;
pub const DrawRangeError = renderer.DrawRangeError;
pub const backgroundSlot = renderer.backgroundSlot;
pub const RecordRequest = renderer.RecordRequest;
pub const RecordState = renderer.RecordState;
pub const RecordPlan = renderer.RecordPlan;
pub const TemporalImages = renderer.TemporalImages;
pub const TemporalImage = renderer.TemporalImage;
pub const planRecording = renderer.planRecording;
pub const SceneVariant = renderer.SceneVariant;
pub const sceneVariantFor = renderer.sceneVariantFor;
pub const sceneVariantIndex = renderer.sceneVariantIndex;
pub const scenePipelineIndex = renderer.scenePipelineIndex;
pub const scenePipelineMode = renderer.scenePipelineMode;
pub const depthPipelineIndex = renderer.depthPipelineIndex;
pub const scene_variants = renderer.scene_variants;
pub const scene_pipeline_count = renderer.scene_pipeline_count;
pub const depth_pipeline_count = renderer.depth_pipeline_count;
pub const scene_modes = renderer.scene_modes;
pub const RecordBatch = renderer.RecordBatch;
pub const DrawRange = renderer.DrawRange;
pub const MaterialRecord = renderer.MaterialRecord;
pub const ShadowBake = renderer.ShadowBake;
pub const SunBake = renderer.SunBake;
pub const CasterRuns = renderer.CasterRuns;
pub const SunImage = shadow.SunImage;
pub const batchVertexSource = renderer.batchVertexSource;
// What the shading this module is built from has to supply, one struct per
// pass. The words are authored by whoever owns the look; nothing here embeds
// any, and these are the shapes that composition fills.
pub const Shaders = renderer.Shaders;
pub const SceneShader = renderer.SceneShader;
pub const SceneShading = renderer.SceneShading;
pub const SkyShader = sky.Shader;
pub const PostShader = post.Shader;
pub const BloomShader = bloom.Shader;
pub const ShadowShader = shadow.Shader;
pub const MorphShader = morph.Shader;

pub const RendererMaterialBindings = renderer.material_bindings;
const lightmap_object = @import("object/lightmap.zig");
pub const Lightmap = lightmap_object.Lightmap;
pub const lightmapSampler = lightmap_object.sampler_config;
pub const lightmap_bindings = lightmap_object.bindings;
const cloud_map_object = @import("object/cloud_map.zig");
pub const highCloudMapSampler = cloud_map_object.high_sampler_config;
pub const high_cloud_map_bindings = cloud_map_object.high_bindings;
pub const cloudMapSampler = cloud_map_object.sampler_config;
pub const cloud_map_bindings = cloud_map_object.bindings;
pub const CloudTextures = cloud_map_object.CloudTextures;

// Texels with no container around them. Named here because an application that
// computes an image rather than decoding one has to spell the source type.
pub const Raw = @import("object/texture_cache.zig").Raw;

pub const SceneSetBindings = renderer.scene_bindings;
pub const frame_set_index = renderer.frame_set_index;
pub const scene_set_index = renderer.scene_set_index;
pub const material_set_index = renderer.material_set_index;
pub const shadow_set_index = renderer.shadow_set_index;
// The set this module describes nothing about, for an application whose scene
// shader needs resources the engine has no vocabulary for. Named here because
// the application's shader has to declare the same index and its layout has to
// be handed back in `Shaders`.
pub const scene_extra_set_index = renderer.scene_extra_set_index;

pub const ResourceStorage = resource_storage.ResourceStorage;
pub const TextureSet = resource_storage.TextureSet;
pub const MeshHandle = resource_storage.MeshHandle;
pub const TextureSetHandle = resource_storage.TextureSetHandle;

pub const TextureCache = texture_cache.TextureCache;
pub const TextureFallback = texture_cache.Fallback;
pub const BoundTexture = texture_cache.Bound;
pub const ResidentTexture = texture_cache.Resident;
pub const ktx2ImageShape = texture_cache.imageShape;
pub const Environment = environment.Environment;
pub const environment_bindings = environment.bindings;
pub const environmentSampler = environment.sampler_config;
pub const writeEnvironment = environment.write;

pub const StagingPool = staging.StagingPool;
pub const StagingConfig = staging.Config;
pub const StagingReservation = staging.Reservation;

pub const Transfer = transfer.Transfer;

pub const Attachment = attachment;
pub const attachmentDepthFormat = attachment.depthFormat;
pub const attachmentHdrFormat = attachment.hdrFormat;
pub const attachmentFirstSupported = attachment.firstSupported;

pub const DescriptorBinding = descriptors.Binding;
pub const DescriptorSets = descriptors.Sets;
pub const DescriptorBufferSource = descriptors.BufferSource;
pub const DescriptorImageSource = descriptors.ImageSource;
pub const DescriptorAccelerationSource = descriptors.AccelerationSource;

// The bindings this module was generated against.
//
// A caller recording draws of its own speaks Vulkan; there is no way around
// that, and a wrapper over `Pipeline` above would be a second way to do what is
// already public. What the caller must not do is generate its own bindings: two
// generations from the same registry produce two distinct sets of types, so a
// pipeline built by one would not fit a command buffer named by the other, and
// the compiler would say so somewhere far from the cause.
//
// One generation, reached through the module that owns it.
pub const vk = @import("vulkan");
pub const DescriptorType = vk.DescriptorType;

pub const MainPass = pass;
pub const MainPassTarget = pass.Target;
pub const MainPassOptions = pass.Options;
pub const mainPassSampledLayout = pass.sampled_layout;

pub const Pipeline = pipeline;
pub const ShaderEffect = effect.ShaderEffect;
pub const ShaderEffectSpec = effect.Spec;
pub const ShaderEffectStage = effect.Stage;
pub const ShaderEffectGraphics = effect.Graphics;
pub const spirvWords = pipeline.spirvWords;
pub const PipelineConfig = pipeline.Config;
pub const PipelineVertexInput = pipeline.VertexInput;
pub const PipelineLayoutConfig = pipeline.LayoutConfig;
pub const PipelineMode = pipeline.Mode;
pub const PipelineFormats = pipeline.Formats;
pub const PipelineStages = pipeline.Stages;
pub const PipelineStage = pipeline.Stage;
pub const pipelineVertexInput = pipeline.vertexInput;
pub const pipelineModeFor = pipeline.modeFor;
pub const pipelineDepthStencilState = pipeline.depthStencilState;
pub const pipelineBlendAttachment = pipeline.blendAttachment;
pub const captureShaderStatistics = pipeline.capture_statistics;
pub const PipelineStatisticsError = pipeline.StatisticsError;
pub const pipelineExecutables = pipeline.executables;
pub const pipelineStatistics = pipeline.statistics;
pub const pipelineDescribedName = pipeline.describedName;

pub const GpuTimer = timing.GpuTimer;
pub const GpuTimerSupport = timing.Support;
pub const GpuTimings = timing.Frame;
pub const GpuPass = timing.Pass;
pub const GpuTimestampEdge = timing.Edge;
pub const gpuTimestampSlot = timing.slot;
pub const gpu_timestamp_slots_per_frame = timing.slots_per_frame;
pub const gpuDurationNs = timing.durationNs;
pub const gpuTimingsOf = timing.frameOf;
pub const GpuQueryResult = timing.QueryResult;
pub const gpu_timer_slots_per_frame = timing.slots_per_frame;

pub const PerFrame = per_frame.PerFrame;
pub const PerFrameInitError = per_frame.InitError;
pub const PerFrameLayoutError = per_frame.LayoutError;
pub const perFrameLayout = per_frame.layout;
pub const perFrameOffsetAlignment = per_frame.offsetAlignment;

pub const PostPass = post;
pub const PostTarget = post.Target;
const overlay_glow = @import("pass/overlay_glow.zig");
pub const OverlayGlow = overlay_glow.OverlayGlow;
pub const OverlayGlowShader = overlay_glow.Shader;
pub const OverlayGlowSettings = overlay_glow.Settings;
pub const OverlayGlowScanlines = overlay_glow.Scanlines;
pub const OverlayGlowTape = overlay_glow.Tape;
pub const OverlayGlowInitError = overlay_glow.InitError;
pub const overlay_glow_format = overlay_glow.target_format;
pub const PostSets = post.Sets;
pub const PostSource = post.Source;
pub const PostBindings = post.bindings;
pub const PostSettings = post.Settings;
pub const PostApplication = post.Application;
pub const postApplicationOffset = post.application_offset;
pub const postApplicationSize = post.application_size;
pub const PostSettingsError = post.SettingsError;
pub const PostPushConstants = post.PushConstants;
pub const postPushConstantRange = post.push_constant_range;
pub const toneMap = post.toneMap;

pub const ResourcePool = pool.ResourcePool;
pub const PoolAddError = pool.AddError;
pub const OwningStorage = storage.OwningStorage;

pub const RefCache = ref_cache.RefCache;
pub const RefCacheInsertError = ref_cache.InsertError;
pub const RefCacheDeinitStatus = ref_cache.DeinitStatus;

pub const Retirement = retirement.Retirement;
pub const RetirementInitError = retirement.InitError;
pub const RetiredResource = retirement.Resource;
pub const ResourceRetirement = retirement.ResourceRetirement;
pub const retireOrDestroy = retirement.retireOrDestroy;

pub const OneShotPool = commands.OneShotPool;
pub const beginOneShot = commands.beginOneShot;
pub const submitOneShotAndWait = commands.submitOneShotAndWait;
pub const Dependency = commands.Dependency;
pub const memoryBarrier = commands.memoryBarrier;
pub const recordMemoryBarrier = commands.recordMemoryBarrier;

const atmosphere = @import("pass/atmosphere.zig");
pub const AtmospherePass = atmosphere.AtmospherePass;
pub const AtmosphereShader = atmosphere.Shader;
pub const AtmosphereParameters = atmosphere.Parameters;
pub const AtmosphereSun = atmosphere.Sun;
pub const AtmospherePush = atmosphere.Push;
pub const cubeDirection = atmosphere.cubeDirection;
pub const AtmosphereBindings = atmosphere.bindings;

pub const ProbeInspection = probe_light.ProbeInspection;
pub const ProbeCorner = probe_light.ProbeCorner;

pub const Moon = uniforms.Moon;
pub const moon_bindings = @import("renderer.zig").moon_bindings;
pub const moonMapSampler = starMapSampler;
pub const Stars = uniforms.Stars;
pub const StarField = @import("object/star_field.zig").Field;
pub const star_bindings = @import("object/star_field.zig").bindings;
pub const starMapSampler = @import("object/star_field.zig").sampler_config;
