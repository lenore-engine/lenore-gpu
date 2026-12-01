// Every file of the module is a namespace named after it, and a caller names
// what it uses through that namespace: `gpu.bloom.Settings`, not a flattened
// alias. The types below the namespaces are the few that nearly every caller
// spells, kept at the top as well.

// Device.
pub const commands = @import("device/commands.zig");
pub const context = @import("device/context.zig");
pub const frame = @import("device/frame.zig");
pub const surface = @import("device/surface.zig");
pub const swapchain = @import("device/swapchain.zig");
pub const timing = @import("device/timing.zig");

// Memory and transfer.
pub const memory = @import("memory/allocator.zig");
pub const staging = @import("staging/pool.zig");
pub const transfer = @import("staging/transfer.zig");
pub const upload = @import("staging/upload.zig");

// Handles and lifetimes.
pub const owning = @import("store/owning.zig");
pub const pool = @import("store/pool.zig");
pub const ref_cache = @import("store/ref_cache.zig");
pub const resources = @import("store/resources.zig");
pub const retirement = @import("store/retirement.zig");

// Objects.
pub const acceleration = @import("object/acceleration.zig");
pub const buffer = @import("object/buffer.zig");
pub const cloud_map = @import("object/cloud_map.zig");
pub const environment = @import("object/environment.zig");
pub const image = @import("object/image.zig");
pub const ktx2 = @import("object/ktx2.zig");
pub const lightmap = @import("object/lightmap.zig");
pub const mesh = @import("object/mesh.zig");
pub const sampler = @import("object/sampler.zig");
pub const star_field = @import("object/star_field.zig");
pub const texture_cache = @import("object/texture_cache.zig");
pub const vertex = @import("object/vertex.zig");

// Bindings and pipelines.
pub const descriptors = @import("binding/descriptors.zig");
pub const effect = @import("binding/effect.zig");
pub const frame_set = @import("binding/frame_set.zig");
pub const materials = @import("binding/materials.zig");
pub const per_frame = @import("binding/per_frame.zig");
pub const pipeline = @import("binding/pipeline.zig");
pub const uniforms = @import("binding/uniforms.zig");

// Passes. `main_pass` is `pass/scene.zig`, named for what it is rather than
// for the scene vocabulary the renderer already uses.
pub const ao = @import("pass/ao.zig");
pub const atmosphere = @import("pass/atmosphere.zig");
pub const attachment = @import("pass/attachment.zig");
pub const bloom = @import("pass/bloom.zig");
pub const clouds = @import("pass/clouds.zig");
pub const main_pass = @import("pass/scene.zig");
pub const meter = @import("pass/meter.zig");
pub const morph = @import("pass/morph.zig");
pub const motion = @import("pass/motion.zig");
pub const overlay_glow = @import("pass/overlay_glow.zig");
pub const post = @import("pass/post.zig");
pub const probe_light = @import("pass/probe_light.zig");
pub const probes = @import("pass/probes.zig");
pub const screen_shadow = @import("pass/screen_shadow.zig");
pub const shadow = @import("pass/shadow.zig");
pub const sky = @import("pass/sky.zig");
pub const temporal = @import("pass/temporal.zig");
pub const ui = @import("pass/ui.zig");

// The frames.
pub const renderer = @import("renderer.zig");
pub const frame3d = @import("3d/root.zig");
pub const shading = @import("shading.zig");

// The bindings this module was generated against.
//
// A caller recording draws of its own speaks Vulkan; there is no way around
// that, and a wrapper over `pipeline` above would be a second way to do what is
// already public. What the caller must not do is generate its own bindings: two
// generations from the same registry produce two distinct sets of types, so a
// pipeline built by one would not fit a command buffer named by the other, and
// the compiler would say so somewhere far from the cause.
//
// One generation, reached through the module that owns it.
pub const vk = @import("vulkan");

pub const Context = context.Context;
pub const Frame = frame.Frame;
pub const FrameSet = frame_set.FrameSet;
pub const Surface = surface.Surface;
pub const Swapchain = swapchain.Swapchain;
pub const MemoryAllocator = memory.MemoryAllocator;
pub const StagingPool = staging.StagingPool;
pub const Transfer = transfer.Transfer;
pub const Buffer = buffer.Buffer;
pub const Image = image.Image;
pub const Mesh = mesh.Mesh;
pub const TextureCache = texture_cache.TextureCache;
pub const Renderer = renderer.Renderer;
pub const Mat4 = uniforms.Mat4;
pub const mat4 = uniforms.mat4;
pub const spirvWords = pipeline.spirvWords;

// Texels with no container around them. Named here because an application that
// computes an image rather than decoding one has to spell the source type.
pub const Raw = texture_cache.Raw;
