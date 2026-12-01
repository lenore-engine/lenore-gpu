// The 3D frame: the engine's default view, drawn forward in one opaque pass
// with the time of day's light, one cached shadow map, an analytic sky and one
// output pass.

const targets = @import("targets.zig");
const uniforms = @import("uniforms.zig");

pub const Camera = uniforms.Camera;
pub const Light = uniforms.Light;
pub const Instance = uniforms.Instance;
pub const Joint = uniforms.Joint;
pub const Mat4 = uniforms.Mat4;
pub const mat4 = uniforms.mat4;

pub const Targets = targets.Targets;
pub const TargetsError = targets.CreateError;

pub const Sky = @import("sky.zig").Sky;
pub const moon_glow_sampler = @import("sky.zig").moon_glow_sampler;
pub const star_sky_sampler = @import("sky.zig").star_sky_sampler;
pub const SkyShader = @import("sky.zig").Shader;
pub const Output = @import("output.zig").Output;
pub const texture_sampler = @import("output.zig").texture_sampler;
pub const compose_rows = @import("output.zig").compose_rows;
pub const OutputShader = @import("output.zig").Shader;
pub const Fog = @import("fog.zig").Fog;
pub const FogShader = @import("fog.zig").Shader;
pub const FogPushConstants = @import("fog.zig").PushConstants;
pub const Glaze = @import("glaze.zig").Glaze;
pub const glaze_format = targets.glaze_format;
pub const fog_volume_rows = uniforms.fog_volume_rows;
pub const application_rows = uniforms.application_rows;

const frame_set = @import("frame_set.zig");
pub const FrameSet = frame_set.FrameSet;
pub const FrameSetCapacity = frame_set.Capacity;
pub const FrameContents = frame_set.Contents;
pub const Materials = @import("materials.zig").Materials;
pub const ShadowMap = @import("shadow.zig").ShadowMap;
pub const ShadowShader = @import("shadow.zig").Shader;
pub const ShadowBake = @import("shadow.zig").Bake;
pub const shadow_map_size = @import("shadow.zig").map_size;
pub const overhead_map_size = @import("shadow.zig").overhead_map_size;
pub const Opaque = @import("opaque.zig").Opaque;
pub const OpaqueShader = @import("opaque.zig").Shader;
pub const OpaqueSetLayouts = @import("opaque.zig").SetLayouts;
pub const Transparent = @import("transparent.zig").Transparent;
pub const Frame = @import("frame.zig").Frame;
pub const FrameConfig = @import("frame.zig").Config;
pub const FrameShaders = @import("frame.zig").Shaders;
pub const FrameInitError = @import("frame.zig").InitError;
pub const Pass = @import("pass.zig").Pass;
pub const PassSet = @import("pass.zig").Set;
pub const PassTarget = @import("pass.zig").Target;
