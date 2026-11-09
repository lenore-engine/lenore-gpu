// What the 3D frame's shaders read once a frame: the camera and the frame's
// light. Each block is laid out in rows of sixteen bytes, so std140 and std430
// agree on it and the shader declares it as the same rows in the same order.
//
// The light block holds colours already resolved for the time of day. The
// shaders do no work for the clock: the application turns its clock into the
// sun's and moon's places, `lenore-scene` turns those into this block's
// colours, and the engine packs them here. This module cannot do the last
// step itself because it does not depend on `lenore-scene`.
//
// Instances and joints are the stage-6 frame's own records, read unchanged
// because `World` already fills them. The 3D frame reads the current model
// and the material index of an instance and the current pose of a joint; the
// previous-frame halves are carried and never read.

const binding = @import("../binding/uniforms.zig");
const frame_set = @import("../binding/frame_set.zig");

pub const Mat4 = binding.Mat4;
pub const mat4 = binding.mat4;
pub const Instance = frame_set.Instance;
pub const Joint = frame_set.Joint;

// The fog shader's volume rows in the light block: what `lenore-scene`'s
// `fog_volume.Texels` packs for the engine's shader, or an application's
// fog shader's own volumes. The engine, which names both modules, asserts
// that the scene's fit.
pub const fog_volume_rows = 16 * 6;

// The light block's rows the application fills for its own shaders.
pub const application_rows = 16;

pub const Camera = extern struct {
    // Row vectors, as zmath stores a `Mat`; nothing transposes.
    view_projection: Mat4 align(16),
    // xyz the eye in world space; w the frame's clock in seconds, folded into
    // an hour by `FrameTime.shaderSeconds`, for the sky's moving clouds.
    position: [4]f32 align(16),
    // The view ray for a device coordinate (x, y) is `ray_front + ray_right *
    // x + ray_up * y`, as `lenore-scene`'s `Camera.rayBasis` gives it; the
    // background reconstructs its rays from it. w not read.
    ray_right: [4]f32 align(16),
    ray_up: [4]f32 align(16),
    ray_front: [4]f32 align(16),

    // The block in the coordinates the framebuffer counts in: device y down.
    // The matrix's second column and the ray basis's up are negated together,
    // because a shader projecting by the one and a shader casting rays along
    // the other have to agree which way y points.
    pub fn framebuffer(self: Camera) Camera {
        var flipped = self;
        flipped.view_projection = binding.vulkanClip(self.view_projection);
        inline for (0..3) |axis| flipped.ray_up[axis] = -self.ray_up[axis];
        return flipped;
    }
};

// The frame's light. Linear RGB, in the scale the surface shading uses:
// `albedo x (ambient + direct x N.L)` with no division by pi.
pub const Light = extern struct {
    // xyz unit toward the light that shades and casts the shadow; w one when
    // it shines and the shadow map holds its view, zero when neither light
    // does and surfaces take the ambient alone.
    toward: [4]f32 align(16),
    // rgb its light on a surface facing it. w not read.
    direct: [4]f32 align(16),
    // rgb the ambient from the upper and from the lower hemisphere, blended
    // by the surface normal's height. w not read.
    ambient_sky: [4]f32 align(16),
    ambient_ground: [4]f32 align(16),
    // rgb the background straight up and at the horizon. w not read.
    zenith: [4]f32 align(16),
    horizon: [4]f32 align(16),
    // rgb what fog fades toward; w its extinction per metre at the reference
    // height.
    fog: [4]f32 align(16),
    // x the reference height in metres, y the height over which the density
    // falls by e, z the farthest distance fog accumulates over, in metres.
    // w not read.
    fog_shape: [4]f32 align(16),
    // The sun's and moon's places and discs, for the background. Both are
    // drawn whichever lights the surfaces. xyz unit toward each; the sun's w
    // not read, the moon's w the earthshine on its unlit part.
    sun_toward: [4]f32 align(16),
    moon_toward: [4]f32 align(16),
    // The sun's: rgb the disc's radiance, w the cosine of its angular radius.
    // The moon's: rgb the full disc's mean radiance as drawn, w the sine of
    // its angular radius; its phase is shaded from `sun_toward`.
    sun_disc: [4]f32 align(16),
    moon_disc: [4]f32 align(16),
    // The flat cloud layer: x coverage in [0, 1], y opacity, z the noise's
    // scale in metres, w the wind's speed in metres per second.
    clouds: [4]f32 align(16),
    // World space to the shadow map's clip space, for the view the map was
    // last baked from. Published with the bake, never ahead of it, so a
    // surface never reads a map through another view's matrix.
    shadow_view_projection: Mat4 align(16),
    // x the depth bias in the map's forward depth, y the most the normal
    // offset moves a point, in metres (scaled down where the light is
    // head-on). zw not read.
    shadow: [4]f32 align(16),
    // xyz the celestial north in the moon's facing plane, w the mean linear
    // albedo of the installed moon map.
    moon_north: [4]f32 align(16),
    // World rays to the star cube's catalogue frame, three rows; w not read.
    star_rotation: [3][4]f32 align(16),
    // rgb the air's transmittance straight up, which the stars dim by along
    // their air mass; w what they are multiplied by, zero drawing none.
    star_air: [4]f32 align(16),
    // x the bands the direct light is cut into, zero or one leaving it
    // smooth; y the width of the dithered step between two bands, in texels,
    // zero leaving it hard; zw where the ordered pattern starts, in texels.
    toon: [4]f32 align(16),
    // World space to the overhead map's clip space, published with its bake
    // as the shadow's matrix is with its own.
    overhead_view_projection: Mat4 align(16),
    // w one when the overhead map holds a bake through that matrix, zero when
    // it holds nothing to read. xyz not read.
    overhead: [4]f32 align(16),
    // The application's, as it packs them; nothing of the engine's reads them.
    application: [application_rows][4]f32 align(16),
    // The level's fog volumes, which the fog pass marches through; the pass's
    // push constants say how many are in use.
    fog_volumes: [fog_volume_rows][4]f32 align(16),
};
