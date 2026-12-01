const vk = @import("vulkan");

const Context = @import("../device/context.zig").Context;
const effect = @import("../binding/effect.zig");
const pipeline = @import("../binding/pipeline.zig");
const Frame = @import("frame.zig").Frame;

// A set an application pass's layout holds. Every one but `application`
// belongs to the frame and is found there; `application` is one of the pass's
// own, handed over in declaration order.
pub const Set = enum { frame, overhead, glaze, shadow, application };

// The rendering an application pass draws inside, which decides the formats
// its pipelines declare: `main` the scene's own, with its colour, style target
// and depth (`Targets.mainFormats`); `glaze` the premultiplied layer drawn
// after the fog, one colour attachment and no depth.
pub const Target = enum { main, glaze };

// One shader file of an application's, drawn in the 3D frame: its module, its
// one layout and its pipelines, with the layout written in the frame's sets.
//
// `declaration` is a struct of four fields:
//
//   .target          a `Target`
//   .sets            a tuple of `Set`, in set order; `.frame` comes first
//   .push_constants  the push block's type, read by the vertex and fragment
//                    stages, or `void` for none
//   .pipelines       a struct of `effect.Spec`, keyed by what each pipeline is
//                    called, naming neither module nor layout
//
// What it removes is each pass resolving the frame's set layouts by hand, in
// an order its `record` repeats as the first set index and a list of sets that
// has to agree with it. Here the order is declared once and `bind` reads it.
//
// The frame set comes first because it is bound with the frame slot's dynamic
// offsets (`FrameSet.bind`), which name set 0.
pub fn Pass(comptime declaration: anytype) type {
    const sets = declaration.sets;
    const target: Target = declaration.target;
    const Push = declaration.push_constants;

    comptime {
        if (sets.len == 0 or @as(Set, sets[0]) != .frame) @compileError("an application pass binds the frame set first");
        for (sets, 0..) |set, index| {
            if (@as(Set, set) == .frame and index != 0) @compileError("the frame set appears once, first");
        }
    }
    const application_count = applicationsBefore(sets, sets.len);

    const Effect = effect.ShaderEffect(.{
        .modules = .{"pass"},
        .layouts = .{"pass"},
        .pipelines = declaration.pipelines,
    });

    const push_ranges: []const vk.PushConstantRange = if (Push == void) &.{} else &.{.{
        .stage_flags = push_stages,
        .offset = 0,
        .size = @sizeOf(Push),
    }};

    return struct {
        const Self = @This();

        pub const Name = Effect.Name;
        pub const Constants = Push;

        effect: Effect,

        // `words` is the shader file's SPIR-V, `application` the pass's own
        // set layouts in the order `.sets` names them.
        pub fn init(context: *const Context, frame: *const Frame, words: []const u32, application: [application_count]vk.DescriptorSetLayout) pipeline.CreateError!Self {
            var layouts: [sets.len]vk.DescriptorSetLayout = undefined;
            inline for (sets, 0..) |set, index| {
                layouts[index] = switch (@as(Set, set)) {
                    .frame => frame.frame_set.layout(),
                    .overhead => frame.overhead.setLayout(),
                    .glaze => frame.glaze.setLayout(),
                    .shadow => frame.shadow.setLayout(),
                    .application => application[comptime applicationsBefore(sets, index)],
                };
            }
            return .{ .effect = try .init(context, .{
                .modules = .{ .pass = words },
                .layouts = .{ .pass = pipeline.LayoutConfig{
                    .descriptor_sets = &layouts,
                    .push_constants = push_ranges,
                } },
                .formats = switch (target) {
                    .main => frame.targets.mainFormats(),
                    .glaze => pipeline.Formats{ .colour = frame.targets.glazeFormat() },
                },
            }) };
        }

        // Submitted work using the pass must have completed.
        pub fn deinit(self: *Self, context: *const Context) void {
            self.effect.deinit(context);
            self.* = undefined;
        }

        // Binds pipeline `name` and every set the layout holds: the frame's for
        // slot `frame_index`, and `application` in the order `.sets` names them.
        pub fn bind(
            self: *const Self,
            context: *const Context,
            commands: vk.CommandBuffer,
            comptime name: Name,
            frame: *const Frame,
            frame_index: usize,
            application: [application_count]vk.DescriptorSet,
        ) void {
            const layout = self.effect.layoutFor(name);
            context.device.cmdBindPipeline(commands, .graphics, self.effect.get(name));
            frame.frame_set.bind(context, commands, layout, frame_index);
            if (sets.len == 1) return;

            var rest: [sets.len - 1]vk.DescriptorSet = undefined;
            inline for (sets, 0..) |set, index| {
                if (index == 0) continue;
                rest[index - 1] = switch (@as(Set, set)) {
                    .frame => unreachable,
                    .overhead => frame.overhead.set(),
                    .glaze => frame.glaze.set(),
                    .shadow => frame.shadow.set(),
                    .application => application[comptime applicationsBefore(sets, index)],
                };
            }
            context.device.cmdBindDescriptorSets(commands, .graphics, layout, 1, &rest, &.{});
        }

        pub fn push(self: *const Self, context: *const Context, commands: vk.CommandBuffer, comptime name: Name, constants: *const Push) void {
            if (Push == void) @compileError("the pass declares no push constants");
            context.device.cmdPushConstants(commands, self.effect.layoutFor(name), push_stages, 0, @sizeOf(Push), @ptrCast(constants));
        }
    };
}

// How many of the first `end` sets are the pass's own, which is also the index
// of the next one among them.
fn applicationsBefore(comptime sets: anytype, comptime end: usize) usize {
    var total: usize = 0;
    for (0..end) |index| {
        if (@as(Set, sets[index]) == .application) total += 1;
    }
    return total;
}

// Both stages of every pipeline see the whole block, so a field moved from one
// stage's use to the other's changes no range.
const push_stages: vk.ShaderStageFlags = .{ .vertex_bit = true, .fragment_bit = true };
