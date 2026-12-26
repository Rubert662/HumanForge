#version 460
#extension GL_GOOGLE_include_directive : require

// Objects that moved since the last frame, drawn over their own depth to record where each pixel came from.

#define SCENE_INSTANCES
#include "common/frame.glsl"
#include "common/scene_data.glsl"
#include "common/thin.glsl"

struct Motion {
    uvec4 item;  // x: the instance.
    vec4 previous[3];
};
layout(set = 0, binding = 34, std430) readonly buffer Motions { Motion motions[]; };

layout(location = 0) in vec3 position;
layout(location = 1) in vec3 previousPosition;
layout(location = 2) in vec2 normal;
layout(location = 5) in uint material;
layout(location = 0) out vec4 currentClip;
layout(location = 1) out vec4 previousClip;
invariant gl_Position;

void main() {
    const Motion motion = motions[visibleInstances[gl_InstanceIndex]];
    const vec3 rest = placed(instances[motion.item.x], position);
    const vec3 world = thickened(rest, instances[motion.item.x], normal, material);
    gl_Position = cameraClip(world);
    // Without this frame's sub-pixel offset.
    currentClip = gl_Position;
    currentClip.xy -= frame.temporalJitter.xy * 2.0 * gl_Position.w;
    const vec4 local = vec4(previousPosition, 1.0);
    const vec3 before = vec3(dot(motion.previous[0], local), dot(motion.previous[1], local), dot(motion.previous[2], local)) + (world - rest);
    vec4 clip = cameraClip(before);
    clip.xy -= frame.temporalJitter.xy * 2.0 * clip.w;
    previousClip = frame.temporalHistory * clip;
}
