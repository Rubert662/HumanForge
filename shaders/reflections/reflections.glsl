// Shared by the screen-space reflection passes (src/render/frame/reflections.hpp).
#include "common/frame.glsl"
#include "common/surface_pack.glsl"
#include "common/gloss.glsl"

const int pyramidLevels = 6;
// At half resolution and down: the nearest depth of every cell, and the scene's light, its alpha the share of the
// cell that has a surface.
layout(set = 1, binding = 0, r32f) uniform writeonly image2D nearestOut[pyramidLevels];
layout(set = 1, binding = 1, rgba16f) uniform writeonly image2D lightOut[pyramidLevels];
// xy: where on screen the reflection comes from, z: how much to trust it, w: pyramid level over ten.
layout(set = 1, binding = 2, rgba16) uniform writeonly image2D hitsOut;
layout(set = 1, binding = 3) uniform sampler2D nearest;
layout(set = 1, binding = 4) uniform sampler2D light;
layout(set = 1, binding = 5) uniform sampler2D hits;
layout(set = 1, binding = 6) uniform usampler2D gloss;

float viewDepth(float depth) {
    return frame.clip.x * frame.clip.y / mix(frame.clip.y, frame.clip.x, depth);
}

// Camera-relative position of a pixel.
vec3 positionAt(vec2 uv, float depth) {
    const vec4 far = frame.inverseViewProjection * vec4(uv * 2.0 - 1.0, 1.0, 1.0);
    return far.xyz / (far.w * frame.clip.y) * viewDepth(depth);
}
