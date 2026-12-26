// Shared by the half-resolution ambient light passes (src/render/frame/ambient.hpp).
#extension GL_EXT_nonuniform_qualifier : require

#include "common/frame.glsl"
#include "common/surface_pack.glsl"

layout(local_size_x = 8, local_size_y = 8) in;
layout(set = 0, binding = 2) uniform sampler2D sceneColor;
layout(set = 0, binding = 3) uniform usampler2D sceneSurface;
layout(set = 0, binding = 4) uniform sampler2D sceneDepth;
// One pixel of every 2 x 2: its distance along the view, and its normal as in the surface target.
layout(set = 1, binding = 0, r32f) uniform writeonly image2D halfDepthOut;
layout(set = 1, binding = 1, r32ui) uniform writeonly uimage2D halfNormalOut;
layout(set = 1, binding = 2, rgba16f) uniform writeonly image2D radianceOut;
// rgb: light bounced in from nearby surfaces, a: the share of the sky that nothing nearby hides.
layout(set = 1, binding = 3, rgba16f) uniform writeonly image2D gatheredOut;
layout(set = 1, binding = 4, rgba16f) uniform writeonly image2D smoothedOut;
layout(set = 1, binding = 5) uniform sampler2D halfDepth;
layout(set = 1, binding = 6) uniform usampler2D halfNormal;
layout(set = 1, binding = 7) uniform sampler2D radiance;
layout(set = 1, binding = 8) uniform sampler2D gathered;
layout(set = 1, binding = 9) uniform sampler2D smoothed;

const float nothing = 1e9;

float viewDepth(float depth) {
    return frame.clip.x * frame.clip.y / mix(frame.clip.y, frame.clip.x, depth);
}

// Camera-relative position on the far plane, per metre of view depth. Linear across the screen.
vec3 farRay(vec2 uv) {
    vec4 far = frame.inverseViewProjection * vec4(uv * 2.0 - 1.0, 1.0, 1.0);
    return far.xyz / (far.w * frame.clip.y);
}

// Which of its pixels stands for a 2 x 2: the first or the last, in turns, so that both sides of an edge have
// samples close by. The resolve pass expects the same.
ivec2 fullPixel(ivec2 pixel) { return min(pixel * 2 + ((pixel.x ^ pixel.y) & 1), textureSize(sceneDepth, 0) - 1); }
vec2 uvOf(ivec2 pixel) { return (vec2(pixel * 2 + ((pixel.x ^ pixel.y) & 1)) + 0.5) / vec2(textureSize(sceneDepth, 0)); }
