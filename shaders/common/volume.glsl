// The lit air between the camera and the scene (src/render/frame/volumetrics.hpp): a grid over the view whose
// slices are fine close by and grow with distance.
#ifndef ENGINE_VOLUME_GLSL
#define ENGINE_VOLUME_GLSL

const ivec3 volumeSize = ivec3(192, 104, 64);
const float volumeGrowth = 5.0;  // The last slice is about 2 to this power times as thick as the first.

// Where a view depth lies among the slices, from zero to one, and the reverse.
float volumeSlice(float depth) {
    return log2(1.0 + max(depth, 0.0) / frame.volumeTint.w * (exp2(volumeGrowth) - 1.0)) / volumeGrowth;
}
float volumeDepth(float slice) {
    return (exp2(slice * volumeGrowth) - 1.0) / (exp2(volumeGrowth) - 1.0) * frame.volumeTint.w;
}

#ifdef ENGINE_VOLUME_LOOKUP
layout(set = 0, binding = 39) uniform sampler3D litAir;

// What the air in front of a point at this view depth does to its light.
vec3 throughAir(vec3 color, vec2 uv, float depth) {
    // Each cell holds the sum up to its far side.
    const float z = volumeSlice(min(depth, frame.volumeTint.w)) - 0.5 / float(volumeSize.z);
    const vec4 air = textureLod(litAir, vec3(uv, z), 0.0);
    // Nearer than the first far side there is only a part of its air.
    const float part = clamp(min(depth, frame.volumeTint.w) / volumeDepth(1.0 / float(volumeSize.z)), 0.0, 1.0);
    return color * mix(1.0, air.a, part) + air.rgb * part;
}
#endif

#endif
