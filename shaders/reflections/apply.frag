#version 460
#extension GL_GOOGLE_include_directive : require

#include "reflections/reflections.glsl"

// Adds to the scene what the reflections on screen differ by from the captures' already in it.
layout(set = 0, binding = 4) uniform sampler2D sceneDepth;
layout(location = 0) out vec4 difference;

void main() {
    const ivec2 pixel = ivec2(gl_FragCoord.xy);
    const uvec2 bits = texelFetch(gloss, pixel, 0).xy;
    if (bits.x == 0u)
        discard;
    const Gloss surface = unpackGloss(bits);
    const ivec2 size = textureSize(hits, 0);
    const float depth = viewDepth(texelFetch(sceneDepth, pixel, 0).r);
    const vec2 at = gl_FragCoord.xy * 0.5 - 0.5;
    const ivec2 base = ivec2(floor(at));
    const vec2 share = at - vec2(base);
    vec3 reflected = vec3(0.0);
    float trust = 0.0;
    float total = 1e-5;
    for (int i = 0; i < 4; ++i) {
        const ivec2 offset = ivec2(i & 1, i >> 1);
        const ivec2 there = clamp(base + offset, ivec2(0), size - 1);
        const vec4 hit = texelFetch(hits, there, 0);
        const vec2 near = mix(1.0 - share, share, vec2(offset));
        const float apart = abs(viewDepth(texelFetch(nearest, there, 0).r) - depth) / depth;
        const float weight = near.x * near.y * exp(-apart * 40.0) + 1e-4;
        total += weight;
        if (hit.z <= 0.0)
            continue;
        const vec4 seen = textureLod(light, hit.xy, hit.w * 10.0);
        reflected += seen.rgb / max(seen.a, 1e-3) * (weight * hit.z);
        trust += weight * hit.z;
    }
    const float fade = frame.screenReflections.x * (1.0 - smoothstep(glossEnd - 0.2, glossEnd, surface.roughness));
    difference = vec4(surface.strength * (reflected - surface.environment * trust) * (fade / total), 0.0);
}
