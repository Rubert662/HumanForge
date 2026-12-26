// What smooth surfaces leave behind for the screen-space reflections, in 64 bits: how strongly they reflect, how
// rough they are, and the light from their reflection captures or the environment, which a hit on screen replaces.
#ifndef ENGINE_GLOSS_GLSL
#define ENGINE_GLOSS_GLSL

// Rougher surfaces gather light from so wide around that the captures serve them as well.
const float glossEnd = 0.6;

struct Gloss {
    vec3 strength;
    float roughness;
    vec3 environment;
};

uint packShared(vec3 light) {
    light = clamp(light, vec3(0.0), vec3(65408.0));
    const float largest = max(light.r, max(light.g, light.b));
    float exponent = max(-16.0, floor(log2(max(largest, 1e-9)))) + 1.0;
    if (round(largest * exp2(9.0 - exponent)) > 511.0)
        exponent += 1.0;
    const uvec3 mantissa = uvec3(round(light * exp2(9.0 - exponent)));
    return mantissa.r | mantissa.g << 9u | mantissa.b << 18u | uint(exponent + 15.0) << 27u;
}

vec3 unpackShared(uint bits) {
    return vec3(bits & 511u, bits >> 9u & 511u, bits >> 18u & 511u) * exp2(float(bits >> 27u) - 24.0);
}

uvec2 packGloss(Gloss gloss) {
    return uvec2(packUnorm4x8(vec4(sqrt(clamp(gloss.strength, 0.0, 1.0)), gloss.roughness)), packShared(gloss.environment));
}

Gloss unpackGloss(uvec2 bits) {
    const vec4 first = unpackUnorm4x8(bits.x);
    return Gloss(first.rgb * first.rgb, first.a, unpackShared(bits.y));
}

#endif
