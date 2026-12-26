// Light from the scene's grid of probes. Include after frame.glsl, surface_pack.glsl and textures[].
#ifndef ENGINE_PROBE_LOOKUP_GLSL
#define ENGINE_PROBE_LOOKUP_GLSL

// A probe's nine spherical harmonics coefficients fill seven texels, one color channel after the other. The last
// one's alpha tells whether the probe is valid, outside of all geometry. Layers of light groups arrive summed up.
struct ProbeLight {
    vec4 texels[7];
};

ProbeLight probeLight(uint probe) {
    const uint perRow = frame.probeSlots.z;
    const ivec2 first = ivec2((probe % perRow) * 7u, probe / perRow);
    ProbeLight light;
    for (int i = 0; i < 7; ++i)
        light.texels[i] = texelFetch(textures[nonuniformEXT(frame.probeSlots.x)], first + ivec2(i, 0), 0);
    return light;
}

vec3 probeEvaluate(ProbeLight light, vec3 n) {
    const vec4 t[7] = light.texels;
    const vec3 energy = t[0].xyz * 0.282095
        + vec3(t[0].w, t[1].xy) * (0.488603 * n.x) + vec3(t[1].zw, t[2].x) * (0.488603 * n.y) + t[2].yzw * (0.488603 * n.z)
        + t[3].xyz * (1.092548 * n.x * n.z) + vec3(t[3].w, t[4].xy) * (1.092548 * n.x * n.y)
        + vec3(t[4].zw, t[5].x) * (1.092548 * n.y * n.z) + t[5].yzw * (0.315392 * (3.0 * n.y * n.y - 1.0))
        + t[6].xyz * (0.546274 * (n.x * n.x - n.z * n.z));
    return max(energy, 0.0);
}

// Bilinear mean and mean-squared distance from a probe's octahedral tile, toward a direction.
vec2 probeDistance(uint probe, vec3 direction) {
    const float size = 8.0;
    const uint perRow = frame.probeSlots.z;
    const vec2 origin = vec2(float(probe % perRow), float(probe / perRow)) * size;
    // Beyond the outer texels' middles the tile goes on with their values.
    const vec2 p = clamp((octahedralEncode(direction) * 0.5 + 0.5) * size - 0.5, 0.0, size - 1.0);
    const vec2 base = min(floor(p), size - 2.0);
    const vec2 f = p - base;
    const vec2 corner = (origin + base + 1.0) / vec2(textureSize(textures[nonuniformEXT(frame.probeSlots.y)], 0));
    const vec4 weights = vec4((1.0 - f.x) * f.y, f.x * f.y, f.x * (1.0 - f.y), (1.0 - f.x) * (1.0 - f.y));
    return vec2(dot(weights, textureGather(textures[nonuniformEXT(frame.probeSlots.y)], corner, 0)),
        dot(weights, textureGather(textures[nonuniformEXT(frame.probeSlots.y)], corner, 1)));
}

// Irradiance from the eight surrounding probes, weighted against light leaking through walls:
// probes behind the surface and probes whose recorded depth says the point is hidden count for little.
vec3 probeIrradiance(vec3 position, vec3 normal, vec3 geometricNormal, vec3 view, out float coverage) {
    vec3 spacing = frame.probeSpacing.xyz;
    ivec3 counts = ivec3(frame.probeCounts.xyz);
    float leak = frame.transport.x;
    float bias = mix(0.25, 0.12, leak) * min(spacing.x, min(spacing.y, spacing.z));
    vec3 biased = position + (geometricNormal * 0.7 + view * 0.3) * bias;
    vec3 grid = (biased - frame.probeMinimum.xyz) / spacing;
    ivec3 base = clamp(ivec3(floor(grid)), ivec3(0), counts - 2);
    vec3 alpha = clamp(grid - vec3(base), 0.0, 1.0);
    vec3 outside = max(max(frame.probeMinimum.xyz - biased, biased - (frame.probeMinimum.xyz
        + spacing * vec3(counts - 1))), 0.0);
    coverage = 1.0 - smoothstep(0.0, max(spacing.x, max(spacing.y, spacing.z)), length(outside));
    if (coverage <= 0.0)
        return vec3(0.0);
    vec3 sum = vec3(0.0);
    float total = 0.0;
    for (int i = 0; i < 8; ++i) {
        ivec3 offset = ivec3(i & 1, (i >> 1) & 1, (i >> 2) & 1);
        ivec3 cell = base + offset;
        uint probe = uint(cell.x + counts.x * (cell.y + counts.y * cell.z));
        const ProbeLight light = probeLight(probe);
        // Invalid probes (inside geometry) are dropped through their weight, not by skipping the loop body,
        // so the eight probes' reads can be issued together.
        float valid = step(0.5, light.texels[6].w);
        vec3 probePosition = frame.probeMinimum.xyz + vec3(cell) * spacing;
        vec3 trilinear = mix(1.0 - alpha, alpha, vec3(offset));
        float weight = 1.0;
        vec3 delta = probePosition - position;
        vec3 toProbe = delta / max(length(delta), 1e-5);
        float facing = (dot(toProbe, geometricNormal) + 1.0) * 0.5;
        weight *= (facing * facing + 0.2) * mix(1.0, smoothstep(0.12, 0.58, facing), leak);
        vec3 fromProbe = biased - probePosition;
        float distance = length(fromProbe);
        vec2 moments = probeDistance(probe, distance > 1e-4 ? fromProbe / distance : geometricNormal);
        if (distance > moments.x) {
            float variance = abs(moments.y - moments.x * moments.x);
            float difference = distance - moments.x;
            float chebyshev = variance / (variance + difference * difference);
            // Wider moments at a silhouette otherwise light the wrong side of a wall.
            chebyshev = max(0.0, (chebyshev - 0.42 * leak) / (1.0 - 0.42 * leak));
            weight *= chebyshev * chebyshev * chebyshev;
        }
        weight = max(weight, 1e-6);
        // Crush very small weights so a hidden probe cannot add a faint wash of light.
        const float crush = 0.2;
        if (weight < crush)
            weight *= weight * weight / (crush * crush);
        weight *= trilinear.x * trilinear.y * trilinear.z * valid;
        sum += probeEvaluate(light, normal) * weight;
        total += weight;
    }
    if (total <= 0.0) {
        coverage = 0.0;
        return vec3(0.0);
    }
    // Normalizing a group of almost fully hidden probes restores the entire leak.
    // Retain a little local fill at corners without falling back to outdoor sky.
    float confidence = smoothstep(0.0, 0.045, total);
    return (sum / total) * mix(1.0, 0.32 + 0.68 * confidence, leak);
}

#endif
