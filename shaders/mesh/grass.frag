#version 460
#extension GL_GOOGLE_include_directive : require

// Blades of grass, lit simply: what is worth working out per blade was done in grass.glsl.

#include "common/frame.glsl"
#include "common/lights.glsl"
#include "common/surface_pack.glsl"
#include "common/weather.glsl"

layout(location = 0) in vec3 worldPosition;
layout(location = 1) in vec3 bladeNormal;
layout(location = 2) in vec3 bladeColor;
layout(location = 3) in vec3 lightShare;
layout(location = 0) out vec4 color;
layout(location = 4) in vec3 cameFrom;
layout(location = 1) out uvec2 surfaceData;
layout(location = 2) out vec4 surfaceMotion;

vec3 skyOn(vec3 n) {
    float basis[9] = float[](0.282095, 0.488603*n.x, 0.488603*n.y, 0.488603*n.z, 1.092548*n.x*n.z,
        1.092548*n.x*n.y, 1.092548*n.y*n.z, 0.315392*(3.0*n.y*n.y-1.0), 0.546274*(n.x*n.x-n.z*n.z));
    vec3 energy = vec3(0.0);
    for (int i = 0; i < 9; ++i)
        energy += frame.irradiance[i].rgb * basis[i];
    return max(energy, 0.0) * frame.indirectSettings.x;
}

vec3 litBy(vec3 light, vec3 normal, vec3 view, vec3 albedo, float gloss) {
    const float facing = dot(normal, light);
    const float front = clamp((facing + 0.25) / 1.25, 0.0, 1.0);
    // Light through the blade: yellower, and strongest looking toward its source.
    const float toward = pow(clamp(dot(-view, light), 0.0, 1.0), 4.0);
    const vec3 through = albedo * vec3(0.96, 1.14, 0.46) * (0.12 + 0.70 * toward) * (0.35 + 0.65 * lightShare.z);
    const vec3 halfway = normalize(view + light);
    const float shine = pow(max(dot(normal, halfway), 0.0), 26.0) * (0.035 + 0.35 * pow(1.0 - max(dot(view, halfway), 0.0), 5.0)) * gloss;
    return (albedo * front + through) / pi + vec3(shine) * front;
}

void main() {
    const vec3 normal = normalize(bladeNormal);
    const vec3 view = normalize(frame.cameraPosition.xyz - worldPosition);
    const vec3 light = normalize(frame.toLight.xyz);
    const vec3 luma = vec3(0.2126, 0.7152, 0.0722);
    const float wet = frame.weather.x;
    const vec3 albedo = bladeColor * mix(1.0, 0.72, wet);
    const float gloss = mix(0.55, 1.15, wet) * lightShare.z;
    vec3 lit = litBy(light, normal, view, albedo, gloss) * frame.radiance.rgb * (lightShare.x * cloudShade(worldPosition));
    const float sun = dot(luma, lit);
    const uvec2 near = lightsAt(gl_FragCoord.xy, gl_FragCoord.z);
    for (uint i = 0u; i < near.y; ++i) {
        const LocalLight source = lightEntry(near.x + i);
        const vec3 delta = source.positionRange.xyz - worldPosition;
        const float distance2 = max(dot(delta, delta), 0.025);
        const float relative = distance2 / (source.positionRange.w * source.positionRange.w);
        if (relative >= 1.0)
            continue;
        const vec3 incoming = normalize(delta);
        const float cone = source.cone.y > 0.5 ? smoothstep(source.directionOuter.w,
            max(source.directionOuter.w + 0.0001, source.cone.x), dot(-incoming, source.directionOuter.xyz)) : 1.0;
        const float fade = 1.0 - relative * relative;
        lit += litBy(incoming, normal, view, albedo, gloss) * source.radiance.rgb * (cone * fade * fade / distance2 * mix(0.35, 1.0, lightShare.z));
    }
    const vec3 sky = skyOn(normal) * 0.75 + skyOn(vec3(0.0, 1.0, 0.0)) * vec3(0.24, 0.28, 0.16);
    const vec3 ambient = (albedo / pi * sky * 2.05 + skyOn(reflect(-view, normal)) / pi * 0.018 * gloss) * lightShare.y;
    lit += ambient;
    const float total = max(dot(luma, lit), 1e-6);
    color = vec4(lit, sun / total);
    surfaceMotion = swayMotion(worldPosition, cameFrom);
    surfaceData = packSurface(SurfaceData(normal, dot(luma, ambient) / total, 0.0, 0u, albedo));
}
