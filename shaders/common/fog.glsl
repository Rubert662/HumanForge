#ifndef ENGINE_FOG_GLSL
#define ENGINE_FOG_GLSL

// Distance haze. Include after frame.glsl and the declaration of textures[].

#include "common/sky.glsl"

vec3 atmosphere(vec3 direction) {
    vec3 opticalDirection = normalize(vec3(direction.x, max(direction.y, 0.025), direction.z));
    vec3 sky = sampleSky(opticalDirection).rgb;
    if (frame.cameraPosition.w > 1.5) {
        vec3 horizonDirection = normalize(vec3(direction.x, 0.14, direction.z));
        vec3 panorama = textureLod(textures[nonuniformEXT(frame.environmentSlots[1].w)], sphereUv(horizonDirection), 0.0).rgb;
        sky = mix(sky, panorama, 0.58);
    }
    return sky;
}

// Sun-facing aerosols brighten the lower sky and the corresponding airlight.
// The sky and surface paths use the same color at the horizon.
vec3 lowerSky(vec3 sky, vec3 direction) {
    float share = frame.transport.w * (1.0 - smoothstep(0.0, 0.37, abs(direction.y)));
    float forward = max(dot(direction, frame.toLight.xyz), 0.0);
    vec3 scatter = frame.radiance.rgb * (0.047 + 0.16 * pow(forward, 8.0));
    return sky + share * scatter;
}

vec3 haze(vec3 direction) {
    return lowerSky(mix(atmosphere(direction), frame.hazeTint.rgb, frame.hazeTint.w), direction);
}

float fogDepth(vec3 position) {
    vec3 camera = frame.cameraPosition.xyz;
    float falloff = frame.hazeShape.x;
    float delta = (position.y - camera.y) * falloff;
    float y = clamp(camera.y, -20.0, 1000.0);
    float average = exp(-y * falloff) * (abs(delta) < 0.001 ? 1.0 : (1.0 - exp(-clamp(delta,-20.0,20.0))) / delta);
    return 1.0 - exp(-frame.windHistory.w * length(position - camera) * average);
}

#endif
