#ifndef ENGINE_SKY_GLSL
#define ENGINE_SKY_GLSL

layout(set = 0, binding = 16) uniform sampler2D skyView;

vec4 sampleSky(vec3 ray) {
    vec2 sun = frame.skySun.w > 0.0 ? frame.skySun.xz : frame.toLight.xz;
    float azimuthCosine = dot(ray.xz, sun) / max(length(ray.xz) * length(sun), 1e-5);
    float azimuth = acos(clamp(azimuthCosine, -1.0, 1.0)) / pi;
    float elevation = 0.5 + 0.5 * sign(ray.y) * sqrt(abs(ray.y));
    vec2 size = vec2(textureSize(skyView, 0));
    vec2 coord = (vec2(azimuth, elevation) * (size - 1.0) + 0.5) / size;
    return textureLod(skyView, coord, 0.0);
}

#endif
