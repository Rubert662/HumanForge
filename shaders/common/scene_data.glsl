// The frame's drawn objects and the material table (GpuInstance and GpuMaterial in scene_draws.hpp).
struct Instance {
    vec4 rows[3];
    vec4 tintAndEmission;
};

struct Material {
    vec4 baseColor;
    vec4 scales;  // Normal scale, occlusion strength, alpha cutoff (below zero: hair), alpha.
    vec2 parameters;
    uint albedo;
    uint unused;
    uvec4 maps;
    uvec4 detail;
    uvec4 surface;
};

#ifdef SCENE_INSTANCES
layout(set = 0, binding = 28, std430) readonly buffer Instances { Instance instances[]; };
// Each indirect draw's instances are a range of this list, starting at its firstInstance.
// Low 24 bits: the instance; above them its strength in a blended pass, from 0 to 255.
layout(set = 0, binding = 29, std430) readonly buffer VisibleInstances { uint visibleInstances[]; };

uint instanceIndex() { return visibleInstances[gl_InstanceIndex] & 0xFFFFFFu; }
float blendStrength() { return float(visibleInstances[gl_InstanceIndex] >> 24u) / 255.0; }

vec3 placed(Instance instance, vec3 position) {
    const vec4 point = vec4(position, 1.0);
    return vec3(dot(instance.rows[0], point), dot(instance.rows[1], point), dot(instance.rows[2], point));
}

vec3 unpackDirection(vec2 plane) {
    vec3 direction = vec3(plane, 1.0 - abs(plane.x) - abs(plane.y));
    const float fold = max(-direction.z, 0.0);
    direction.x += direction.x >= 0.0 ? -fold : fold;
    direction.y += direction.y >= 0.0 ? -fold : fold;
    return normalize(direction);
}
#endif

#ifdef SCENE_MATERIALS
layout(set = 0, binding = 30, std430) readonly buffer Materials { Material materials[]; };
#endif
