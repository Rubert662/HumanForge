#version 460
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_GOOGLE_include_directive : require

// What a live probe sees of a surface: how it reflects and emits light, not the light it receives.

#define SCENE_MATERIALS
#include "common/scene_data.glsl"
#include "common/surface_pack.glsl"

layout(set = 0, binding = 0) uniform sampler2D textures[];

layout(location = 0) in vec3 worldNormal;
layout(location = 1) in vec2 textureUv;
layout(location = 2) in vec4 vertexTint;
layout(location = 3) flat in uint materialIndex;
layout(location = 4) flat in float emission;
layout(location = 5) in vec3 fromProbe;
layout(location = 0) out vec4 reflected;
layout(location = 1) out vec4 placement;  // Octahedral normal; distance, below zero for back faces, zero for none.
layout(location = 2) out vec4 emitted;

void main() {
    const Material material = materials[materialIndex];
    const vec4 base = texture(textures[nonuniformEXT(material.albedo)], textureUv);
    const float metalSample = (material.detail.y & 4u) != 0u ? texture(textures[nonuniformEXT(material.maps.z)], textureUv).b
        : texture(textures[nonuniformEXT(material.maps.z)], textureUv).r;
    const vec3 glow = texture(textures[nonuniformEXT(material.detail.z)], textureUv).rgb;
    if (base.a * material.scales.w * vertexTint.a < abs(material.scales.z))
        discard;
    const vec3 albedo = base.rgb * vertexTint.rgb * material.baseColor.rgb;
    const float metal = clamp(material.parameters.y * metalSample, 0.0, 1.0);
    // Metal passes on less of the light once its highlights are spread out; the rest loses its own reflection.
    reflected = vec4(clamp(albedo * mix(0.96, 0.7, metal), 0.0, 1.0), 1.0);
    const vec3 normal = normalize(worldNormal) * (gl_FrontFacing ? 1.0 : -1.0);
    placement = vec4(octahedralEncode(normal), length(fromProbe) * (gl_FrontFacing ? 1.0 : -1.0), 1.0);
    const vec3 emissive = vec3(unpackHalf2x16(material.surface.x), unpackHalf2x16(material.surface.y).x);
    emitted = vec4(albedo * max(emission, 0.0) + emissive * (glow * (1.0 + clamp(emission, -1.0, 0.0))), 1.0);
}
