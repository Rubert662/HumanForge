#version 460
#extension GL_GOOGLE_include_directive : require

#define SCENE_INSTANCES
#include "common/scene_data.glsl"

layout(location = 0) in vec3 position;
layout(location = 1) in vec2 uv;
layout(location = 2) in vec2 normal;
layout(location = 3) in vec2 tangent;
layout(location = 4) in vec4 tint;
layout(location = 5) in uint material;

layout(location = 0) out vec3 worldNormal;
layout(location = 1) out vec2 textureUv;
layout(location = 2) out vec4 vertexTint;
layout(location = 3) flat out uint materialIndex;
layout(location = 4) flat out float emission;
layout(location = 5) out vec3 fromProbe;

layout(push_constant) uniform Face {
    mat4 viewProjection;
    vec4 eye;
} face;

void main() {
    const Instance instance = instances[instanceIndex()];
    const vec3 world = placed(instance, position);
    gl_Position = face.viewProjection * vec4(world, 1.0);
    const mat3 linear = transpose(mat3(instance.rows[0].xyz, instance.rows[1].xyz, instance.rows[2].xyz));
    worldNormal = transpose(inverse(linear)) * unpackDirection(normal);
    textureUv = uv;
    vertexTint = vec4(tint.rgb * instance.tintAndEmission.rgb, tint.a);
    materialIndex = material & 0x003FFFFFu;
    emission = instance.tintAndEmission.a;
    fromProbe = world - face.eye.xyz;
}
