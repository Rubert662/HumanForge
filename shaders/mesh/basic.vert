#version 460
#extension GL_GOOGLE_include_directive : require

#define SCENE_INSTANCES
#include "common/frame.glsl"
#include "common/scene_data.glsl"
#include "common/wind.glsl"
#include "common/thin.glsl"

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
layout(location = 5) out vec3 worldPosition;
layout(location = 6) out vec4 worldTangent;
layout(location = 7) flat out float strength;
layout(location = 8) out float heightAbove;  // Over the object's own origin, for surfaces that change from the foot up.
layout(location = 9) out vec3 cameFrom;     // Where the wind had it one frame ago, from here.
// The depth prepass and the shading pass must produce bit-identical depth for the EQUAL test.
invariant gl_Position;

void main() {
    const Instance instance = instances[instanceIndex()];
    const vec3 rest = placed(instance, position);
    const vec3 world = thickened(swayed(rest, instance, material), instance, normal, material);
    cameFrom = (material & 0x40000000u) != 0u ? swayedAt(rest, instance, material, frame.before.x) - world : vec3(0.0);
    gl_Position = cameraClip(world);
    worldPosition = world;
    heightAbove = world.y - instance.rows[1].w;
    const mat3 linear = transpose(mat3(instance.rows[0].xyz, instance.rows[1].xyz, instance.rows[2].xyz));
    worldNormal = transpose(inverse(linear)) * unpackDirection(normal);
    worldTangent = vec4(linear * unpackDirection(tangent),
        ((material >> 31u) != 0u ? -1.0 : 1.0) * sign(determinant(linear)));
    textureUv = uv;
    vertexTint = vec4(tint.rgb * instance.tintAndEmission.rgb, tint.a);
    materialIndex = material & 0x003FFFFFu;
    emission = instance.tintAndEmission.a;
    strength = blendStrength();
}
