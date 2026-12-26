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
layout(location = 4) in vec4 tint;
layout(location = 5) in uint material;
layout(location = 0) out vec2 textureUv;
layout(location = 1) out float alpha;
layout(location = 2) flat out uint materialIndex;
invariant gl_Position;

void main() {
    const Instance instance = instances[instanceIndex()];
    const vec3 world = thickened(swayed(placed(instance, position), instance, material), instance, normal, material);
    gl_Position = cameraClip(world);
    textureUv = uv;
    alpha = tint.a;
    materialIndex = material & 0x003FFFFFu;
}
