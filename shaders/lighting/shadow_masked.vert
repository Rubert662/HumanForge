#version 460
#extension GL_GOOGLE_include_directive : require

#define SCENE_INSTANCES
#include "common/scene_data.glsl"

layout(location = 0) in vec3 position;
layout(location = 1) in vec2 uv;
layout(location = 4) in vec4 tint;
layout(location = 5) in uint material;
layout(location = 0) out vec2 textureUv;
layout(location = 1) out float alpha;
layout(location = 2) flat out uint materialIndex;
layout(push_constant) uniform Light { mat4 viewProjection; } light;

void main() {
    const vec3 world = placed(instances[instanceIndex()], position);
    gl_Position = light.viewProjection * vec4(world, 1.0);
    textureUv = uv;
    alpha = tint.a;
    materialIndex = material & 0x003FFFFFu;
}
