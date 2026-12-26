#version 460
#extension GL_GOOGLE_include_directive : require

#define SCENE_INSTANCES
#include "common/scene_data.glsl"

layout(location = 0) in vec3 position;
layout(push_constant) uniform Light { mat4 viewProjection; } light;

void main() {
    const vec3 world = placed(instances[instanceIndex()], position);
    gl_Position = light.viewProjection * vec4(world, 1.0);
}
