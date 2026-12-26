#version 460
#extension GL_GOOGLE_include_directive : require

#define SCENE_INSTANCES
#include "common/frame.glsl"
#include "common/scene_data.glsl"

layout(location = 0) in vec3 position;
invariant gl_Position;

void main() {
    const vec3 world = placed(instances[instanceIndex()], position);
    gl_Position = cameraClip(world);
}
