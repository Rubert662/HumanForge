#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_nonuniform_qualifier : require

#define ENGINE_WATER 1
#include "post/scene_radiance.glsl"

void main() {
    outputColor = vec4(clamp(sceneRadiance(), 0.0, 65504.0), 1.0);
}
