#ifndef ENGINE_POST_COMMON_GLSL
#define ENGINE_POST_COMMON_GLSL

#include "common/frame.glsl"

layout(set = 0, binding = 2) uniform sampler2D sceneColor;
layout(push_constant) uniform Post {
    vec4 controls;
    vec4 grade;
    vec4 lutMinAndStrength;
    vec4 lutMax;
    uint debugView;
    uint includeUi;
    uint antiAliasing;
} post;

layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 outputColor;

#endif
