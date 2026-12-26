#version 460

layout(push_constant) uniform OverlayDraw {
    vec2 extent;
    uint image;
    uint fill;
    vec4 shape;
    vec4 light;
    vec4 glassTint;
} draw;
layout(location = 0) in vec2 position;
layout(location = 1) in vec2 uvInput;
layout(location = 2) in vec4 tintInput;
layout(location = 0) out vec2 uv;
layout(location = 1) out vec4 tint;

void main() {
    gl_Position = vec4(position * 2.0 / draw.extent - 1.0, 0.0, 1.0);
    uv = uvInput;
    tint = tintInput;
}
