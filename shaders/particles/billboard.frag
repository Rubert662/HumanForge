#version 460

layout(location = 0) in vec2 coordinate;
layout(location = 1) in vec4 color;
layout(location = 0) out vec4 outputColor;

void main() {
    float strength = max(0.0, 1.0 - dot(coordinate, coordinate));
    outputColor = vec4(color.rgb * strength * strength * color.a, 0.0);
}
