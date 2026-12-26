#version 460

// Offset from a pixel's place on the screen to where its surface was last frame.
layout(location = 0) in vec4 currentClip;
layout(location = 1) in vec4 previousClip;
layout(location = 0) out vec4 velocity;

void main() {
    velocity = vec4(previousClip.w > 0.0 ? (previousClip.xy / previousClip.w - currentClip.xy / currentClip.w) * 0.5 : vec2(50.0), 0.0, 0.0);
}
