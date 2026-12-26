#version 460
#extension GL_GOOGLE_include_directive : require

#include "common/frame.glsl"

struct Particle { vec4 positionSize; vec4 tint; };
layout(set = 0, binding = 10, std430) readonly buffer Particles { Particle values[]; } particles;
layout(location = 0) out vec2 coordinate;
layout(location = 1) out vec4 color;

void main() {
    const vec2 points[6] = vec2[](vec2(-1,-1), vec2(1,-1), vec2(1,1), vec2(-1,-1), vec2(1,1), vec2(-1,1));
    Particle particle = particles.values[gl_InstanceIndex];
    coordinate = points[gl_VertexIndex];
    vec3 forward = normalize(frame.cameraPosition.xyz - particle.positionSize.xyz);
    vec3 axis = abs(forward.y) < 0.98 ? vec3(0,1,0) : vec3(1,0,0);
    vec3 right = normalize(cross(axis, forward));
    vec3 up = cross(forward, right);
    vec3 position = particle.positionSize.xyz + (right * coordinate.x + up * coordinate.y) * particle.positionSize.w;
    gl_Position = frame.viewProjection * vec4(position, 1.0);
    color = particle.tint;
}
