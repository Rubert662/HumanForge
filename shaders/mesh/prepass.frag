#version 460
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_GOOGLE_include_directive : require

// Depth prepass of cutout materials: repeats the shading pass's cutout test. Opaque ones run no fragment stage.

layout(set = 0, binding = 0) uniform sampler2D textures[];

layout(location = 0) in vec2 textureUv;
layout(location = 1) in float alpha;
layout(location = 2) flat in uint materialIndex;

#define SCENE_MATERIALS
#include "common/scene_data.glsl"
#include "common/hair.glsl"
#include "common/frame.glsl"
#include "common/leaves.glsl"

void main() {
    const vec4 scales = materials[materialIndex].scales;
    if (scales.z < 0.0) {
        if (hairDiscarded(textureUv, gl_FragCoord.xy, frame.temporalJitter.w))
            discard;
        return;
    }
    if (scales.z > 0.0 && (materials[materialIndex].detail.y & 0x1A0u) == 0x100u) {
        if (leavesDiscarded(materials[materialIndex].albedo, textureUv, dFdx(textureUv), dFdy(textureUv), scales.w * alpha,
                scales.z, gl_FragCoord.xy, frame.temporalJitter.w))
            discard;
        return;
    }
    if (scales.z > 0.0
            && texture(textures[nonuniformEXT(materials[materialIndex].albedo)], textureUv).a * scales.w * alpha < scales.z)
        discard;
}
