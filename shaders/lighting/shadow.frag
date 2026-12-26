#version 460
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_GOOGLE_include_directive : require

layout(set = 0, binding = 0) uniform sampler2D textures[];

layout(location = 0) in vec2 textureUv;
layout(location = 1) in float alpha;
layout(location = 2) flat in uint materialIndex;

#define SCENE_MATERIALS
#include "common/scene_data.glsl"
#include "common/hair.glsl"

void main() {
    const vec4 scales = materials[materialIndex].scales;
    if (scales.z < 0.0) {
        if (hairDiscarded(textureUv, gl_FragCoord.xy, 0.0))
            discard;
        return;
    }
    if (scales.z > 0.0 && (materials[materialIndex].detail.y & 0x1A0u) == 0x100u) {
        // Leaves: gaps no wider than a texel would lie on the ground as rows of dots, so the picture is read somewhat
        // coarser. Whole clusters then let light through or stop it, as they do from up there.
        if (texture(textures[nonuniformEXT(materials[materialIndex].albedo)], textureUv, 1.4).a * scales.w * alpha < scales.z * 0.92)
            discard;
        return;
    }
    if (scales.z > 0.0
            && texture(textures[nonuniformEXT(materials[materialIndex].albedo)], textureUv).a * scales.w * alpha < scales.z)
        discard;
}
