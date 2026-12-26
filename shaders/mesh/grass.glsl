// Living grass: the blades that mesh/grass_grow.comp has worked out, bent and turned into triangles. GRASS_DEPTH: only
// where the blade is.

#include "common/frame.glsl"
#include "mesh/grass_blades.glsl"

layout(set = 1, binding = 3, std430) readonly buffer Blades { Grown blades[]; };
layout(set = 1, binding = 4, std430) readonly buffer Lists { Draw draws[3]; uint counts[3]; uint starts[3]; uint rooms[3]; };
layout(push_constant) uniform Push { uint level; };

#ifndef GRASS_DEPTH
layout(set = 0, binding = 6) uniform sampler2D shadowMap[30];
layout(location = 0) out vec3 worldPosition;
layout(location = 1) out vec3 bladeNormal;
layout(location = 2) out vec3 bladeColor;
layout(location = 3) out vec3 lightShare;  // Of the sun, of the sky, and how thin the blade is here.
layout(location = 4) out vec3 cameFrom;    // Where the wind had it one frame ago, from here.
#endif
// The depth pass and the shading pass must agree to the last bit.
invariant gl_Position;

#ifndef GRASS_DEPTH
vec3 unpackColor(uint c) {
    const vec3 root = vec3(c & 2047u, c >> 11u & 2047u, c >> 22u) / vec3(2047.0, 2047.0, 1023.0);
    return root * root;
}

float mapShadow(uint map, mat4 light, vec3 at, float bias) {
    const vec4 clip = light * vec4(at, 1.0);
    const vec3 p = clip.xyz / clip.w;
    const vec2 uv = p.xy * 0.5 + 0.5;
    if (p.z <= 0.0 || p.z >= 1.0 || any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0))))
        return 1.0;
    const vec2 size = vec2(textureSize(shadowMap[map], 0));
    const vec2 texel = uv * size - 0.5;
    const vec2 f = fract(texel);
    const vec4 depths = textureGather(shadowMap[map], (floor(texel) + 1.0) / size, 0);
    const vec4 lit = vec4(greaterThanEqual(depths, vec4(p.z - bias)));
    return mix(mix(lit.w, lit.z, f.x), mix(lit.x, lit.y, f.x), f.y);
}

float sunOn(vec3 at, float depth) {
    const vec3 toSun = normalize(frame.toLight.xyz);
    for (uint i = 0u; i < 4u; ++i) {
        if (depth < frame.cascadeEnds[i]) {
            const float perMetre = length(vec3(frame.shadowMatrix[i][0].z, frame.shadowMatrix[i][1].z, frame.shadowMatrix[i][2].z));
            // Blades stand in the ground's own shadow texels: lift the question a little toward the sun.
            return i == 0u ? mapShadow(0u, frame.shadowMatrix[0], at + toSun * (0.03 + frame.shadowTexel[0]), 0.02 * perMetre)
                : i == 1u ? mapShadow(1u, frame.shadowMatrix[1], at + toSun * (0.03 + frame.shadowTexel[1]), 0.02 * perMetre)
                : i == 2u ? mapShadow(2u, frame.shadowMatrix[2], at + toSun * (0.05 + frame.shadowTexel[2]), 0.03 * perMetre)
                : mapShadow(3u, frame.shadowMatrix[3], at + toSun * (0.05 + frame.shadowTexel[3]), 0.03 * perMetre);
        }
    }
    if (frame.farShadow.z == 0.0)
        return 1.0;
    return mapShadow(28u, frame.farShadowMatrices[0], at + toSun * (0.1 + 2.0 * frame.farShadow.x), 0.0);
}
#endif

// A curve that starts upright and bends over: the angle grows along the blade.
vec3 spineAt(vec3 root, vec2 lean, float height, float t, vec3 up) {
    const float tilt = min(length(lean), 1.35), bend = tilt * t;
    const vec2 fall = tilt > 1e-3 ? lean / max(length(lean), 1e-3) : vec2(1.0, 0.0);
    return root + height * t * (up * (1.0 - 0.42 * bend * bend) + vec3(fall.x, 0.0, fall.y) * bend * 0.78);
}

void main() {
    const uint blade = uint(gl_InstanceIndex) * grassBatch + (uint(gl_VertexIndex) >> 3u), corner = uint(gl_VertexIndex) & 7u;
    if (blade >= min(counts[level], rooms[level])) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
#ifndef GRASS_DEPTH
        worldPosition = bladeNormal = bladeColor = lightShare = cameFrom = vec3(0.0);
#endif
        return;
    }
    const Grown it = blades[starts[level] + blade];
    const vec3 root = vec3(it.x, it.y, it.z);
    const vec2 lean = unpackHalf2x16(it.lean), size = unpackHalf2x16(it.size);
    const float height = size.x, width = size.y, far = length(root - frame.cameraPosition.xyz);
    const float pixel = far * 2.0 * frame.lightSlices.w / length(vec3(frame.viewProjection[0].y, frame.viewProjection[1].y, frame.viewProjection[2].y));
    const bool leafy = it.stance >> 31u != 0u;
    const vec2 slope = vec2(it.stance & 1023u, it.stance >> 10u & 1023u) / 1023.0 * 2.0 - 1.0;
    const vec3 groundNormal = vec3(slope.x, sqrt(max(1.0 - dot(slope, slope), 0.0)), slope.y);
#ifndef GRASS_DEPTH
    const vec3 foot = unpackColor(it.foot), tip = unpackColor(it.tip);
#endif
    const float tilt = min(length(lean), 1.35);
    const vec2 fall = tilt > 1e-3 ? lean / max(length(lean), 1e-3) : vec2(1.0, 0.0);

    const uint joints = 3u - level;
    const uint joint = min(corner >> 1u, joints);
    const float t = float(joint) / float(joints);
    const float side_ = joint == joints ? 0.0 : (corner & 1u) == 0u ? -1.0 : 1.0;
    const float bend = tilt * t;
    const vec3 up = normalize(mix(vec3(0.0, 1.0, 0.0), groundNormal, 0.6));
    const vec3 along = vec3(fall.x, 0.0, fall.y);
    const vec3 spine = spineAt(root, lean, height, t, up);
    const float turn = 3.14159265 * float(it.stance >> 20u & 2047u) / 2047.0;
    vec3 across = leafy ? vec3(-fall.y, 0.0, fall.x) : vec3(cos(turn), 0.0, sin(turn));
    // Blades seen edge on would vanish between pixels: turn them a little toward the eye.
    const vec3 toEye = normalize(frame.cameraPosition.xyz - root);
    const vec3 broad = normalize(cross(vec3(0.0, 1.0, 0.0), toEye) + vec3(1e-4, 0.0, 0.0));
    across = normalize(mix(across, broad * (dot(across, broad) < 0.0 ? -1.0 : 1.0), (leafy ? 0.0 : 0.35) + 0.45 * smoothstep(4.0, 16.0, far)));
    const float taper = leafy ? (joint == 0u ? 0.30 : joint == 1u && joints > 1u ? 0.95 : 1.0) : (1.0 - 0.35 * t) * (joints == 1u ? 1.25 : 1.0);
    const vec3 world = spine + across * side_ * width * 0.5 * taper;
    gl_Position = cameraClip(world);
#ifndef GRASS_DEPTH
    worldPosition = world;
    cameFrom = spineAt(root, unpackHalf2x16(it.leant), height, t, up) - spine;
    const vec3 tangent = normalize(up * (1.0 - bend * 0.8) + along * (0.1 + bend));
    vec3 face = cross(across, tangent);
    face *= face.y < 0.0 ? -1.0 : 1.0;
    // Too small to show a dark foot and a light tip, a blade takes on the lawn's average instead.
    const float fine = 1.0 - smoothstep(6.0, 40.0, height / max(pixel, 1e-6));
    // Rounded across its width, and more the lawn's own surface the further away.
    bladeNormal = normalize(mix(normalize(face + across * side_ * 0.55), groundNormal, mix(0.42, 0.88, fine)));
    bladeColor = mix(mix(foot, tip, smoothstep(0.0, 0.85, t)), mix(foot, tip, 0.72), 0.85 * fine);
    const float sunk = leafy ? 0.72 + 0.28 * t : mix(0.42, 1.0, pow(t, 0.7));
    lightShare = vec3(sunOn(world, gl_Position.w) * mix(mix(0.25, 1.0, t), 0.80, 0.85 * fine), mix(sunk, 0.86, 0.90 * fine), mix(t, 0.7, 0.7 * fine));
#endif
}
