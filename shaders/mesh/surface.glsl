// The shading of every mesh: basic.frag draws into the scene, late.frag (ENGINE_LATE) over the finished one.

#include "common/frame.glsl"
#include "common/lights.glsl"
#include "common/hair.glsl"
#define SCENE_MATERIALS
#include "common/scene_data.glsl"
#include "common/surface_pack.glsl"
#include "common/gloss.glsl"

layout(constant_id = 0) const bool encodeSrgb = false;
layout(constant_id = 1) const uint debugView = 0;
// 0: opaque. 1: blended over the opaque scene. 2: blended over the finished scene, so it brings its own haze.
// 3: like 2, but only where 1 found no opaque surface behind it.
layout(constant_id = 2) const uint blending = 0;
layout(set = 0, binding = 0) uniform sampler2D textures[];
#include "common/probe_lookup.glsl"
#ifdef ENGINE_LATE
layout(set = 0, binding = 9) uniform sampler2D clouds;
layout(set = 0, binding = 2) uniform sampler2D sceneColor;
#endif
layout(set = 0, binding = 6) uniform sampler2D shadowMap[4 + localShadowSlots + 2];

layout(location = 0) in vec3 worldNormal;
layout(location = 1) in vec2 textureUv;
layout(location = 2) in vec4 vertexTint;
layout(location = 3) flat in uint materialIndex;
layout(location = 4) flat in float emission;
layout(location = 5) in vec3 worldPosition;
layout(location = 6) in vec4 worldTangent;
layout(location = 7) flat in float strength;
layout(location = 8) in float heightAbove;
layout(location = 0) out vec4 color;
#ifndef ENGINE_LATE
layout(location = 1) out uvec2 surfaceData;
layout(location = 2) out vec4 surfaceMotion;
layout(location = 9) in vec3 cameFrom;
#endif
#ifdef ENGINE_GLOSS
layout(early_fragment_tests) in;  // Only what stays visible may store.
layout(set = 0, binding = 38, rg32ui) uniform writeonly uimage2D glossOut;
#endif

#include "common/fog.glsl"
#ifdef ENGINE_LATE
#define ENGINE_VOLUME_LOOKUP
#include "common/volume.glsl"
#endif

Material material;  // This pixel's entry of the material table, loaded by main().

vec3 srgb(vec3 linearColor) {
    return mix(linearColor * 12.92, 1.055 * pow(linearColor, vec3(1.0 / 2.4)) - 0.055,
        greaterThan(linearColor, vec3(0.0031308)));
}

#include "common/leaves.glsl"

vec4 sampleMap(uint slot, vec2 uv, vec2 dx, vec2 dy) {
    return textureGrad(textures[nonuniformEXT(slot)], uv, dx, dy);
}

float reliefDepth(vec2 uv, vec2 dx, vec2 dy) {
    vec4 field = sampleMap(material.detail.x, uv, dx, dy);
    return 1.0 - ((material.detail.y & 128u) != 0u ? field.a : field.r);
}

vec2 parallax(vec2 uv, vec3 view, vec2 dx, vec2 dy) {
    if (material.detail.x == 0 || (material.detail.y & 32u) != 0u || view.z <= 0.04)  // fabric: detail.x is its weave
        return uv;
    bool packedHeight = (material.detail.y & 128u) != 0u;
    float span = packedHeight ? unpackHalf2x16(material.detail.y).y : 0.045;
    vec2 relief = view.xy / max(view.z, 0.12) * span;
    float footprint = max(max(length(dx), length(dy)), 1e-5);
    float displacementPixels = length(relief) / footprint;
    if (displacementPixels < 0.6)
        return uv;
    float steps = clamp(ceil(8.0 + displacementPixels * 1.7), 8.0, 28.0);
    float layer = 1.0 / steps;
    vec2 displacement = relief * layer * smoothstep(0.6, 1.35, displacementPixels);
    float depth = 0.0;
    if (packedHeight) uv += displacement * steps * .5;
    float height = reliefDepth(uv, dx, dy);
    for (int i = 0; i < 28 && depth < height; ++i) {
        uv -= displacement;
        depth += layer;
        height = reliefDepth(uv, dx, dy);
    }
    vec2 previous = uv + displacement;
    float after = depth - height;
    float before = reliefDepth(previous, dx, dy) - (depth - layer);
    return mix(uv, previous, clamp(after / max(after + before, 1e-5), 0.0, 1.0));
}

float linearDepth() {
    float nearClip = frame.clip.x;
    float farClip = frame.clip.y;
    return nearClip * farClip / (farClip - gl_FragCoord.z * (farClip - nearClip));
}

// A continuously varying world-anchored kernel avoids re-rolling the shadow
// pattern on every pixel crossed during a slow pan.
float filterRotation() {
    return dot(mod(worldPosition, vec3(128.0)), vec3(19.0, 13.0, 23.0)) * (6.28318530718 / 128.0);
}

mat2 rotation(float angle) {
    float c = cos(angle);
    float s = sin(angle);
    return mat2(c, s, -s, c);
}

struct ShadowReceiver {
    vec2 center;
    vec2 depthSlope;
    float depth;
    ivec2 extent;
};

float receiverPlaneDepth(ShadowReceiver receiver, vec2 tap) {
    return receiver.depth + dot(receiver.depthSlope, tap - receiver.center);
}

float shadowSeparation(uint cascade, ShadowReceiver receiver, ivec2 tap) {
    tap = clamp(tap, ivec2(0), receiver.extent - 1);
    float depth = texelFetch(shadowMap[nonuniformEXT(cascade)], tap, 0).r;
    return receiverPlaneDepth(receiver, vec2(tap)) - depth;
}

// Skin under a low sun: a face is a few dozen sun-shadow texels across, and where it grazes the light its own facets
// fall in and out of the map in hard-edged stains. Such a receiver stands further off its surface, and passes from
// lit to shadowed over this much depth (in the map's units) instead of at once. Zero for everything else.
float shadowEase = 0.0;
bool easedShadow = false;
bool softSurface = false;  // Skin or cloth: finely bent, in flat facets.

float bilinearShadow(uint cascade, ShadowReceiver receiver, vec2 location) {
    vec2 fraction = fract(location);
    vec2 tap = floor(location);
    // All four depths in one read: lower left, lower right, upper right, upper left.
    vec4 depths = textureGather(shadowMap[nonuniformEXT(cascade)], (tap + 1.0) / vec2(receiver.extent), 0);
    vec2 last = vec2(receiver.extent - 1);
    vec2 low = clamp(tap, vec2(0.0), last);
    vec2 high = clamp(tap + 1.0, vec2(0.0), last);
    vec4 planes = vec4(receiverPlaneDepth(receiver, vec2(low.x, high.y)), receiverPlaneDepth(receiver, high),
        receiverPlaneDepth(receiver, vec2(high.x, low.y)), receiverPlaneDepth(receiver, low));
    vec4 lit = shadowEase > 0.0 ? 1.0 - smoothstep(vec4(0.0), vec4(shadowEase), planes - depths)
        : vec4(lessThanEqual(planes - depths, vec4(0.0)));
    return mix(mix(lit.w, lit.z, fraction.x), mix(lit.x, lit.y, fraction.x), fraction.y);
}

// A simplified surface can lie below the one that casts; starting this much higher keeps it from shadowing itself.
float detailBias() {
    return frame.farShadow.w * linearDepth();
}

float cascadeShadow(uint cascade, vec3 normal, float ndotl) {
    float worldTexel = frame.shadowTexel[cascade];
    float worldBias = worldTexel * mix(0.68, 0.18, clamp(ndotl, 0.0, 1.0)) + detailBias();
    if (easedShadow)
        worldBias += min(worldTexel * mix(1.9, 0.5, clamp(ndotl * 1.6, 0.0, 1.0)), 0.006);
    mat4 lightMatrix = frame.shadowMatrix[cascade];
    vec4 projected = lightMatrix * vec4(worldPosition + normal * worldBias, 1.0);
    vec3 p = projected.xyz / projected.w;
    vec2 uv = p.xy * 0.5 + 0.5;
    if (p.z <= 0.0 || p.z >= 1.0 || any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0))))
        return 1.0;

    // Orthographic rows give the receiver-plane depth change per shadow texel.
    mat3 axes = transpose(mat3(lightMatrix));
    float depthPerMeter = length(axes[2]);
    shadowEase = easedShadow ? min(worldTexel * 2.5, 0.008) * depthPerMeter : 0.0;
    vec2 slope = vec2(dot(normal, normalize(axes[0])), dot(normal, normalize(axes[1])))
        * (depthPerMeter * worldTexel / max(ndotl, 0.075));
    ivec2 size = textureSize(shadowMap[nonuniformEXT(cascade)], 0);
    ShadowReceiver receiver = ShadowReceiver(uv * vec2(size) - 0.5, slope,
        p.z - max(0.0007, worldTexel * 0.08) * depthPerMeter, size);

    const vec2 search[5] = vec2[](vec2(0.0), vec2(-1.45, -1.45), vec2(1.45, -1.45),
        vec2(-1.45, 1.45), vec2(1.45, 1.45));
    float blockers = 0.0;
    float separation = 0.0;
    for (int i = 0; i < 5; ++i) {
        ivec2 tap = ivec2(floor(receiver.center + search[i] + 0.5));
        float distance = shadowSeparation(cascade, receiver, tap);
        if (distance > 0.0) {
            blockers += 1.0;
            separation += distance;
        }
    }
    float center = bilinearShadow(cascade, receiver, receiver.center);
    // The sun's angular radius converts the mean blocker distance to a penumbra.
    // Bright sky around the sun widens it a little.
    const float solarRadius = 0.0068;
    float radius = min(separation * solarRadius / (max(blockers, 1.0) * depthPerMeter * worldTexel), 4.0);
    // Retain a sub-texel reconstruction footprint on hard edges and
    // narrow railings instead of switching to one comparison at contact.
    radius = sqrt(radius * radius + 0.64);
    float angle = filterRotation();
    // Two pairs at different reach fill the disk as it turns from frame to frame: a ring would leave the map's texels showing
    // through the shade of leaves as rows of dots.
    float open = smoothstep(0.95, 1.5, radius);
    vec2 a = vec2(cos(angle), sin(angle)) * radius * mix(1.0, 0.62, open);
    vec2 b = vec2(-sin(angle), cos(angle)) * radius * mix(1.0, 1.12, open);
    float soft = (bilinearShadow(cascade, receiver, receiver.center + a)
        + bilinearShadow(cascade, receiver, receiver.center - a)
        + bilinearShadow(cascade, receiver, receiver.center + b)
        + bilinearShadow(cascade, receiver, receiver.center - b)) * 0.25;
    return mix(center, soft, 0.69 + 0.21 * open);
}

float finiteLocalShadow(uint mapIndex, ShadowReceiver receiver, float receiverDistance, LocalLight source,
    float tangent) {
    const vec2 taps[8] = vec2[](vec2(1,0),vec2(0,1),vec2(-1,0),vec2(0,-1),
        vec2(0.707,0.707),vec2(-0.707,0.707),vec2(-0.707,-0.707),vec2(0.707,-0.707));
    float farPlane = source.positionRange.w;
    float nearPlane = source.shadow.z;
    float focalPixels = 0.5 * float(receiver.extent.x) / tangent;
    float search = clamp(focalPixels * source.cone.w / receiverDistance, 1.0, 20.0);
    float separation = 0.0;
    float count = 0.0;
    float angle = filterRotation();
    mat2 turn = rotation(angle);
    bool anyOccluder = false;
    for (int i = -1; i < 8; ++i) {
        vec2 offset = i < 0 ? vec2(0) : turn * taps[i] * search * (i < 4 ? 0.45 : 0.95);
        ivec2 tap = clamp(ivec2(floor(receiver.center + offset + 0.5)), ivec2(0), receiver.extent - 1);
        float depth = texelFetch(shadowMap[nonuniformEXT(mapIndex)], tap, 0).r;
        float gap = receiverPlaneDepth(receiver, vec2(tap)) - depth;
        if (gap > 0.0) {
            anyOccluder = true;
            float blocker = nearPlane * farPlane / (farPlane - depth * (farPlane - nearPlane));
            float difference = receiverDistance - blocker;
            if (difference > 0.004) {
                separation += difference / max(blocker, nearPlane);
                count += 1.0;
            }
        }
    }
    // Nothing in front of the receiver anywhere the penumbra could reach: fully lit. Only trusted when the
    // search taps are spread wider than the smallest filter, so they cover its footprint.
    if (!anyOccluder && search >= 2.5)
        return 1.0;
    // At least one texel of filtering so sharp contact edges do not show the map's stair steps.
    float radius = clamp(search * separation / max(count, 1.0), 1.0, 26.0);
    // A golden-angle (Vogel) disk rotated per pixel avoids the rings a fixed tap table leaves.
    float filtered = 0.0;
    for (int i = 0; i < 16; ++i) {
        float r = sqrt((float(i) + 0.5) / 16.0);
        float theta = float(i) * 2.39996323 + angle;
        filtered += bilinearShadow(mapIndex, receiver, receiver.center + vec2(cos(theta), sin(theta)) * (r * radius));
    }
    return filtered * 0.0625;
}

// Visibility of a shadowed spot or point light. A point light uses six slots in +X, -X, +Y, -Y, +Z, -Z order.
float localVisibility(vec3 geometricNormal, vec3 incoming, LocalLight source) {
    uint slot = uint(source.cone.z) - 1u;
    bool spot = source.cone.y > 0.5;
    float tangent = pointFaceTangent;
    if (spot) {
        float cosine = source.directionOuter.w;
        tangent = sqrt(max(1.0 - cosine * cosine, 1e-6)) / max(cosine, 0.001);
    } else {
        vec3 away = -incoming;
        vec3 axis = abs(away);
        uint face = axis.x >= axis.y && axis.x >= axis.z ? (away.x >= 0.0 ? 0u : 1u)
            : axis.y >= axis.z ? (away.y >= 0.0 ? 2u : 3u) : (away.z >= 0.0 ? 4u : 5u);
        slot += face;
    }
    if (slot >= localShadowSlots)
        return 1.0;
    uint mapIndex = 4u + slot;
    mat4 lightMatrix = frame.spotShadowMatrices[slot];
    ivec2 size = textureSize(shadowMap[nonuniformEXT(mapIndex)], 0);
    float facing = max(dot(geometricNormal, incoming), 0.0);
    // Offset along the normal by about one shadow texel at the receiver, more at grazing angles.
    float lightDistance = length(worldPosition - source.positionRange.xyz);
    float texelWorld = 2.0 * lightDistance * tangent / float(size.x);
    float normalOffset = max(texelWorld * mix(2.0, 0.75, facing), 0.0008) * source.shadow.y;
    // Skin that grazes a lamp: its flat facets fall in and out of the map one by one, so it stands further off.
    if (softSurface)
        normalOffset = max(normalOffset, mix(0.0024, 0.0010, smoothstep(0.05, 0.55, facing)));
    vec3 receiver = worldPosition + geometricNormal * normalOffset;
    vec4 clip = lightMatrix * vec4(receiver, 1.0);
    if (clip.w <= 0.0 || clip.z <= 0.0 || clip.z >= clip.w)
        return 1.0;
    vec3 projected = clip.xyz / clip.w;
    vec2 st = projected.xy * 0.5 + 0.5;
    vec2 pixel = st * vec2(size) - 0.5;
    float depthBias = 0.00012 * source.shadow.x;
    if (source.cone.w > 0.0) {
        // Project the tangent plane into the shadow image for slope-corrected filter taps.
        vec3 right = vec3(lightMatrix[0].x, lightMatrix[1].x, lightMatrix[2].x);
        vec3 up = vec3(lightMatrix[0].y, lightMatrix[1].y, lightMatrix[2].y);
        vec3 ray = (receiver - source.positionRange.xyz) / clip.w;
        float normalAlongRay = dot(ray, geometricNormal);
        float nearPlane = source.shadow.z;
        float projectionDepth = nearPlane * source.positionRange.w / (source.positionRange.w - nearPlane);
        float depthSlope = -2.0 * projectionDepth /
            (float(size.x) * clip.w * min(normalAlongRay, -0.06));
        vec2 slope = depthSlope * vec2(dot(right, geometricNormal) / dot(right, right),
            dot(up, geometricNormal) / dot(up, up));
        return finiteLocalShadow(mapIndex, ShadowReceiver(pixel, slope, projected.z - depthBias, size),
            clip.w, source, tangent);
    }
    ivec2 nearest = ivec2(floor(pixel));
    vec2 fraction = fract(pixel);
    float visibility = 0.0;
    for (int y = -1; y <= 2; ++y) {
        for (int x = -1; x <= 2; ++x) {
            ivec2 tap = nearest + ivec2(x, y);
            vec2 weight = max(vec2(0.0), 2.0 - abs(vec2(x, y) - fraction));
            if (any(lessThan(tap, ivec2(0))) || any(greaterThanEqual(tap, size))) {
                visibility += weight.x * weight.y;
            } else {
                float depth = texelFetch(shadowMap[nonuniformEXT(mapIndex)], tap, 0).r;
                visibility += weight.x * weight.y * step(projected.z - depthBias, depth);
            }
        }
    }
    return visibility / 16.0;
}

// One of the wide sun maps around the camera. The second value tells how far inside its edge the surface is.
vec2 farShadowMap(uint map, vec3 normal, float ndotl) {
    float worldTexel = frame.farShadow[map];
    mat4 lightMatrix = frame.farShadowMatrices[map];
    vec4 projected = lightMatrix * vec4(worldPosition + normal * (worldTexel * mix(1.5, 0.8, ndotl) + detailBias()), 1.0);
    vec3 p = projected.xyz;
    float inside = 1.0 - smoothstep(0.78, 0.98, max(abs(p.x), abs(p.y)));
    if (inside <= 0.0 || p.z <= 0.0 || p.z >= 1.0)
        return vec2(1.0, inside);
    mat3 axes = transpose(mat3(lightMatrix));
    float depthPerMeter = length(axes[2]);
    vec2 slope = vec2(dot(normal, normalize(axes[0])), dot(normal, normalize(axes[1])))
        * (depthPerMeter * worldTexel / max(ndotl, 0.15));
    uint slot = 4u + localShadowSlots + map;
    ivec2 size = textureSize(shadowMap[nonuniformEXT(slot)], 0);
    ShadowReceiver receiver = ShadowReceiver((p.xy * 0.5 + 0.5) * vec2(size) - 0.5, slope,
        p.z - worldTexel * 0.5 * depthPerMeter, size);
    float lit = 0.0;
    for (int i = 0; i < 4; ++i)
        lit += bilinearShadow(slot, receiver, receiver.center + vec2((i & 1) * 1.3 - 0.65, (i >> 1) * 1.3 - 0.65));
    return vec2(lit * 0.25, inside);
}

// Sun shadows beyond the cascades, fading out at the end of the wider map.
float farShadow(vec3 normal, float ndotl) {
    if (frame.farShadow.z == 0.0)
        return 1.0;
    vec2 near = farShadowMap(0, normal, ndotl);
    if (near.y >= 1.0)
        return near.x;
    vec2 wide = farShadowMap(1, normal, ndotl);
    return mix(mix(1.0, wide.x, wide.y), near.x, near.y);
}

float shadow(vec3 normal, float ndotl) {
    float depth = linearDepth();
    if (depth >= frame.cascadeEnds.w)
        return farShadow(normal, ndotl);
    uint cascade = uint(depth > frame.cascadeEnds.x) + uint(depth > frame.cascadeEnds.y)
        + uint(depth > frame.cascadeEnds.z);
    float current = cascadeShadow(cascade, normal, ndotl);
    float end = frame.cascadeEnds[cascade];
    float start = cascade == 0 ? frame.clip.x : frame.cascadeEnds[cascade - 1];
    float blend = smoothstep(mix(start, end, 0.86), end, depth);
    if (blend > 0.0)
        current = mix(current, cascade < 3 ? cascadeShadow(cascade + 1, normal, ndotl)
                                                : farShadow(normal, ndotl), blend);
    return current;
}

float distribution(float ndoth, float alpha2) {
    float denominator = ndoth * ndoth * (alpha2 - 1.0) + 1.0;
    return alpha2 / (pi * denominator * denominator);
}

float visibility(float ndotv, float ndotl, float alpha2) {
    float a = ndotl * sqrt(ndotv * ndotv * (1.0 - alpha2) + alpha2);
    float b = ndotv * sqrt(ndotl * ndotl * (1.0 - alpha2) + alpha2);
    return 0.5 / max(a + b, 1e-5);
}

vec3 fresnel(float vdoth, vec3 f0) {
    // Rounding can take the cosine past one, where pow() has no result.
    const float away = max(1.0 - vdoth, 0.0);
    const float away2 = away * away;
    return f0 + (1.0 - f0) * (away2 * away2 * away);
}

// Optional layers on top of the base GGX lobe, from the glTF clearcoat and sheen extensions.
struct Layers {
    vec3 energy;        // Multiple-scattering compensation for the base specular lobe.
    float clearcoat;
    float coatAlpha2;
    vec3 coatNormal;
    vec3 sheen;
    float sheenRoughness;
    uint kind;          // 0 standard, 1 skin, 2 hair, 3 foliage, 4 eye.
    vec3 strand;        // Hair: the fibre direction.
    vec3 smoothNormal;  // Skin: the interpolated surface normal, without pores; diffuse light scatters past them.
    vec3 scatter;       // Skin: how far light wraps past the terminator per channel, from the surface's curvature.
};

// Skin scatters light a fixed distance (red millimetres, blue a fraction of one), so how far it wraps round a
// form depends on how tightly the form curves: a cheek barely, a nose or an ear a lot.
vec3 skinScatter(vec3 smoothNormal) {
    vec3 nx = dFdx(smoothNormal), ny = dFdy(smoothNormal);
    vec3 px = dFdx(worldPosition), py = dFdy(worldPosition);
    float curvature = sqrt((dot(nx, nx) + dot(ny, ny)) / max(dot(px, px) + dot(py, py), 1e-12));
    // Derivatives are shared by blocks of four pixels, so compress the range: a jump between blocks stays unseen.
    curvature = 14.0 * pow(clamp(curvature, 5.0, 70.0) / 14.0, 0.6);
    return curvature * vec3(0.0076, 0.0033, 0.0019);      // More red than this, and noses glow orange in hard light.
}

// Sweat stands in fine beads, a third of a millimetre to one across, scattered over the skin. Returns the slope of
// the bead under this point in the surface's own axes, and in z how much of it is bead.
vec3 sweatBeads(vec2 millimetres, float amount) {
    vec2 cell = floor(millimetres / 1.9);
    vec3 result = vec3(0.0);
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            vec2 at = cell + vec2(x, y);
            vec3 random = fract(sin(vec3(dot(at, vec2(127.1, 311.7)), dot(at, vec2(269.5, 183.3)), dot(at, vec2(419.2, 371.9)))) * 43758.5453);
            if (random.z > amount)
                continue;
            vec2 offset = millimetres - (at + 0.2 + 0.6 * random.xy) * 1.9;
            float radius = mix(0.18, 0.5, fract(random.z * 91.7) * fract(random.x * 57.3));
            float inside = dot(offset, offset) / (radius * radius);
            if (inside < 1.0)
                result = vec3(offset / radius * 1.1, smoothstep(1.0, 0.7, inside));
        }
    }
    return result;
}

// Light entering beside a shadow's edge leaves inside it, red the furthest: the penumbra turns warm.
vec3 skinPenumbra(float visibility) {
    return pow(vec3(clamp(visibility, 0.0, 1.0)), vec3(0.8, 0.96, 1.02));
}

// Skin's diffuse normals, one per colour channel: light diffuses under the surface before it leaves, red
// furthest, so diffuse shading sees a smoothed surface. Only a millimetre or two is lost: creases and leather stay.
mat3 skinDiffuseNormals(vec3 detailed, vec3 smoothed) {
    return mat3(normalize(mix(detailed, smoothed, 0.62)), normalize(mix(detailed, smoothed, 0.42)),
        normalize(mix(detailed, smoothed, 0.30)));
}

#ifdef ENGINE_SURFACE_HOOK
// How much of the normal map and of the reflections a game wants to see here; its hook may lower them.
float surfaceRelief = 1.0;
float surfaceShine = 1.0;
// How high (as a sine) houses and trees stand round about. Sky reflections below that are dimmed, as they hide it.
float surfaceClutter = 0.0;
#endif

const uint surfaceSkin = 1u;
const uint surfaceHair = 2u;
const uint surfaceFoliage = 3u;
const uint surfaceEye = 4u;

// Kajiya-Kay strand highlight with Scheuermann's two shifted lobes: a white reflection off the cuticle
// and a broader, hair-coloured one that has passed through the fibre.
float strandHighlight(vec3 strand, vec3 halfway, float exponent) {
    float along = dot(strand, halfway);
    float across = sqrt(max(1.0 - along * along, 0.0));
    return pow(across, exponent) * smoothstep(-1.0, 0.0, along) * (exponent + 2.0) / (2.0 * pi);
}

vec3 hairDirect(vec3 normal, vec3 view, vec3 light, vec3 albedo, vec3 strand) {
    float facing = dot(normal, light);
    if (facing <= -0.35)
        return vec3(0.0);
    vec3 halfway = normalize(view + light + vec3(0.0, 0.0, 1e-8));
    float wrap = clamp((facing + 0.35) / 1.35, 0.0, 1.0);
    vec3 primary = normalize(strand - normal * 0.09);
    vec3 secondary = normalize(strand + normal * 0.13);
    // Moderate exponents: each ribbon stands for many fibres whose tangents scatter, and a needle-sharp lobe
    // on thin geometry sparkles from pixel to pixel.
    // The cuticle reflection is weak (about 4% at normal incidence) and spread by many fibres: on dark hair
    // a brighter one clips to white streaks. Tint it slightly toward the hair's own colour.
    vec3 cuticle = mix(vec3(1.0), albedo / max(max(albedo.r, max(albedo.g, albedo.b)), 1e-3), 0.5);
    // Kajiya-Kay lobes stay wide around the fibre, so at full strength several lights always land one
    // somewhere and wash dark hair out; these weights keep the highlight a sheen on the hair's own colour.
    vec3 highlight = cuticle * 0.0012 * strandHighlight(primary, halfway, 78.0)
        + albedo * 0.17 * strandHighlight(secondary, halfway, 20.0);
    // Kajiya-Kay alone depends only on the angle to the fibre, which for hanging hair lit from head height is
    // near 90 degrees everywhere: the whole head lights up. The hair mass's own surface decides where the
    // band falls: only where it faces the half vector.
    float band = max(dot(normal, halfway), 0.0);
    // Light from behind goes through the fibres at the edge of the head and comes out in their own colour, brighter
    // than they ever look from in front.
    float rim = 1.0 - abs(dot(normal, view));
    vec3 through = pow(albedo, vec3(0.62)) * (0.34 * rim * rim * pow(max(dot(-view, light), 0.0), 3.0));
    return (albedo / pi + highlight * band * band) * wrap + through * clamp((facing + 0.35) * 2.5, 0.0, 1.0);
}

// Charlie sheen distribution with the Neubelt-Pettineo visibility term (cloth and velvet).
float sheenDistribution(float ndoth, float roughness) {
    float inverse = 1.0 / max(roughness * roughness, 0.0025);
    float sin2 = max(1.0 - ndoth * ndoth, 0.0078125);
    return (2.0 + inverse) * pow(sin2, inverse * 0.5) / (2.0 * pi);
}

// How much of a light reaches a surface before its shadow: zero once the surface turns away. Judged on the
// interpolated normal, so the terminator follows the smooth surface instead of stepping triangle by
// triangle; skin, whose light wraps past the terminator, fades out further round.
float lightGate(vec3 smoothNormal, vec3 light, uint kind) {
    if (kind == surfaceFoliage)
        return 1.0;  // Light also comes through leaves from behind.
    float facing = dot(smoothNormal, light);
    return kind == surfaceSkin ? smoothstep(-0.16, 0.2, facing)
        : kind == surfaceEye ? smoothstep(-0.6, 0.2, facing)
        : kind == surfaceHair ? smoothstep(-0.3, 0.1, facing) : smoothstep(0.0, 0.055, facing);
}

// The normal a shadow lookup offsets and slopes along: the flat triangle's while it faces the light,
// otherwise the smooth normal, tipped just far enough toward the light for the receiver bias to work.
vec3 shadowNormal(vec3 geometricNormal, vec3 smoothNormal, vec3 light) {
    float incidence = dot(geometricNormal, light);
    vec3 n = normalize(mix(smoothNormal, geometricNormal, smoothstep(0.035, 0.16, incidence)));
    return normalize(n + light * max(0.0, 0.05 - dot(n, light)));
}

vec3 reflectedDirect(vec3 normal, vec3 view, vec3 light, vec3 albedo, vec3 f0, float alpha2, float metal,
    Layers layers) {
    if (layers.kind == surfaceHair)
        return hairDirect(normal, view, light, albedo, layers.strand);
    if (layers.kind == surfaceFoliage) {
        // Leaves: soft front light over the crown's normals, and light through the blade, yellower and brightest
        // when looking toward its source.
        float front = clamp((dot(normal, light) + 0.35) / 1.82, 0.0, 1.0);
        float through = clamp(0.35 - 0.65 * dot(normal, light), 0.0, 1.0);
        float toward = pow(clamp(dot(-view, light), 0.0, 1.0), 3.0);
        vec3 blade = albedo * vec3(1.10, 1.24, 0.46);
        vec3 half_ = normalize(view + light + vec3(0.0, 0.0, 1e-8));
        float gloss = distribution(max(dot(normal, half_), 0.0), max(alpha2, 0.09)) * 0.0055 * front;
        return (albedo * front + blade * through * (0.40 + 1.30 * toward)) / pi + vec3(gloss);
    }
    float facing = dot(normal, light);
    float ndotl = max(facing, 0.0);
    // Skin: light scattered under the surface wraps past the terminator, red travelling furthest, over
    // normals smoothed per channel. Fully lit skin keeps its own colour: only the falloff changes.
    vec3 diffuseFactor = vec3(ndotl);
    if (layers.kind == surfaceSkin) {
        mat3 soft = skinDiffuseNormals(normal, layers.smoothNormal);
        vec3 channelFacing = vec3(dot(soft[0], light), dot(soft[1], light), dot(soft[2], light));
        vec3 wrapped = clamp((channelFacing + layers.scatter) / (1.0 + layers.scatter), 0.0, 1.0);
        diffuseFactor = pow(wrapped, 1.0 + layers.scatter);
        if (ndotl <= 0.0 && diffuseFactor == vec3(0.0))
            return vec3(0.0);
    } else if (layers.kind == surfaceEye) {
        // The white of an eye is a cloudy ball: light goes right through its edge, warmest where it comes out.
        diffuseFactor = pow(clamp((vec3(facing) + layers.scatter) / (1.0 + layers.scatter), 0.0, 1.0), 1.0 + layers.scatter);
    } else if (ndotl <= 0.0) {
        return vec3(0.0);
    }
    vec3 halfway = normalize(view + light + vec3(0.0, 0.0, 1e-8));
    float ndotv = max(dot(normal, view), 0.0001);
    float ndoth = max(dot(normal, halfway), 0.0);
    float vdoth = max(dot(view, halfway), 0.0);
    vec3 f = fresnel(vdoth, f0);
    vec3 diffuse = albedo * (1.0 - f) * (1.0 - metal) / pi;
    if (frame.finish.z > 0.0 && layers.kind == 0u) {
        // Burley rough diffuse with a small compensation for grazing energy.
        float perceptual = sqrt(sqrt(alpha2));
        float grazing = 0.5 + 2.0 * perceptual * vdoth * vdoth;
        float incident = mix(1.0, grazing, pow(1.0 - clamp(ndotl, 0.0, 1.0), 5.0));
        float outgoing = mix(1.0, grazing, pow(1.0 - clamp(ndotv, 0.0, 1.0), 5.0));
        diffuse *= mix(1.0, incident * outgoing / (1.0 + 0.12 * perceptual), frame.finish.z);
    }
    vec3 specular = f * distribution(ndoth, alpha2) * visibility(ndotv, ndotl, alpha2) * layers.energy;
    if (layers.kind == surfaceSkin) {
        // Two lobes: the oily surface film is sharper than the skin's broad sheen.
        float film = alpha2 * 0.22;
        specular = f * (0.86 * distribution(ndoth, alpha2) * visibility(ndotv, ndotl, alpha2)
            + 0.14 * distribution(ndoth, film) * visibility(ndotv, ndotl, film)) * layers.energy;
    }
#ifdef ENGINE_SURFACE_HOOK
    specular *= surfaceShine;
#endif
    vec3 result = diffuse * diffuseFactor + specular * ndotl;
    if (layers.sheen != vec3(0.0)) {
        float sheenVisibility = 1.0 / (4.0 * (ndotl + ndotv - ndotl * ndotv));
        result += layers.sheen * (sheenDistribution(ndoth, layers.sheenRoughness) * sheenVisibility * ndotl);
    }
    if (layers.clearcoat > 0.0) {
        float coatL = max(dot(layers.coatNormal, light), 0.0);
        float coatV = max(dot(layers.coatNormal, view), 0.0001);
        float coatH = max(dot(layers.coatNormal, halfway), 0.0);
        float coatF = fresnel(vdoth, vec3(0.04)).x * layers.clearcoat;
        result = result * (1.0 - coatF)
            + vec3(coatF * distribution(coatH, layers.coatAlpha2) * visibility(coatV, coatL, layers.coatAlpha2) * coatL);
    }
    return result;
}

vec3 irradiance(vec3 n) {
    float basis[9] = float[](0.282095, 0.488603*n.x, 0.488603*n.y, 0.488603*n.z, 1.092548*n.x*n.z,
        1.092548*n.x*n.y, 1.092548*n.y*n.z, 0.315392*(3.0*n.y*n.y-1.0), 0.546274*(n.x*n.x-n.z*n.z));
    vec3 energy = vec3(0.0);
    for (int i = 0; i < 9; ++i)
        energy += frame.irradiance[i].rgb * basis[i];
    return max(energy, 0.0);
}

// How much each local capture counts at this point: fully inside its box, fading out around it. And how little is
// left of the global environment under all of them.
float reflectionShares[8];
float reflectionCoverage = 0.0;

// The light at a capture now over the light when it was made, see probes/captures.comp.
vec3 reflectionChange(int capture) {
    return frame.probeCounts.w == 0u ? vec3(1.0)
        : texelFetch(textures[nonuniformEXT(frame.probeSlots.x)], ivec2(capture, frame.probeCounts.w), 0).rgb;
}

void shareReflections() {
    float open = 1.0;
    for (int i = 0; i < 8; ++i) {
        reflectionShares[i] = 0.0;
        if (frame.reflections[i].position.w < 0.5)
            break;
        vec3 outside = max(max(frame.reflections[i].minimum.xyz - worldPosition, worldPosition - frame.reflections[i].maximum.xyz), 0.0);
        reflectionShares[i] = 1.0 - smoothstep(0.0, frame.reflections[i].minimum.w, length(outside));
        open *= 1.0 - reflectionShares[i];
    }
    reflectionCoverage = 1.0 - open;
}

vec3 reflectionLevel(uvec4 slots[2], vec3 direction, float roughness) {
    float level = roughness * 4.0;
    uint low = uint(floor(level));
    uint high = min(low + 1, 4);
    uint a = slots[low / 4][low % 4];
    uint b = slots[high / 4][high % 4];
    vec2 uv = sphereUv(direction);
    return mix(textureLod(textures[nonuniformEXT(a)], uv, 0.0).rgb,
        textureLod(textures[nonuniformEXT(b)], uv, 0.0).rgb, fract(level));
}

vec3 reflectedEnvironment(vec3 r, float roughness) {
    vec3 result = vec3(0.0);
    if (reflectionCoverage < 1.0 && frame.skySun.w > 0.0) {
        // The living sky has no prefiltered image: rough surfaces see its smooth light, clear ones the sky itself.
        vec3 smoothed = irradiance(r) / pi;
        vec3 clear = lowerSky(sampleSky(normalize(vec3(r.x, max(r.y, 0.02), r.z))).rgb, r);
        clear = mix(clear, smoothed, max(0.75 * frame.skyGlow.w, 1.0 - smoothstep(-0.12, 0.03, r.y)));
        result = mix(clear, smoothed, smoothstep(0.12, 0.62, roughness));
    } else if (reflectionCoverage < 1.0) {
        result = reflectionLevel(frame.environmentSlots, r, roughness);
    }
    for (int i = 0; i < 8 && frame.reflections[i].position.w > 0.5; ++i) {
        if (reflectionShares[i] <= 0.0)
            continue;
        // Box projection: follow the reflected ray to the capture box, then look that point up from the
        // capture position, so reflections line up with the room instead of sitting at infinity.
        // Where it fades out, around the box, the box grows along, so that rays still have a way to go in it.
        vec3 lower = frame.reflections[i].minimum.xyz;
        vec3 upper = frame.reflections[i].maximum.xyz;
        lower -= 3.0 * max(lower - worldPosition, 0.0);
        upper += 3.0 * max(worldPosition - upper, 0.0);
        vec3 origin = worldPosition;
        vec3 safe = mix(vec3(1e-5), r, greaterThan(abs(r), vec3(1e-5)));
        vec3 exits = max((upper - origin) / safe, (lower - origin) / safe);
        float travel = min(exits.x, min(exits.y, exits.z));
        vec3 local = normalize(origin + r * travel - frame.reflections[i].position.xyz);
        // Wide lobes gather from everywhere, so parallax matters less as roughness grows.
        local = normalize(mix(local, r, roughness * roughness));
        result = mix(result, reflectionLevel(frame.reflections[i].slots, local, roughness) * reflectionChange(i),
            reflectionShares[i]);
    }
    return result;
}

// The light the reflections above assume to arrive around a normal, in brightness.
float reflectedLight(vec3 n) {
    const vec3 luma = vec3(0.2126, 0.7152, 0.0722);
    float basis[9] = float[](0.282095, 0.488603*n.x, 0.488603*n.y, 0.488603*n.z, 1.092548*n.x*n.z,
        1.092548*n.x*n.y, 1.092548*n.y*n.z, 0.315392*(3.0*n.y*n.y-1.0), 0.546274*(n.x*n.x-n.z*n.z));
    float result = dot(luma, irradiance(n) * frame.indirectSettings.x);
    for (int i = 0; i < 8 && frame.reflections[i].position.w > 0.5; ++i) {
        if (reflectionShares[i] <= 0.0)
            continue;
        vec3 energy = vec3(0.0);
        for (int c = 0; c < 9; ++c)
            energy += frame.reflections[i].irradiance[c].rgb * basis[c];
        result = mix(result, dot(luma, max(energy, 0.0) * reflectionChange(i)), reflectionShares[i]);
    }
    return result;
}

// A game can change surfaces as they are drawn: see cmake/Game.cmake.
#ifdef ENGINE_SURFACE_HOOK
#include "game/surface.glsl"
#endif

#ifdef ENGINE_LATE
// Two interfaces with index 1.5. Limit the path length by the angle inside the pane.
vec2 glassOptics(vec3 normal, vec3 view, float baseAlpha, float roughness) {
    float coverage = clamp(material.baseColor.a * baseAlpha * vertexTint.a, 0.0, 1.0);
    if (roughness > 0.94) return vec2(coverage, 0.0);  // Smoke and dust: no surface to mirror anything.
    float cosI = clamp(abs(dot(normal, view)), 0.0, 1.0);
    float grazing = pow(1.0 - cosI, 5.0);
    float path = inversesqrt(1.0 - (1.0 - cosI * cosI) / 2.25);
    float transmission = (1.0 - coverage) * exp(-frame.finish.y * coverage * path);
    float single = 0.04 + 0.96 * grazing;
    float reflection = 2.0 * single / (1.0 + single);
    return vec2(1.0 - transmission * (1.0 - mix(grazing, reflection, frame.finish.x)), reflection);
}
#endif

#include "common/rain.glsl"
#include "common/weather.glsl"

void main() {
#ifdef ENGINE_LATE
    if (blending == 3u && texelFetch(sceneColor, ivec2(gl_FragCoord.xy), 0).a >= 0.0)
        discard;
#endif
#ifndef ENGINE_LATE
    surfaceMotion = dot(cameFrom, cameFrom) > 0.0 ? swayMotion(worldPosition, cameFrom) : stoodStill;
#endif
    material = materials[materialIndex];
    vec2 dx = dFdx(textureUv);
    vec2 dy = dFdy(textureUv);
    vec3 normal = normalize(worldNormal);
    // A leaf card carries its crown's normals and a hair ribbon its head's, alike on both sides: turned round, every
    // lock that happens to show its back would light from inside the head, as a black shard.
    const bool volumeNormal = (material.detail.y & 0x1A0u) == 0x100u || (material.detail.y & 24u) == 16u;
    if (!gl_FrontFacing && !volumeNormal) normal = -normal;
    // The far side of a mass of hair, seen from within: its strands are round, so they show the side that faces us.
    if ((material.detail.y & 16u) != 0u) { float away = min(dot(normal, normalize(frame.cameraPosition.xyz - worldPosition)), 0.0); normal = normalize(normal - 1.25 * away * normalize(frame.cameraPosition.xyz - worldPosition)); }
    vec3 face = cross(dFdx(worldPosition), dFdy(worldPosition));
    vec3 geometricNormal = dot(face, face) > 1e-14 ? normalize(face) : normal;
    geometricNormal *= dot(geometricNormal, normal) < 0.0 ? -1.0 : 1.0;
    vec3 tangent = normalize(worldTangent.xyz - normal * dot(normal, worldTangent.xyz));
    mat3 tbn = mat3(tangent, cross(normal, tangent) * worldTangent.w, normal);
    vec3 view = normalize(frame.cameraPosition.xyz - worldPosition);
    vec2 uv = parallax(textureUv, transpose(tbn) * view, dx, dy);
    // Eye: the iris lies behind a clear dome. Follow the view ray to the dome, bend it there and carry on to the
    // iris, so the pupil sits deep and shifts with the view; the tear film keeps the dome's own normal.
    const bool eyeSurface = (material.detail.y & 0x3A0u) == 0x200u;
    const float eyeIris = eyeSurface ? unpackHalf2x16(material.surface.z).x : 1.0;
    vec3 corneaNormal = normal;
    vec2 eyePoint = (textureUv - 0.5) / eyeIris;  // In iris radii: 1 at the limbus.
    if (eyeSurface) {
        const float edge = length(eyePoint);
        const float inside = 1.0 - smoothstep(0.88, 1.1, edge);
        if (inside > 0.0) {
            const vec3 across = tbn[0], down = -tbn[1];
            const vec2 slant = vec2(dot(view, across), dot(view, down)) / max(dot(view, normal), 0.25);
            const float height = 0.46 * max(1.0 - edge * edge, 0.0);
            vec2 entry = eyePoint + slant * height;
            entry *= min(1.0, 1.0 / max(length(entry), 1e-4));
            const vec2 lean = entry * 0.76;
            const vec3 dome = normalize(normal * sqrt(max(1.0 - dot(lean, lean), 0.05)) + across * lean.x + down * lean.y);
            const vec3 bent = refract(-view, dome, 1.0 / 1.336);
            const float depth = 0.08 + 0.46 * max(1.0 - dot(entry, entry), 0.0);
            const vec2 seen = entry + vec2(dot(bent, across), dot(bent, down)) / max(-dot(bent, normal), 0.3) * depth;
            uv = 0.5 + eyeIris * mix(eyePoint, seen * min(1.0, 0.99 / max(length(seen), 1e-4)), inside);
            corneaNormal = normalize(mix(normal, dome, inside));
            // The bowl of the iris catches light on the side away from its source.
            normal = normalize(normal - (across * eyePoint.x + down * eyePoint.y) * 0.4 * inside);
        }
    }
    vec4 base = sampleMap(material.albedo, uv, dx, dy);
    if (material.scales.z > 0.0 && (material.detail.y & 0x1A0u) == 0x100u) {
        if (leavesDiscarded(material.albedo, uv, dx, dy, material.scales.w * vertexTint.a, material.scales.z, gl_FragCoord.xy,
                frame.temporalJitter.w))
            discard;
    } else if (base.a * material.scales.w * vertexTint.a < material.scales.z)
        discard;
    if (material.scales.z < 0.0 && hairDiscarded(textureUv, gl_FragCoord.xy, frame.temporalJitter.w))
        discard;
    const uint surfaceKind = (material.detail.y & 8u) != 0u ? surfaceSkin : ((material.detail.y & 16u) != 0u ? surfaceHair
        : ((material.detail.y & 0x1A0u) == 0x100u ? surfaceFoliage : (eyeSurface ? surfaceEye : 0u)));
    const vec3 strandDirection = normalize(tbn[1]);
    vec3 albedo = base.rgb * vertexTint.rgb * material.baseColor.rgb;
#ifdef ENGINE_SURFACE_HOOK
    gameSurface(worldPosition, normal, albedo);
#endif
    if (material.maps.x != 0) {
        vec3 sampled = sampleMap(material.maps.x, uv, dx, dy).xyz * 2.0 - 1.0;
        // Compressed normal maps only carry x and y.
        if (sampled.z == -1.0)
            sampled.z = sqrt(max(1.0 - dot(sampled.xy, sampled.xy), 0.0));
        sampled.y *= (material.detail.y & 1u) != 0 ? -1.0 : 1.0;
#ifdef ENGINE_SURFACE_HOOK
        sampled.xy *= material.scales.x * surfaceRelief;
#else
        sampled.xy *= material.scales.x;
#endif
        normal = normalize(tbn * sampled);
    }
    if (surfaceKind == surfaceFoliage) {
        // Once the painted leaves run together, a spray would light as one flat brush stroke. Leaves and clumps of them
        // then get their own lean and depth of shade, tied to the spray, for as long as they span a pixel.
        const float wide = max(length(dx), length(dy));
        const vec2 spread = normalize(worldNormal).xz * 3.0;
        for (int i = 0; i < 2; ++i) {
            const float across = i == 0 ? 52.0 : 17.0, pixels = wide * across;
            const float show = smoothstep(0.10, 0.35, pixels) * (1.0 - smoothstep(0.7, 1.6, pixels));
            if (show <= 0.0)
                continue;
            const vec2 cell = floor(uv * across + vec2(0.0, 0.5 * mod(floor(uv.x * across), 2.0))) + floor(spread);
            const vec3 luck = fract(sin(vec3(dot(cell, vec2(127.1, 311.7)), dot(cell, vec2(269.5, 183.3)), dot(cell, vec2(419.2, 371.9)))) * 43758.5453);
            normal = normalize(normal + (luck - 0.5) * 1.5 * show);
            albedo *= mix(1.0, 0.52 + 0.90 * luck.x * luck.y + 0.42 * luck.z, show);
        }
    }
    vec4 roughMap = sampleMap(material.maps.y, uv, dx, dy);
    vec4 metalMap = sampleMap(material.maps.z, uv, dx, dy);
    float roughness = clamp(material.parameters.x * ((material.detail.y & 2u) != 0 ? roughMap.g : roughMap.r), 0.045, 1.0);
    float metal = clamp(material.parameters.y * ((material.detail.y & 4u) != 0 ? metalMap.b : metalMap.r), 0.0, 1.0);
    float ao = mix(1.0, sampleMap(material.maps.w, uv, dx, dy).r, material.scales.y);
#ifdef GAME_SURFACE_LAYERS
    if (material.unused != 0u) {
        uvec3 slots = (uvec3(material.unused) >> uvec3(0,10,20)) & 1023u;
        gameSurfaceLayers(slots, worldPosition, normal, albedo, roughness, ao);
    }
#endif
#ifdef ENGINE_SURFACE_HOOK
    // What is rough because it is porous or dusty hides most of its shine in its own pits, all the more at a low angle.
    if (surfaceKind == 0u && (material.detail.y & 64u) == 0u)
        surfaceShine *= mix(1.0, 0.34, smoothstep(0.55, 0.85, roughness) * (1.0 - metal));
#endif
    // Rain: porous surfaces darken, everything gets smoother, and water stands on level ground.
    if (frame.weather.x > 0.0 && surfaceKind == 0u && (material.detail.y & 64u) == 0u) {
        const float upward = normalize(worldNormal).y * (gl_FrontFacing ? 1.0 : -1.0);
        float wet = frame.weather.x * mix(0.12, 1.0, smoothstep(-0.5, 0.6, upward));
        if (abs(upward) < 0.5) {
            // Rain drives against a wall and runs down it: soaked in broad streaks, and most of all near the ground.
            float run = rainNoise(vec2((worldPosition.x + worldPosition.z) * 1.7, worldPosition.y * 0.22));
            wet = min(frame.weather.x, wet * mix(0.75, 1.75, smoothstep(0.30, 0.72, run)) + 0.35 * frame.weather.x * (1.0 - smoothstep(0.1, 0.9, heightAbove)));
        }
        float porous = smoothstep(0.25, 0.85, roughness) * (1.0 - metal);
        const float planted = smoothstep(0.04, 0.16, (albedo.g - max(albedo.r, albedo.b)) / max(albedo.g, 0.01));  // Grass drinks what falls on it.
        albedo *= mix(1.0, 0.46, wet * porous);
        const bool cloth = (material.detail.y & 32u) != 0u && material.detail.x != 0u;  // Cloth drinks the rain: it darkens and hardly shines.
        roughness = mix(roughness, min(roughness, cloth ? 0.52 + 0.3 * roughness : 0.20 + 0.3 * roughness), wet);
#ifdef ENGINE_SURFACE_HOOK
        surfaceShine = mix(surfaceShine, 1.0, (cloth ? 0.15 : 0.75) * wet * (1.0 - planted));
#endif
        if (upward > 0.96) {
            float footprint = length(fwidth(worldPosition.xz));
            // Under steady rain a film fills the pores of level ground: thicker here, thinner there, and the sky shines in it.
            float film = smoothstep(0.35, 1.0, wet) * (1.0 - planted) * (0.55 + 0.45 * smoothstep(0.3, 0.7, rainNoise(worldPosition.xz * 0.43 + 31.0)));
            normal = normalize(mix(normal, normalize(worldNormal) * (gl_FrontFacing ? 1.0 : -1.0), 0.6 * film));
            roughness = mix(roughness, min(roughness, 0.27), 0.8 * film);
            float water = puddleAt(worldPosition.xz, footprint) * wet * smoothstep(0.96, 0.995, upward) * (1.0 - 0.92 * planted);
            if (water > 0.0) {
                vec3 level = vec3(0.0, 1.0, 0.0);
                if (frame.weather.z > 0.0 && footprint < 0.12) {
                    vec2 slope = rainRipples(worldPosition.xz, frame.weather.w) * frame.weather.z * (1.0 - footprint / 0.12);
                    level = normalize(vec3(slope.x * 0.35, 1.0, slope.y * 0.35));
                }
                normal = normalize(mix(normal, level, water));
                albedo *= mix(1.0, 0.72, water);
                roughness = mix(roughness, 0.05, water);
                ao = mix(ao, 1.0, water);
            }
        }
    }
    if (frame.weather.x > 0.0 && surfaceKind == surfaceHair) {  // Wet hair is darker and shines.
        albedo *= 1.0 - 0.42 * frame.weather.x; roughness *= 1.0 - 0.30 * frame.weather.x;
    }
    if (frame.weather.x > 0.0 && surfaceKind == surfaceFoliage)
        albedo *= mix(1.0, 0.76, frame.weather.x);
    float lidShade = 1.0;
    if (eyeSurface) {
        // Lids and lashes shade the ball from above and round its rim, too finely for a shadow map; the limbus is
        // a soft dark band where the white thins over the iris; and the white reddens toward its corners.
        const vec2 ball = (textureUv - 0.5) * 2.0;
        const float rim = length(ball);
        lidShade = mix(1.0, 0.24, smoothstep(-0.02, 0.36, -ball.y)) * mix(1.0, 0.8, smoothstep(0.22, 0.5, ball.y))
            * mix(1.0, 0.62, smoothstep(0.36, 0.80, abs(ball.x)));
        const float edge = length(eyePoint);
        const float white = smoothstep(0.94, 1.14, edge);
        const float limbus = exp(-pow((edge - 1.0) / 0.15, 2.0));
        albedo *= mix(vec3(1.2), mix(vec3(0.98, 0.95, 0.93), vec3(0.97, 0.8, 0.75), smoothstep(0.35, 0.85, rim)), white);
        albedo *= (1.0 - 0.55 * limbus) * pow(vec3(lidShade), vec3(0.75, 1.0, 1.08));  // Light through a lid is warm.
        roughness = mix(0.6, 0.42, white);
        metal = 0.0;
    }
    // Skin micro detail: the engine's shared pore and furrow tile, repeated so one tile spans 2 cm of skin,
    // scaled per texel by the pore density in the metal-rough texture's blue channel (skin is never metal).
    // Mips average the tile toward flat at distance, and the specular anti-aliasing below widens the lobe
    // where pores shrink under a pixel, so distant skin keeps its sheen without sparkling.
    float skinCavity = 1.0;
    if (surfaceKind == surfaceSkin) {
        metal = 0.0;
        vec2 skinDetail = unpackHalf2x16(material.surface.z);
        if (skinDetail.x > 0.0 && frame.probeSlots.w != 0u) {
            float density = (material.detail.y & 4u) != 0u ? metalMap.b : 1.0;
            float amount = skinDetail.y * mix(0.3, 1.0, density);
            vec4 micro = textureGrad(textures[nonuniformEXT(frame.probeSlots.w)], uv * skinDetail.x,
                dx * skinDetail.x, dy * skinDetail.x);
            // The same tile again at a third of the scale, turned, for the larger open pores and creases that
            // still show at conversation distance.
            const mat2 turned = mat2(0.819, 0.574, -0.574, 0.819) * 0.31;
            vec4 coarse = textureGrad(textures[nonuniformEXT(frame.probeSlots.w)], turned * uv * skinDetail.x,
                turned * dx * skinDetail.x, turned * dy * skinDetail.x);
            vec2 coarseSlope = (coarse.rg * 2.0 - 1.0) * turned / 0.31;
            vec2 slope = ((micro.rg * 2.0 - 1.0) * 0.6 + coarseSlope * 0.5) * amount;
            normal = normalize(normal + tbn[0] * slope.x + tbn[1] * slope.y);
            float open = micro.b * coarse.b;
            skinCavity = mix(1.0, open, min(amount, 1.0));
            roughness = clamp(max(roughness, 0.39) + (1.0 - open) * 0.2 * amount, 0.045, 1.0);
            // Colour is never even: blood pools in centimetre patches and pigment in millimetre ones, and pores
            // hold a little shadow.
            float blood = textureLod(textures[nonuniformEXT(frame.probeSlots.w)], uv * skinDetail.x * 0.043, 3.0).a
                + textureLod(textures[nonuniformEXT(frame.probeSlots.w)], uv.yx * skinDetail.x * 0.017 + 0.37, 3.0).a - 1.4;
            float pigment = textureLod(textures[nonuniformEXT(frame.probeSlots.w)], uv * skinDetail.x * 0.19 + 0.13, 2.0).a - 0.7;
            albedo *= clamp(1.0 + blood * vec3(0.16, 0.7, 0.58) + pigment * vec3(0.22, 0.34, 0.38), 0.75, 1.2);
            albedo *= mix(vec3(1.0), vec3(0.96, 0.91, 0.88), (1.0 - open) * min(amount, 1.0));
            // Living skin is less saturated and a little darker than its base map, which was graded for a
            // renderer that scatters light through it.
            float grey = dot(albedo, vec3(0.2126, 0.7152, 0.0722));
            albedo = mix(vec3(grey), albedo, 0.86) * vec3(0.82, 0.8, 0.82);
            // The oil film lies in patches, so the shine breaks up instead of glazing the face.
            roughness = clamp(roughness - blood * 0.3 - pigment * 0.25, 0.3, 1.0);
            // Sweat: strongest where glands are dense (forehead, nose, chest), a film that smooths the shine with
            // beads standing in it. Beads fade before they shrink under a pixel.
            // A person's own dimming (world::Mesh::emission below zero) says how hot they have run: skin has no glow to dim.
            const float effort = clamp(-emission, 0.0, 1.0), rain = frame.weather.x * mix(0.45, 1.0, smoothstep(-0.3, 0.7, normalize(worldNormal).y));
            albedo *= mix(vec3(1.0), vec3(1.05, 0.84, 0.83), effort * clamp(0.55 + 1.4 * blood, 0.1, 1.0));
            float sweat = max(unpackHalf2x16(material.surface.w).x, max(effort, rain));
            if (rain > 0.0) { albedo *= 1.0 - 0.10 * rain; density = max(density, 0.62 * rain); }
            if (sweat > 0.0) {
                float damp = sweat * smoothstep(0.1, 0.75, density) * clamp(0.75 + blood * 1.2, 0.2, 1.0);
                roughness = mix(roughness, 0.3, damp * 0.75);
                vec2 millimetres = uv * skinDetail.x * 20.0;
                float footprint = max(length(dx), length(dy)) * skinDetail.x * 20.0;
                float shown = 1.0 - smoothstep(0.25, 0.6, footprint);
                if (shown > 0.0) {
                    vec3 bead = sweatBeads(millimetres, damp * 0.42);
                    bead.z *= shown;
                    normal = normalize(normal + (tbn[0] * bead.x + tbn[1] * bead.y) * bead.z);
                    roughness = mix(roughness, 0.14, bead.z);
                    skinCavity = mix(skinCavity, 1.0, bead.z);
                }
            }
        }
    }
    // Where hair grows, the vertex colour darkens the scalp toward it; light that gets down between the strands does
    // not come back as a wet glint at the parting.
    const float bareSkin = surfaceKind == surfaceSkin
        ? smoothstep(0.1, 0.55, dot(vertexTint.rgb, vec3(0.2126, 0.7152, 0.0722))) : 1.0;
    roughness = mix(max(roughness, 0.75), roughness, bareSkin);
    // Fabric yarn relief: the weave tile (detail.x) repeated at true yarn scale over the baked garment textures.
    // Mips flatten it at distance; the gaps between yarns darken and roughen only while the yarns are resolved,
    // since the baked colour already holds the fabric's average.
    if ((material.detail.y & 32u) != 0u && material.detail.x != 0u) {
        float tiles = unpackHalf2x16(material.detail.y >> 16u).x;
        float amount = float((material.detail.y >> 8u) & 255u) / 64.0;
        vec2 weaveUv = uv * tiles;
        vec2 weaveDx = dx * tiles;
        vec2 weaveDy = dy * tiles;
        vec4 weave = textureGrad(textures[nonuniformEXT(material.detail.x)], weaveUv, weaveDx, weaveDy);
        vec2 slope = (weave.rg * 2.0 - 1.0) * amount;
        normal = normalize(normal + tbn[0] * slope.x + tbn[1] * slope.y);
        float footprint = max(length(weaveDx), length(weaveDy)) * 256.0;
        float resolved = 1.0 - smoothstep(2.0, 8.0, footprint);
        float gap = (1.0 - weave.b) * min(amount, 1.0) * resolved;
        albedo *= 1.0 - 0.35 * gap;
        roughness = clamp(roughness + 0.12 * gap, 0.045, 1.0);
    }
    vec2 coatAndF0 = unpackHalf2x16(material.detail.w);
    vec2 emissiveRg = unpackHalf2x16(material.surface.x);
    vec2 emissiveB = unpackHalf2x16(material.surface.y);
    vec2 sheenRg = unpackHalf2x16(material.surface.z);
    vec2 sheenB = unpackHalf2x16(material.surface.w);
    vec3 emissive = vec3(emissiveRg, emissiveB.x);
    if (emissive != vec3(0.0))
        emissive *= sampleMap(material.detail.z, uv, dx, dy).rgb;
    vec3 lit;
    float sunFraction = 0.0;
    float ambientFraction = 0.0;
    uint nearLight = 0u;     // The strongest local light among the cell's, and its share of the pixel.
    float nearShare = 0.0;
    vec3 diffuse = vec3(0.0);
    const bool probeCapture = debugView == 8;
    // In a crease seen from the side the smooth normal can turn away from the eye though the skin does not. Such a place
    // would mirror everything and scatter nothing: a black streak.
    if (surfaceKind == surfaceSkin) { normal = normalize(normal + view * max(0.0, 0.09 - dot(normal, view))); }
    if (debugView == 0 || probeCapture) {
        vec3 light = normalize(frame.toLight.xyz);
        // A crown's normals face out of the crown, whichever way each leaf is seen.
        float ndotv = surfaceKind == surfaceFoliage ? mix(0.45, 1.0, abs(dot(normal, view))) : max(dot(normal, view), 0.0001);
        float ndotl = max(dot(normal, light), 0.0);
        // Specular anti-aliasing: widen the lobe by how fast the shading normal changes across the pixel,
        // so normal-mapped floors and fabric stop sparkling as the camera moves.
        vec3 normalDx = dFdx(normal);
        vec3 normalDy = dFdy(normal);
        float normalVariance = 0.25 * (dot(normalDx, normalDx) + dot(normalDy, normalDy));
        float alpha2 = clamp(roughness * roughness * roughness * roughness + min(2.0 * normalVariance, 0.18), 0.0, 1.0);
        roughness = sqrt(sqrt(alpha2));
        // Skin's index of refraction is about 1.4 (F0 0.028); the generic 0.04 reads as plastic.
        vec3 f0 = mix(vec3(coatAndF0.y > 0.0 ? coatAndF0.y : (surfaceKind == surfaceSkin ? 0.022 : 0.04)), albedo, metal);
        f0 *= skinCavity * bareSkin;  // Pore openings and furrows trap the reflection.
        vec2 fgd = textureLod(textures[nonuniformEXT(frame.environmentSlots[1].y)], vec2(ndotv, roughness), 0.0).rg;
        Layers layers;
        // Rough GGX loses the light that scatters more than once; add it back in proportion to F0.
        layers.energy = (1.0 + f0 * (1.0 / max(fgd.x + fgd.y, 0.05) - 1.0)) * bareSkin;
        layers.clearcoat = coatAndF0.x * mix(0.35, 1.0, lidShade);
        float coatRoughness = clamp(sheenB.y, 0.03, 1.0);
        // The glint of a lamp or the sun in an eye would be a fraction of a pixel; a wider lobe keeps it in view.
        // Close by it is drawn as small and sharp as it is.
        const float glint = eyeSurface ? max(coatRoughness, mix(0.09, 0.27, smoothstep(0.8, 3.5, linearDepth()))) : coatRoughness;
        layers.coatAlpha2 = glint * glint * glint * glint;
        layers.coatNormal = eyeSurface ? corneaNormal : normalize(worldNormal) * (gl_FrontFacing ? 1.0 : -1.0);
        if (!eyeSurface && layers.clearcoat > 0.0) {
            // Paint is so smooth that a lamp's glint on a curved roof is a fraction of a pixel, and would blink as the car moves.
            vec3 coatDx = dFdx(layers.coatNormal), coatDy = dFdy(layers.coatNormal);
            layers.coatAlpha2 = clamp(layers.coatAlpha2 + min(0.5 * (dot(coatDx, coatDx) + dot(coatDy, coatDy)), 0.18), 0.0, 1.0);
        }
        // Skin's sheen is its peach fuzz: fine pale hairs that catch light along the edge of a cheek.
        layers.sheen = surfaceKind == surfaceSkin ? vec3(0.013, 0.011, 0.009) * bareSkin * mix(0.35, 1.0, smoothstep(0.02, 0.20, dot(albedo, vec3(0.2126, 0.7152, 0.0722)))) : eyeSurface ? vec3(0.0) : vec3(sheenRg, sheenB.x);
        layers.sheenRoughness = surfaceKind == surfaceSkin ? 0.42 : clamp(emissiveB.y, 0.07, 1.0);
        layers.kind = surfaceKind;
        layers.strand = strandDirection;
        layers.smoothNormal = normalize(worldNormal) * (gl_FrontFacing || volumeNormal ? 1.0 : -1.0);
        layers.scatter = surfaceKind == surfaceSkin ? skinScatter(normalize(worldNormal))
            : eyeSurface ? vec3(0.75, 0.6, 0.52) : vec3(0.0);
        const vec3 luma = vec3(0.2126, 0.7152, 0.0722);
        // Skin takes its shadows along the smooth surface: light spreads further under it than a triangle's
        // tilt reaches, and flat facets would show as shards beside every soft shadow.
        const vec3 shadowFace = surfaceKind == surfaceSkin || eyeSurface ? layers.smoothNormal : geometricNormal;
        softSurface = surfaceKind == surfaceSkin || (surfaceKind == 0u && any(greaterThan(layers.sheen, vec3(0.0))));
        vec3 sun = vec3(0.0);
        float sunGate = lightGate(layers.smoothNormal, light, surfaceKind);
        if (sunGate > 0.0) {
            vec3 receiver = surfaceKind == surfaceFoliage ? light : shadowNormal(shadowFace, layers.smoothNormal, light);
            easedShadow = surfaceKind == surfaceSkin || surfaceKind == surfaceHair || eyeSurface;
            float sunVisibility = shadow(receiver, dot(receiver, light)) * cloudShade(worldPosition);
            shadowEase = 0.0;  // Local lights keep their own test.
            // Sun that enters a crown is passed on from leaf to leaf: its shade is green, never black.
            if (surfaceKind == surfaceFoliage)
                sunVisibility = mix(0.09, 1.0, sunVisibility);
            sun = reflectedDirect(normal, view, light, albedo, f0, alpha2, metal, layers) * frame.radiance.rgb
                * (surfaceKind == surfaceSkin || eyeSurface ? skinPenumbra(sunVisibility) : vec3(sunVisibility)) * sunGate;
        }
        lit = sun;
        // Road-sign film (its strength lies where other materials keep their sheen's roughness).
        const float retro = (material.detail.y & 0x420u) == 0x400u ? emissiveB.y : 0.0;
        float dominantLuma = 0.0;
        uint dominantLight = 0u;
        const uvec2 near = lightsAt(gl_FragCoord.xy, gl_FragCoord.z);
        for (uint i = 0; i < near.y; ++i) {
            LocalLight source = lightEntry(near.x + i);
            vec3 delta = source.positionRange.xyz - worldPosition;
            float distance2 = max(dot(delta, delta), 0.025);
            float relative = distance2 / (source.positionRange.w * source.positionRange.w);
            if (relative < 1.0) {
                vec3 incoming = normalize(delta);
                float fade = 1.0 - relative * relative;
                vec3 edge = vec3(1.0);  // The shadow's colour: warm in skin's penumbra.
                float cone = source.cone.y > 0.5
                    ? smoothstep(source.directionOuter.w, max(source.directionOuter.w + 0.0001, source.cone.x),
                        dot(-incoming, source.directionOuter.xyz)) : 1.0;
                if (cone > 0.0 && source.cone.z > 0.0) {
                    float gate = lightGate(layers.smoothNormal, incoming, surfaceKind);
                    // Surfaces facing away receive nothing; skip their shadow lookups.
                    float open = gate > 0.0
                        ? mix(1.0, localVisibility(shadowNormal(shadowFace, layers.smoothNormal, incoming), incoming,
                            source), source.shadow.w) : 0.0;
                    if (surfaceKind == surfaceSkin || eyeSurface) {
                        edge = skinPenumbra(open);
                        cone *= gate;
                    } else {
                        cone *= open * gate;
                    }
                }
                if (cone != 0.0) {
                    vec3 contribution = reflectedDirect(normal, view, incoming, albedo, f0, alpha2, metal, layers)
                        * source.radiance.rgb * edge * (cone * fade * fade / distance2);
                    if (retro > 0.0) {
                        // Tiny prisms turn light around: an eye within a few degrees of the lamp gets it all.
                        const float turned = pow(max(dot(incoming, view), 0.0), 420.0)
                            * smoothstep(0.15, 0.6, dot(layers.smoothNormal, incoming));
                        contribution += albedo * source.radiance.rgb * (6.0 * retro * turned * cone * fade * fade / distance2);
                    }
                    lit += contribution;
                    float strength = dot(luma, contribution);
                    if (strength > dominantLuma && i < 32u) {
                        dominantLuma = strength;
                        dominantLight = i;
                    }
                }
            }
        }
        // Probe captures see only real light: no global ambient, which would feed the bake its own guess.
        shareReflections();
        vec3 globalIrradiance = probeCapture ? vec3(0.0) : irradiance(normal) * frame.indirectSettings.x;
        vec3 diffuseIrradiance = globalIrradiance;
        float specularOcclusion = 1.0;
        if (frame.probeMinimum.w > 0.5) {
            float coverage;
            vec3 probed = probeIrradiance(worldPosition, normal, geometricNormal, view, coverage) * frame.probeSpacing.w;
            diffuseIrradiance = mix(globalIrradiance, probed, coverage);
            // Dim environment reflections where the probes see less light than the reflections assume: the
            // global environment's irradiance, or inside a local capture's box, the capture point's own.
            float reference = reflectedLight(normal);
            specularOcclusion = mix(1.0, clamp(dot(luma, probed) / max(reference, 1e-4), 0.0, 1.0), coverage);
        }
        if (layers.kind == surfaceFoliage) {
            // Sky light also filters through leaves from the other side, greener for it.
            vec3 behind = (probeCapture ? vec3(0.0) : irradiance(-normal) * frame.indirectSettings.x) * vec3(0.95, 1.1, 0.6);
            vec3 above = (probeCapture ? vec3(0.0) : irradiance(vec3(0.0, 1.0, 0.0)) * frame.indirectSettings.x) * vec3(0.9, 1.05, 0.65);
            diffuseIrradiance = diffuseIrradiance * 0.6 + behind * 0.35 + above * 0.45;
        }
        if (layers.kind == surfaceSkin) {
            // Skin diffuses ambient light over its smoothed normals too: red from the smoothest.
            mat3 soft = skinDiffuseNormals(normal, layers.smoothNormal);
            vec3 detailed = max(irradiance(normal), vec3(1e-4));
            vec3 scattered = vec3(irradiance(soft[0]).r, irradiance(soft[1]).g, irradiance(soft[2]).b);
            diffuseIrradiance *= scattered / detailed;
        }
        vec3 ambientDiffuse = diffuseIrradiance * albedo * (1.0 - fresnel(ndotv, f0)) * (1.0 - metal) / pi;
        // Hair in shade: every fibre's cuticle returns a few percent of the light around it, uncoloured, whatever
        // way the ribbon faces. Without it dark hair out of the sun is a black hole.
        if (layers.kind == surfaceHair) {
            // Light wanders through a head of hair: its underside gets some of what falls on the top and of what comes from us.
            vec3 around = (irradiance(vec3(0.0, 1.0, 0.0)) + irradiance(view)) * (0.5 * frame.indirectSettings.x);
            vec3 wandering = max(diffuseIrradiance, mix(diffuseIrradiance, around, 0.45));
            ambientDiffuse += (wandering - diffuseIrradiance) * albedo / pi + wandering * (0.0015 + albedo * 0.30) / pi;
        }
        // Sheen reflects a little of the diffuse light back toward grazing views.
        ambientDiffuse += diffuseIrradiance * layers.sheen * (0.25 * (1.0 - ndotv) + 0.05) / pi;
        // A local capture is real radiance; the scene's indirect intensity tunes only the global environment.
        float reflectionScale = mix(frame.indirectSettings.x, 1.0, reflectionCoverage) * specularOcclusion;
        // Hair: a ribbon's normal says little about where its fibres face, so its environment reflection is a
        // soft, dim sheen rather than a mirror image that flickers across the strands.
        bool leafSurface = layers.kind == surfaceFoliage;
        bool hairSurface = layers.kind == surfaceHair || leafSurface;
        vec3 reflected = reflect(-view, normal);
        vec3 mirrored = probeCapture ? vec3(0.0)
            : reflectedEnvironment(reflected, hairSurface ? max(roughness, 0.75) : roughness);
#ifdef ENGINE_SURFACE_HOOK
        if (surfaceClutter > 0.0)
            mirrored *= mix(vec3(0.24, 0.25, 0.22), vec3(1.0), max(smoothstep(0.0, surfaceClutter, reflected.y), 0.5 * smoothstep(0.0, -0.4, reflected.y)));
#endif
        float visibilityScale = 1.0;
        if (frame.finish.w > 0.0 && !hairSurface) {
            // Normal-map reflections below the surface horizon are obscured.
            float horizon = clamp(1.0 + 1.8 * dot(reflected, layers.smoothNormal), 0.0, 1.0);
            float cavity = clamp(pow(ndotv + ao, exp2(-16.0 * roughness - 1.0)) - 1.0 + ao, 0.0, 1.0);
            visibilityScale = mix(1.0, horizon * horizon * cavity / max(ao, 0.04), frame.finish.w);
        }
        vec3 response = (f0 * fgd.x + fgd.y) * layers.energy * visibilityScale;
        float leafShine = 0.13 + 0.30 * frame.weather.x;  // Wet leaves glisten.
        vec3 ambientSpecular = mirrored * response * reflectionScale * (leafSurface ? leafShine : hairSurface ? 0.13 : 1.0);
        Gloss gloss = Gloss(response * (leafSurface ? 0.13 : hairSurface ? 0.13 : 1.0) * ao, hairSurface ? 1.0 : roughness, mirrored * reflectionScale);
#ifdef ENGINE_SURFACE_HOOK
        ambientSpecular *= surfaceShine;
        gloss.strength *= surfaceShine;
#endif
        vec3 ambient = ambientDiffuse + ambientSpecular;
        if (layers.clearcoat > 0.0) {
            float coatV = max(dot(layers.coatNormal, view), 0.0001);
            float coatF = fresnel(coatV, vec3(0.04)).x * layers.clearcoat;
            vec2 coatFgd = textureLod(textures[nonuniformEXT(frame.environmentSlots[1].y)],
                vec2(coatV, coatRoughness), 0.0).rg;
            vec3 coatMirrored = probeCapture ? vec3(0.0) : reflectedEnvironment(reflect(-view, layers.coatNormal), coatRoughness);
            float coatStrength = (0.04 * coatFgd.x + coatFgd.y) * layers.clearcoat * (eyeSurface ? mix(0.35, 2.4, smoothstep(0.10, 0.60, reflect(-view, layers.coatNormal).y)) : 1.0);
            vec3 coat = coatMirrored * (coatStrength * reflectionScale);
            ambient = ambient * (1.0 - coatF) + coat;
            gloss.strength *= 1.0 - coatF;
            // One reflection per pixel: the coat's where it is the smoother one.
            if (coatRoughness < gloss.roughness)
                gloss = Gloss(vec3(coatStrength * ao), coatRoughness, coatMirrored * reflectionScale);
        }
#ifdef ENGINE_GLOSS
        if (blending == 0u && debugView == 0 && gloss.roughness < glossEnd)
            imageStore(glossOut, ivec2(gl_FragCoord.xy), uvec4(packGloss(gloss), 0u, 0u));
#endif
        ambient *= ao;
        lit += ambient;
        lit += albedo * max(emission, 0.0) + emissive * (1.0 + clamp(emission, -1.0, 0.0));
#ifdef ENGINE_LATE
        if ((material.detail.y & 64u) != 0u && frame.finish.x > 0.0) {
            // Capture boxes supply nearby objects. Outside them reflect the
            // atmospheric sky without sampling the active depth attachment.
            vec2 optics = glassOptics(normal, view, base.a, roughness);
            vec3 radiance = mirrored;
            if (frame.cameraPosition.w > 0.5 && frame.cameraPosition.w < 1.5) {
                float skyWeight = smoothstep(-0.06, 0.18, reflected.y) * (1.0 - reflectionCoverage)
                    * (1.0 - roughness);
                radiance = mix(radiance, lowerSky(sampleSky(reflected).rgb, reflected), skyWeight);
            }
            // Correct straight alpha so reflected energy survives on clear panes.
            vec3 coat = radiance * (optics.y * ao * reflectionScale / max(optics.x, 0.01));
            vec3 direct = max(lit - ambient, vec3(0.0));
            lit = mix(lit, coat + direct + ambientDiffuse * ao * (1.0 - optics.y), frame.finish.x);
        }
#endif
        float totalLuma = max(dot(luma, lit), 1e-6);
        sunFraction = dot(luma, sun) / totalLuma;
        ambientFraction = dot(luma, ambient) / totalLuma;
        // Screen-space occlusion reads every gap between strands as a crevice; the strands' own shade already
        // darkens the depth of the hair, so it takes only part of that loss.
        if (layers.kind == surfaceHair)
            ambientFraction *= 0.4;
        // Skin blurs fine shadows away under the surface: the hard edge of a screen-space contact shadow on a face
        // reads as a stain, so it keeps only a trace of one.
        if (layers.kind == surfaceSkin || layers.kind == surfaceEye)
            sunFraction *= 0.2;
        // The ball sits in its socket: the lid shade above already stands for what the screen would occlude.
        if (layers.kind == surfaceEye)
            ambientFraction *= 0.35;
        nearLight = dominantLight;
        nearShare = dominantLuma / totalLuma;
        diffuse = albedo * (1.0 - metal);
    } else {
        lit = albedo;
    }
#ifdef GAME_RADIANCE
    // A game may replace or veil the finished light: skies, plumes, haze. Coverage scales tagged glazing's opacity.
    float gameCoverage = 1.0;
    if (debugView == 0) {
        const vec3 before = lit;
        gameRadiance(worldPosition, normal, albedo, lit, gameCoverage);
        if (before != lit) {
            const float kept = clamp(dot(before, vec3(0.2126, 0.7152, 0.0722)) / max(dot(lit, vec3(0.2126, 0.7152, 0.0722)), 1e-6), 0.0, 1.0);
            sunFraction *= kept;
            ambientFraction *= kept;
            nearShare *= kept;
        }
    }
#endif
    if (debugView == 1) {
        lit = vec3(1.0 - clamp(log(linearDepth() / frame.clip.x) / log(frame.clip.y / frame.clip.x), 0.0, 1.0));
    } else if (debugView == 2) {
        lit = (eyeSurface ? corneaNormal : normal) * 0.5 + 0.5;  // An eye shows its tear film.
    } else if (debugView == 3) {
        lit = albedo;
    } else if (debugView == 4) {
        lit = vec3(roughness, metal, ao);
    } else if (debugView == 5) {
        lit = vec3(0.16, 0.83, 0.67);
    } else if (debugView == 6) {
        float geometryFacing = max(dot(geometricNormal, frame.toLight.xyz), 0.0);
        lit = vec3(geometryFacing > 0.0 ? shadow(geometricNormal, geometryFacing) : 0.0);    } else if (debugView == 7) {
        // Lowest visibility among shadowed local lights that reach this point; black also marks back faces.
        float visible = 1.0;
        const uvec2 near = lightsAt(gl_FragCoord.xy, gl_FragCoord.z);
        for (uint i = 0; i < near.y; ++i) {
            LocalLight source = lightEntry(near.x + i);
            vec3 delta = source.positionRange.xyz - worldPosition;
            if (source.cone.z <= 0.0 || dot(delta, delta) >= source.positionRange.w * source.positionRange.w)
                continue;
            vec3 incoming = normalize(delta);
            if (source.cone.y > 0.5 && dot(-incoming, source.directionOuter.xyz) < source.directionOuter.w)
                continue;
            float facing = dot(geometricNormal, incoming);
            visible = min(visible, facing > 0.0 ? localVisibility(geometricNormal, incoming, source) : 0.0);
        }
        lit = vec3(visible);
    }
    color = vec4(encodeSrgb ? srgb(lit) : lit, sunFraction);
    if (probeCapture) {
        // Alpha: hit distance plus two, negative on back faces. The clear value (1.0) marks the sky.
        float hitDistance = length(worldPosition - frame.cameraPosition.xyz) + 2.0;
        color = vec4(lit, gl_FrontFacing ? hitDistance : -hitDistance);
    }
#ifdef ENGINE_LATE
    if (frame.windHistory.w > 0.0)
        color.rgb = mix(color.rgb, haze(normalize(worldPosition - frame.cameraPosition.xyz)), fogDepth(worldPosition));
    if (frame.volume.x > 0.0)
        color.rgb = throughAir(color.rgb, gl_FragCoord.xy * frame.lightSlices.zw, linearDepth());
    // Clouds only come between the two when one of them is up in the layer.
    if (frame.atmosphere.x > 0.5 && max(worldPosition.y, frame.cameraPosition.y) > frame.atmosphere.z) {
        vec4 cloud = textureLod(clouds, gl_FragCoord.xy * frame.lightSlices.zw, 0.0);
        color.rgb = color.rgb * (1.0 - cloud.a) + cloud.rgb;
    }
#else
    surfaceData = packSurface(SurfaceData(normal, ambientFraction, nearShare, nearLight, diffuse));
#endif
    if (blending != 0u)
        color.a = strength;
#ifdef ENGINE_LATE
    if ((material.detail.y & 64u) != 0u) {
        color.a = strength * glassOptics(normal, view, base.a, roughness).x;
#ifdef GAME_RADIANCE
        color.a *= gameCoverage;
#endif
    }
#endif
}
