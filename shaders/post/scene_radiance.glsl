#ifndef ENGINE_SCENE_RADIANCE_GLSL
#define ENGINE_SCENE_RADIANCE_GLSL

#include "post/post_common.glsl"

layout(set = 0, binding = 0) uniform sampler2D textures[];
layout(set = 0, binding = 3) uniform usampler2D sceneSurface;
layout(set = 0, binding = 4) uniform sampler2D sceneDepth;
layout(set = 0, binding = 9) uniform sampler2D clouds;
layout(set = 0, binding = 36) uniform sampler2D ambientLight;
layout(set = 0, binding = 37) uniform sampler2D ambientDepth;
#include "common/fog.glsl"
#define ENGINE_VOLUME_LOOKUP
#include "common/volume.glsl"
#include "common/lights.glsl"
#include "common/surface_pack.glsl"

vec3 worldAt(vec2 sampleUv, float depth) {
    vec4 homogeneous = frame.inverseViewProjection * vec4(sampleUv * 2.0 - 1.0, depth, 1.0);
    return frame.cameraPosition.xyz + homogeneous.xyz / homogeneous.w;
}

// Water optics are by far the largest shader here, so only the water variant of the pass compiles them.
#ifdef ENGINE_WATER
#include "post/water.glsl"
#endif

float viewDepth(float depth);

// Bounced light and sky visibility from the half-resolution passes, from the samples on this pixel's surface.
vec4 gatheredLight(float depth, vec3 position, vec3 normal) {
    ivec2 size = textureSize(ambientLight, 0);
    vec2 at = (gl_FragCoord.xy - 0.5) * 0.5;
    ivec2 first = ivec2(floor(at - 0.25));
    float distance = viewDepth(depth);
    vec4 sum = vec4(0.0);
    float weights = 0.0;
    vec4 closest = vec4(0.0, 0.0, 0.0, 1.0);
    float closestOff = 1e9;
    for (int i = 0; i < 4; ++i) {
        ivec2 pixel = clamp(first + ivec2(i & 1, i >> 1), ivec2(0), size - 1);
        float there = texelFetch(ambientDepth, pixel, 0).r;
        // Which of its 2 x 2 pixels the sample stands on, as in ambient/ambient.glsl.
        vec2 sampled = vec2(pixel) + 0.5 * float((pixel.x ^ pixel.y) & 1);
        vec4 value = texelFetch(ambientLight, pixel, 0);
        float off = abs(there - distance);
        if (off < closestOff) {
            closestOff = off;
            closest = value;
        }
        if (there >= 1e9)
            continue;
        vec2 uvThere = (sampled * 2.0 + 0.5) * frame.lightSlices.zw;
        vec3 delta = worldAt(uvThere, (frame.clip.y - frame.clip.x * frame.clip.y / there) / (frame.clip.y - frame.clip.x)) - position;
        vec2 near = max(1.25 - abs(sampled - at), 0.0);
        float weight = near.x * near.y * max(1.0 - abs(dot(normal, delta)) / (distance * 0.01 + 0.005), 0.0);
        sum += value * weight;
        weights += weight;
    }
    return weights > 1e-4 ? sum / weights : closest;
}

// Scenes without an occlusion radius get a small, fixed pattern in screen space.
float ambientOcclusion(vec2 current, vec3 position, vec3 normal) {
    vec2 pixel = 1.0 / vec2(textureSize(sceneDepth, 0));
    float occlusion = 0.0;
    const vec2 directions[8] = vec2[](vec2(1, 0), vec2(1, 1), vec2(0, 1), vec2(-1, 1),
        vec2(-1, 0), vec2(-1, -1), vec2(0, -1), vec2(1, -1));
    for (int i = 0; i < 8; ++i) {
        vec2 sampleUv = current + directions[i] * pixel * (i % 2 == 0 ? 6.0 : 11.0);
        if (any(greaterThan(abs(sampleUv - 0.5), vec2(0.5))))
            continue;
        float depth = texture(sceneDepth, sampleUv).r;
        if (depth >= 0.999999)
            continue;
        vec3 delta = worldAt(sampleUv, depth) - position;
        float lengthSquared = dot(delta, delta);
        if (lengthSquared > 1e-6)
            occlusion += max(dot(normal, delta * inversesqrt(lengthSquared)) - 0.05, 0.0) / (1.0 + lengthSquared * 6.0);
    }
    return 1.0 - clamp(occlusion * (1.28 / 8.0) * post.controls.w, 0.0, 0.65);
}

// Light bounced inside a crevice keeps it from going unnaturally black, while deep occlusion still reaches near
// zero: a fit for mid-grey surfaces.
float occlusionTone(float visibility) {
    const float albedo = 0.45;
    float a = 2.0404 * albedo - 0.3324;
    float b = -4.7951 * albedo + 0.6417;
    float c = 2.7552 * albedo + 0.6903;
    visibility = max(visibility, ((visibility * a + b) * visibility + c) * visibility);
    return pow(visibility, max(post.controls.w, 0.0));
}

// Filter occlusion instead of interpolating depth across silhouettes. A
// subpixel pan then changes the weight of a blocker continuously.
float contactHit(vec2 coord, float rayDepth, float stretch, vec2 entry, vec2 exitRange) {
    vec4 z = textureGather(sceneDepth, coord, 0);
    vec4 d = frame.clip.x * frame.clip.y / (frame.clip.y - z * (frame.clip.y - frame.clip.x));
    vec4 gap = (rayDepth - d) * stretch;
    vec4 hit = smoothstep(entry.x, entry.y, gap) * (1.0 - smoothstep(exitRange.x, exitRange.y, gap));
    vec2 f = fract(coord * vec2(textureSize(sceneDepth, 0)) - .5);
    return mix(mix(hit.w, hit.z, f.x), mix(hit.x, hit.y, f.x), f.y);
}

float contactShadow(vec3 position, vec3 normal) {
    vec3 direction = frame.toLight.xyz;
    // Stop once the projected trace spans too few pixels to distinguish a blocker.
    float reach = frame.transport.z;
    vec3 upward = vec3(frame.viewProjection[0][1], frame.viewProjection[1][1], frame.viewProjection[2][1]);
    float pixels = 0.25 * reach * length(upward) * float(textureSize(sceneDepth, 0).y) * 0.5
        / max(distance(position, frame.cameraPosition.xyz), 1e-3);
    float strength = smoothstep(3.0, 6.0, pixels);
    // Where the surface barely faces the sun the trace runs along the surface itself and hits its own facets:
    // hard shards on a curved cheek. The shadow map and the terminator already shape the light there.
    strength *= smoothstep(0.04, 0.34, dot(normal, direction));
    if (strength <= 0.0 || frame.transport.y <= 0.0)
        return 1.0;
    float occlusion = 0.0;
    // Spend extra samples near the receiver rather than stepping over thin feet.
    float detail = clamp((reach - 1.0) * 2.0, 0.0, 1.0);
    vec3 origin = position + normal * mix(0.018, 0.006, detail);
    vec4 projectedOrigin = cameraClip(origin);
    vec4 projectedStep = frame.viewProjection * vec4(direction, 0.0);
    int steps = int(ceil(6.0 * clamp(reach, 1.0, 2.0)));
    for (int i = 1; i <= steps; ++i) {
        float t = float(i) / float(steps);
        float offset = 0.252 * reach * mix(t, t * (0.32 + 0.68 * t), detail);
        vec4 projected = projectedOrigin + projectedStep * offset;
        vec2 coord = projected.xy / projected.w * 0.5 + 0.5;
        if (projected.w <= 0.0 || any(lessThan(coord, vec2(0))) || any(greaterThan(coord, vec2(1))))
            break;
        float stretch = length(origin + direction * offset - frame.cameraPosition.xyz) / projected.w;
        float thickness = mix(0.046, 0.024 + 0.11 * offset, detail);
        float hit = contactHit(coord, projected.w, stretch,
            mix(vec2(.008,.026),vec2(.003,.013),detail),vec2(thickness,thickness+.044));
        float fade = 1.0 - float(i - 1) / float(steps + 1);
        occlusion = max(occlusion, hit * fade);
    }
    return 1.0 - occlusion * frame.transport.y * strength;
}

// Short screen-space march toward a local light. The per-pixel start offset hides step banding.
float localContactShadow(vec3 position, vec3 normal, LocalLight source) {
    vec3 toLight = source.positionRange.xyz - position;
    float lightDistance = length(toLight);
    vec3 direction = toLight / max(lightDistance, 1e-4);
    if (dot(normal, direction) <= 0.0)
        return 1.0;
    float rayLength = min(0.16 * frame.transport.z, lightDistance * 0.7);
    int steps = int(ceil(8.0 * clamp(frame.transport.z, 1.0, 1.5)));
    float stepLength = rayLength / float(steps);
    float jitter = .5 + .31 * sin(dot(position, vec3(17.0, 21.0, 29.0)));
    vec3 origin = position + normal * 0.006;
    float occlusion = 0.0;
    for (int i = 0; i < steps; ++i) {
        float travelled = (float(i) + jitter) * stepLength + 0.004;
        vec3 ray = origin + direction * travelled;
        vec4 projected = cameraClip(ray);
        if (projected.w <= 0.0)
            break;
        vec2 coord = projected.xy / projected.w * 0.5 + 0.5;
        if (any(lessThan(coord, vec2(0))) || any(greaterThan(coord, vec2(1))))
            break;
        float thickness = 0.035 + projected.w * 0.01;
        float hit = contactHit(coord, projected.w, 1.0, vec2(.002,.008), vec2(thickness,thickness*1.8));
        // A light of radius R at distance D blurs an occluder `travelled` away into a penumbra about
        // travelled * R / D wide. Once that passes about a centimetre the shadow map's soft shadow is the
        // right answer, and a binary screen-space hit would draw a hard stepped edge (a nose across a face).
        float penumbra = travelled * source.cone.w / max(lightDistance, 1e-3);
        float penumbraLimit = mix(0.01, 0.029, clamp(frame.transport.z - 1.0, 0.0, 1.0));
        hit *= 1.0 - smoothstep(0.002, penumbraLimit, penumbra);
        occlusion = max(occlusion, hit * (1.0 - travelled / rayLength * 0.6));
    }
    return 1.0 - occlusion;
}

// `veil`: how much cloud stands before the sky there. Stars go out long before a cloud is thick.
vec3 proceduralBackground(vec3 direction, float veil) {
    vec4 sky = sampleSky(direction);
    const float solarRadius = 0.00465;
    float angle = acos(clamp(dot(frame.toLight.xyz, direction), -1.0, 1.0));
    float pixelAngle = max(0.00015, 0.7 / float(textureSize(sceneColor, 0).y));
    float disc = 1.0 - smoothstep(solarRadius - pixelAngle, solarRadius + pixelAngle, angle);
    if (frame.skySun.w > 0.0 && frame.skySun.y < -0.04 && direction.y > 0.0) {
        // Stars: at most one to a cell of a grid laid over the faces of a cube.
        vec3 size = abs(direction);
        float major = max(size.x, max(size.y, size.z));
        vec2 face = (major == size.y ? direction.xz : major == size.x ? direction.yz : direction.xy) / major * 90.0
            + (major == size.y ? 0.0 : major == size.x ? 300.0 : 700.0);
        uvec2 cell = uvec2(ivec2(floor(face)) + 4096);
        uint seed = cell.x * 1597334677u ^ cell.y * 3812015801u ^ (direction[major == size.y ? 1 : major == size.x ? 0 : 2] > 0.0 ? 77u : 991u);
        uvec3 mixed = uvec3(seed, seed ^ 0x9E3779B9u, seed ^ 0x7F4A7C15u) * 2654435769u;
        mixed ^= mixed >> 15; mixed *= 2246822519u; mixed ^= mixed >> 13;
        vec3 roll = vec3(mixed & 0xFFFFFFu) / float(0xFFFFFF);
        float away = length((fract(face) - 0.2 - 0.6 * roll.xy) / 90.0) * major;
        float width = max(0.00045, 0.55 / float(textureSize(sceneColor, 0).y));
        float bright = pow(roll.z, 26.0) * smoothstep(-0.04, -0.2, frame.skySun.y) * smoothstep(0.0, 0.3, direction.y) * pow(1.0 - clamp(veil, 0.0, 1.0), 5.0);
        sky.rgb += mix(vec3(1.0, 0.86, 0.7), vec3(0.75, 0.86, 1.0), roll.x) * (0.16 * bright * exp(-away * away / (width * width)));
    }
    if (frame.skySun.w > 0.0)
        disc *= smoothstep(0.92, 0.45, veil);  // Behind a closed sky there is no disc to see, only light.
    return lowerSky(sky.rgb, direction) + frame.radiance.rgb * (disc * sky.a / (pi * solarRadius * solarRadius));
}

float viewDepth(float depth) {
    return (frame.clip.x * frame.clip.y) / mix(frame.clip.y, frame.clip.x, depth);
}

vec4 upsampleClouds(float depth) {
    ivec2 size = textureSize(clouds, 0);
    vec2 samplePosition = uv * vec2(size) - 0.5;
    ivec2 first = ivec2(floor(samplePosition));
    vec2 fraction = fract(samplePosition);
    vec4 sum = vec4(0.0);
    float weightSum = 0.0;
    for (int y = 0; y < 2; ++y) {
        for (int x = 0; x < 2; ++x) {
            ivec2 pixel = clamp(first + ivec2(x, y), ivec2(0), size - 1);
            vec2 coord = (vec2(pixel) + 0.5) / vec2(size);
            float tapDepth = texture(sceneDepth, coord).r;
            float distance = viewDepth(depth);
            float delta = abs(viewDepth(tapDepth) - distance);
            float compatible = 1.0 - smoothstep(0.08, max(0.25, distance * 0.04), delta);
            float weight = (x == 0 ? 1.0 - fraction.x : fraction.x)
                * (y == 0 ? 1.0 - fraction.y : fraction.y) * compatible;
            sum += texelFetch(clouds, pixel, 0) * weight;
            weightSum += weight;
        }
    }
    return sum / max(weightSum, 0.001);
}

vec3 applyGlazing(vec3 color, float depth) {
    vec3 normal = normalize(cross(frame.glazingAcross.xyz, frame.glazingUp.xyz));
    vec3 fromEye = worldAt(uv, depth) - frame.cameraPosition.xyz;
    float toward = dot(normal, fromEye);
    if (abs(toward) < 1e-6)
        return color;
    float t = dot(normal, frame.glazingCenter.xyz - frame.cameraPosition.xyz) / toward;
    if (t <= 0.0 || t >= 1.0)
        return color;
    vec3 offset = frame.cameraPosition.xyz + fromEye * t - frame.glazingCenter.xyz;
    if (abs(dot(offset, frame.glazingAcross.xyz)) > frame.glazingAcross.w
        || abs(dot(offset, frame.glazingUp.xyz)) > frame.glazingUp.w)
        return color;
    vec3 ray = normalize(fromEye);
    float fresnel = 0.04 + 0.96 * pow(max(1.0 - abs(dot(ray, normal)), 0.0), 5.0);
    vec3 reflection = textureLod(textures[nonuniformEXT(frame.environmentSlots[0].x)],
        sphereUv(reflect(ray, normal)), 0.0).rgb * frame.indirectSettings.x;
    return mix(color, reflection, fresnel * frame.glazingCenter.w);
}

vec3 sceneRadiance() {
    vec4 hdr = texture(sceneColor, uv);
    vec3 color = hdr.rgb;
    float depth = texture(sceneDepth, uv).r;
    // Alpha below zero: no opaque surface. A mesh fading in here blends over the finished sky later.
    if (hdr.a < 0.0)
        depth = 1.0;
    if (depth < 0.999999) {
        SurfaceData surface = unpackSurface(texelFetch(sceneSurface, ivec2(gl_FragCoord.xy), 0).xy);
        vec3 normal = surface.normal;
        vec3 position = worldAt(uv, depth);
        float ambientLoss = 0.0;
        vec3 bounced = vec3(0.0);
        if (surface.ambientShare > 0.0 && frame.bounce.z > 0.0) {
            vec4 gathered = gatheredLight(depth, position, normal);
            if (frame.indirectSettings.y > 0.0)
                ambientLoss = surface.ambientShare * (1.0 - occlusionTone(gathered.a));
            else if (post.controls.w != 0.0)
                ambientLoss = surface.ambientShare * (1.0 - ambientOcclusion(uv, position, normal));
            bounced = gathered.rgb * surface.diffuse * frame.bounce.x;
        } else if (surface.ambientShare > 0.0 && post.controls.w != 0.0) {
            ambientLoss = surface.ambientShare * (1.0 - ambientOcclusion(uv, position, normal));
        }
        float sunLoss = 0.0;
        if (hdr.a != 0.0)
            sunLoss = hdr.a * (1.0 - contactShadow(position, normal));
        float localLoss = 0.0;
        if (frame.indirectSettings.z > 0.0 && surface.localShare > 0.01) {
            const uvec2 near = lightsAt(uv / frame.lightSlices.zw, depth);
            if (surface.localLight < near.y)
                localLoss = surface.localShare * frame.indirectSettings.z
                    * (1.0 - localContactShadow(position, normal, lightEntry(near.x + surface.localLight)));
        }
        color = color * max(0.0, 1.0 - ambientLoss - sunLoss - localLoss) + bounced;
        if (frame.windHistory.w > 0.0) {
            vec3 direction = normalize(position - frame.cameraPosition.xyz);
            color = mix(color, haze(direction), fogDepth(position));
        }
    } else if (frame.cameraPosition.w > 0.5) {
        vec3 direction = normalize(worldAt(uv, 1.0) - frame.cameraPosition.xyz);
        color = frame.cameraPosition.w > 1.5
            ? textureLod(textures[nonuniformEXT(frame.environmentSlots[1].z)], sphereUv(direction), 0.0).rgb
            : proceduralBackground(direction, frame.atmosphere.x > 0.5 ? upsampleClouds(depth).a : 0.0);
        if (frame.cameraPosition.w > 1.5 && frame.windHistory.w > 0.0) {
            float distantHaze = (1.0 - exp(-frame.windHistory.w * 345.0))
                * smoothstep(0.035, 0.23, -direction.y);
            color = mix(color, haze(direction), distantHaze);
        }
    }
    if (frame.atmosphere.x > 0.5) {
        vec4 cloud = upsampleClouds(depth);
        // With the sun long gone there is only a little moon and town left to light the clouds.
        color = color * (1.0 - cloud.a) + cloud.rgb * (frame.skySun.w > 0.0 ? mix(0.34, 1.0, smoothstep(-0.24, -0.08, frame.skySun.y)) : 1.0);
    }
#ifdef ENGINE_WATER
    if (frame.waterMinimum.w > 0.5)
        color = applyWater(color, depth);
#endif
    if (frame.glazingCenter.w > 0.0)
        color = applyGlazing(color, depth);
    if (frame.volume.x > 0.0)
        color = throughAir(color, uv, frame.clip.x * frame.clip.y / (frame.clip.y - depth * (frame.clip.y - frame.clip.x)));
    return color;
}

#endif
