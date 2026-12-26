#version 460
#extension GL_GOOGLE_include_directive : require

// Temporal anti-aliasing on the tone-mapped image. The camera projection is jittered by a sub-pixel
// offset each frame; this pass finds where each pixel was last frame (through depth, or from the motion
// target for objects that moved by themselves), clips that colour to the current pixel's neighbourhood so
// newly visible surfaces cannot ghost, and blends. The current picture may be smaller than the output: over
// a few frames its offset samples fill in the detail.

#include "common/frame.glsl"

layout(set = 0, binding = 4) uniform sampler2D sceneDepth;
layout(set = 0, binding = 5, std430) readonly buffer Exposure { float value; float change; } exposure;
layout(set = 0, binding = 20) uniform sampler2D history;
layout(set = 0, binding = 21) uniform sampler2D current;
layout(set = 0, binding = 33) uniform sampler2D motions;
layout(set = 0, binding = 35) uniform sampler2D previousDepth;

layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 outputColor;

vec3 toYCoCg(vec3 c) {
    return vec3(dot(c, vec3(0.25, 0.5, 0.25)), dot(c, vec3(0.5, 0.0, -0.5)), dot(c, vec3(-0.25, 0.5, -0.25)));
}

vec3 fromYCoCg(vec3 c) {
    return vec3(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z);
}

// Five bilinear taps approximating a Catmull-Rom filter, so history stays sharp when resampled.
vec3 sampleHistory(vec2 position) {
    vec2 size = vec2(textureSize(history, 0));
    vec2 texel = position * size;
    vec2 center = floor(texel - 0.5) + 0.5;
    vec2 f = texel - center;
    vec2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    vec2 w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    vec2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    vec2 w3 = f * f * (-0.5 + 0.5 * f);
    vec2 w12 = w1 + w2;
    vec2 offset12 = w2 / w12;
    vec2 p0 = (center - 1.0) / size;
    vec2 p3 = (center + 2.0) / size;
    vec2 p12 = (center + offset12) / size;
    vec3 result = textureLod(history, vec2(p12.x, p0.y), 0.0).rgb * (w12.x * w0.y)
        + textureLod(history, vec2(p0.x, p12.y), 0.0).rgb * (w0.x * w12.y)
        + textureLod(history, p12, 0.0).rgb * (w12.x * w12.y)
        + textureLod(history, vec2(p3.x, p12.y), 0.0).rgb * (w3.x * w12.y)
        + textureLod(history, vec2(p12.x, p3.y), 0.0).rgb * (w12.x * w3.y);
    float total = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
    // The filter sharpens a little. Fed with its own output while the view drifts, it would raise stripes one pixel wide out of
    // nothing (tried with a third of the range as leeway: weaves on a grainy road at night), so it may not leave the range of the
    // four texels around.
    ivec2 corner = ivec2(center - 0.5), last = textureSize(history, 0) - 1;
    vec3 a = texelFetch(history, clamp(corner, ivec2(0), last), 0).rgb, b = texelFetch(history, clamp(corner + ivec2(1, 0), ivec2(0), last), 0).rgb;
    vec3 c = texelFetch(history, clamp(corner + ivec2(0, 1), ivec2(0), last), 0).rgb, d = texelFetch(history, clamp(corner + 1, ivec2(0), last), 0).rgb;
    return clamp(result / total, min(min(a, b), min(c, d)), max(max(a, b), max(c, d)));
}

// Moves the history colour toward the neighbourhood mean until it lies inside the box.
vec3 clipToBox(vec3 low, vec3 high, vec3 value) {
    vec3 middle = 0.5 * (low + high);
    vec3 extent = 0.5 * (high - low) + 1e-5;
    vec3 offset = value - middle;
    vec3 units = abs(offset / extent);
    float largest = max(units.x, max(units.y, units.z));
    return largest > 1.0 ? middle + offset / largest : value;
}

// The past as it would look at this frame's exposure. Without this, while the eye adapts, pixels refreshed on different frames
// would differ in brightness and lay a weave over everything smooth. Most tone curves are near enough x / (1 + x); AgX is
// steeper in the dark, so there its measured slope (share of a change in exposure that reaches the picture) is used.
vec3 exposedNow(vec3 past) {
    float change = exposure.change > 0.25 && exposure.change < 4.0 ? pow(exposure.change, frame.gradeTone.z) : 1.0;
    if (uint(frame.gradeTone.x + 0.5) == 1u) {
        float s = sqrt(clamp(dot(past, vec3(0.25, 0.5, 0.25)), 0.0, 0.95));
        return past * pow(change, max(2.098 + s * (-5.605 + s * (9.482 + s * (-8.784 + s * 2.855))), 0.0));
    }
    return past * change / (1.0 + (change - 1.0) * clamp(past, 0.0, 1.0));
}

// The brightness of a patch some seven pixels wide, so that a leaf or a blade hit or missed hardly shows in it.
float patchLight(sampler2D picture, vec2 at) {
    vec2 texel = 1.0 / vec2(textureSize(picture, 0));
    float sum = 0.0;
    for (int i = 0; i < 4; ++i) {
        vec2 way = vec2((i & 1) == 0 ? -1.0 : 1.0, (i & 2) == 0 ? -1.0 : 1.0);
        sum += dot(textureLod(picture, at + texel * way, 0.0).rgb + textureLod(picture, at + texel * way.yx * vec2(-3.0, 3.0), 0.0).rgb, vec3(0.25, 0.5, 0.25));
    }
    return sum / 8.0;
}

float viewDepth(float depth) {
    return frame.clip.x * frame.clip.y / mix(frame.clip.y, frame.clip.x, depth);
}

// The alpha channel holds how many samples the colour is worth.
void main() {
    ivec2 size = textureSize(current, 0);
    if (frame.temporalJitter.z < 0.5) {
        outputColor = vec4(textureLod(current, uv, 0.0).rgb, 0.5);
        return;
    }
    // Where this output pixel fell among the samples of the current picture, which may have fewer pixels.
    vec2 place = (uv + frame.temporalJitter.xy) * vec2(size);
    ivec2 pixel = clamp(ivec2(place), ivec2(0), size - 1);
    vec2 spacing = vec2(textureSize(history, 0)) / vec2(size);
    vec3 sum = vec3(0.0);
    vec3 sumSquares = vec3(0.0);
    vec3 soft = vec3(0.0);
    float softness = 0.0;
    vec3 low = vec3(1e9);
    vec3 high = vec3(-1e9);
    vec3 now = vec3(0.0);
    float coverage = 0.0;
    float closest = 2.0;
    ivec2 closestPixel = pixel;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            ivec2 tap = clamp(pixel + ivec2(x, y), ivec2(0), size - 1);
            vec3 sampleColor = toYCoCg(texelFetch(current, tap, 0).rgb);
            sum += sampleColor;
            sumSquares += sampleColor * sampleColor;
            low = min(low, sampleColor);
            high = max(high, sampleColor);
            // Samples count by their distance to the output pixel's centre, in output pixels.
            vec2 offset = (vec2(tap) + 0.5 - place) * spacing;
            float weight = exp(-2.29 * dot(offset, offset));
            now += sampleColor * weight / (1.0 + sampleColor.x);
            coverage += weight / (1.0 + sampleColor.x);
            float tent = exp(-0.9 * dot(offset, offset)) / (1.0 + sampleColor.x);
            soft += sampleColor * tent;
            softness += tent;
            float depth = texelFetch(sceneDepth, tap, 0).r;
            if (depth < closest) {
                closest = depth;
                closestPixel = tap;
            }
        }
    }
    now = coverage > 1e-4 ? now / coverage : toYCoCg(texelFetch(current, pixel, 0).rgb);
    // Motion of the nearest surface in the neighbourhood keeps silhouettes from dragging the background.
    vec2 steadyUv = (vec2(closestPixel) + 0.5) / vec2(size) - frame.temporalJitter.xy;
    vec4 recorded = texelFetch(motions, closestPixel, 0);
    vec2 velocity = recorded.xy;
    float expected = viewDepth(closest);
    // Leaves and grass know where the wind had them, and else belong to the ground they grow from.
    bool sways = recorded.x < 10.0 && recorded.z > 0.5;
    bool moved = recorded.x < 10.0 && !sways;
    vec4 previous = frame.temporalHistory * vec4(steadyUv * 2.0 - 1.0, closest, 1.0);
    vec2 cameraVelocity = previous.w > 0.0 ? previous.xy / previous.w * 0.5 + 0.5 - steadyUv : vec2(10.0);
    if (!moved) {
        // It did not move by itself, so the camera's motion says where it was.
        if (!sways)
            velocity = cameraVelocity;
        // How deep it lay then. The w of a point carried over is the ratio of the two depths, which stays exact far out, where
        // the depth itself has no digits left. The sky turns past the far plane and nothing lies behind it: it stops there.
        expected = min(expected * max(previous.w, 0.0), frame.clip.y);
    }
    vec2 historyUv = uv + velocity;
    float near = clamp(coverage * (1.0 + now.x), 0.0, 1.0);
    bool lost = any(lessThan(historyUv, vec2(0.0))) || any(greaterThan(historyUv, vec2(1.0)));
    if (!lost) {
        // Something nearer stood there: the surface has only just come into view.
        vec4 depths = textureGather(previousDepth, historyUv);
        float farthest = viewDepth(max(max(depths.x, depths.y), max(depths.z, depths.w)));
        lost = farthest < expected * (moved ? 0.8 : 0.95) - 0.02;
        // Something narrow, an antenna, a mirror's stalk, a finger, never covers all four. If it moves by itself and slid across
        // this surface, what is kept here is partly its colour, and would trail behind it as faint copies.
        if (!lost && viewDepth(min(min(depths.x, depths.y), min(depths.z, depths.w))) < expected * 0.95 - 0.02) {
            ivec2 there = ivec2((historyUv + frame.temporalJitter.xy) * vec2(size));
            for (int i = 0; i < 5 && !lost; ++i) {
                ivec2 aside = i == 0 ? ivec2(0) : ivec2((i & 1) == 0 ? -1 : 1, (i & 2) == 0 ? -1 : 1);
                vec4 other = texelFetch(motions, clamp(there + aside, ivec2(0), size - 1), 0);
                lost = other.x < 10.0 && other.z < 0.5 && length((other.xy - velocity) * vec2(textureSize(history, 0))) > 0.75;
            }
        }
    }
    if (lost) {
        // With nothing to average over time, the neighbours stand in: single samples would saw at every moving outline.
        outputColor = vec4(max(fromYCoCg(soft / softness), 0.0), 0.5);
        return;
    }
    vec3 mean = sum / 9.0;
    vec3 deviation = sqrt(max(sumSquares / 9.0 - mean * mean, 0.0));
    vec3 boxLow = max(low, mean - 1.25 * deviation);
    vec3 boxHigh = min(high, mean + 1.25 * deviation);
    // Something thinner than a pixel, a gutter's edge, a leaf, a blade, is hit in one frame and missed in the next. Where
    // the picture holds still, a miss says nothing: history may differ from this frame's neighbours before it is pulled
    // back. Where it moves, the box is strict again, so nothing trails.
    float motion = length(velocity * vec2(textureSize(history, 0)));
    // Unless something nearer slides past it, or something moves by itself close by: its colour would stay behind.
    vec2 texel = 1.0 / vec2(textureSize(history, 0));
    float fore = closest;
    bool busy = moved;
    for (int i = 0; i < 4; ++i) {
        vec2 aside = historyUv + texel * 7.0 * vec2((i & 1) == 0 ? -1.0 : 1.0, (i & 2) == 0 ? -1.0 : 1.0);
        vec4 depths = textureGather(previousDepth, aside);
        fore = min(fore, min(min(depths.x, depths.y), min(depths.z, depths.w)));
        vec4 beside = textureLod(motions, uv + texel * 7.0 * vec2((i & 1) == 0 ? -1.0 : 1.0, (i & 2) == 0 ? -1.0 : 1.0), 0.0);
        busy = busy || (beside.x < 10.0 && beside.z < 0.5);
    }
    vec4 foreClip = frame.temporalHistory * vec4(steadyUv * 2.0 - 1.0, fore, 1.0);
    vec2 slide = foreClip.w > 0.0 ? foreClip.xy / foreClip.w * 0.5 + 0.5 - steadyUv - cameraVelocity : vec2(1.0);
    float steady = busy ? 0.0 : 1.0 - smoothstep(0.25, 1.0, length(slide / texel));
    float still = steady * (1.0 - smoothstep(0.15, 1.6, motion));
    // A shadow that wandered on, a lamp, the sun coming out: when the whole patch changed, the past is wrong, not unlucky.
    float patchNow = patchLight(current, uv + frame.temporalJitter.xy);
    // Leaves and gravel differ from frame to frame by themselves, so a patch may stray as far as its own grain does.
    float grain = deviation.x / (0.03 + patchNow);
    float patchPast = exposedNow(vec3(patchLight(history, historyUv))).x, strayed = abs(patchNow - patchPast) / (0.03 + patchNow);
    float trust = 1.0 - smoothstep(0.07 + 0.7 * grain, 0.22 + 1.3 * grain, strayed);
    trust *= 1.0 - 0.75 * smoothstep(0.1, 0.5, frame.weather.z);   // Nor may a falling drop hang in the air.
    vec3 loose = trust * max(still, 0.40 * steady) * vec3(0.05 + 0.22 * mean.x + 1.2 * deviation.x, vec2(0.015 + 0.05 * mean.x));
    boxLow -= loose;
    boxHigh += loose;
    // Headlights that travel with the car light the road ever brighter as it comes. The past is then too dark everywhere, and
    // pulling every pixel of it to the edge of its box draws lines one pixel wide. So the past first takes on the patch's light.
    float follow = (1.0 - still) * smoothstep(0.02 + 0.35 * grain, 0.05 + 0.9 * grain, strayed);
    vec3 historyColor = toYCoCg(exposedNow(sampleHistory(historyUv))) * mix(1.0, clamp((0.01 + patchNow) / (0.01 + patchPast), 0.5, 2.0), follow);
    vec3 past = clipToBox(boxLow, boxHigh, historyColor);
    // This frame counts by how near its samples came to the pixel, the history by how many it holds: up to
    // twenty-two while still, fewer while moving, where it is less trustworthy.
    float samples = min(textureLod(history, historyUv, 0.0).a, mix(mix(14.0, 40.0, still), mix(5.0, 12.0, steady), clamp(motion / 8.0, 0.0, 1.0)));
    samples = min(samples, mix(3.0, 22.0, max(trust, follow * steady)));
    // Coming closer, a surface grows on the screen: what was kept of it from farther off is coarser than what there is now, and
    // the more so the more frames ago it was seen.
    float growth = moved ? 1.0 : clamp(previous.w, 1.0, 2.0);
    samples = min(samples, max(0.45 / max(growth * growth - 1.0, 1e-4), 2.5));
    // A moving edge can reveal a surface at nearly the same depth. Retire old
    // samples when reprojection falls outside the local luminance distribution.
    // Keep the full history on stationary railings and subpixel texture detail.
    float mismatch = abs(historyColor.x - past.x) / (0.025 + deviation.x);
    float reject = smoothstep(0.45, 2.0, mismatch) * smoothstep(0.4, 5.0, motion);
    samples *= 1.0 - 0.9 * frame.indirectSettings.w * reject;
    float alpha = max(near / (samples + near), 0.012);
    // Luminance weights stop single bright pixels from flickering through the average.
    float nowWeight = alpha / (1.0 + now.x);
    float pastWeight = (1.0 - alpha) / (1.0 + past.x);
    vec3 blended = (now * nowWeight + past * pastWeight) / (nowWeight + pastWeight);
    outputColor = vec4(max(fromYCoCg(blended), 0.0), samples + near);
}
