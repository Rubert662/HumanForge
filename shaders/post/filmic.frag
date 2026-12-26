#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_nonuniform_qualifier : require

#include "post/post_common.glsl"

layout(set = 0, binding = 5, std430) readonly buffer Exposure { float value; } exposure;
layout(set = 0, binding = 18) uniform sampler2D resolvedHdr;
layout(set = 0, binding = 19) uniform sampler2D bloomPyramid;
layout(set = 0, binding = 4) uniform sampler2D sceneDepth;

#include "common/rain.glsl"

vec3 acesFilm(vec3 value) {
    const mat3 inputMatrix = transpose(mat3(
        0.59719, 0.35458, 0.04823,
        0.07600, 0.90834, 0.01566,
        0.02840, 0.13383, 0.83777));
    const mat3 outputMatrix = transpose(mat3(
        1.60475, -0.53108, -0.07367,
        -0.10208, 1.10813, -0.00605,
        -0.00327, -0.07276, 1.07602));
    vec3 rgb = inputMatrix * value;
    vec3 numerator = rgb * (rgb + 0.0245786) - 0.000090537;
    vec3 denominator = rgb * (0.983729 * rgb + 0.4329510) + 0.238081;
    return clamp(outputMatrix * (numerator / denominator), 0.0, 1.0);
}

// AgX (Troy Sobotka's look-free base) with Benjamin Wrensch's polynomial fit of its sigmoid.
vec3 agx(vec3 value) {
    const mat3 inset = mat3(0.842479062253094, 0.0423282422610123, 0.0423756549057051,
        0.0784335999999992, 0.878468636469772, 0.0784336,
        0.0792237451477643, 0.0791661274605434, 0.879142973793104);
    const mat3 outset = mat3(1.19687900512017, -0.0528968517574562, -0.0529716355144438,
        -0.0980208811401368, 1.15190312990417, -0.0980434501171241,
        -0.0990297440797205, -0.0989611768448433, 1.15107367264116);
    const float minimumEv = -12.47393;
    const float maximumEv = 4.026069;
    vec3 x = clamp(log2(max(inset * value, 1e-10)), minimumEv, maximumEv);
    x = (x - minimumEv) / (maximumEv - minimumEv);
    vec3 x2 = x * x;
    vec3 x4 = x2 * x2;
    x = 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
    return clamp(pow(max(outset * x, 0.0), vec3(2.2)), 0.0, 1.0);
}

// Uchimura's "GT" curve: a power toe, a linear section and an exponential shoulder, each set separately.
float gtCurve(float x, float toe, float peak, float start, float length) {
    const float slope = 1.0;
    float linearEnd = start + (peak - start) * length / slope;
    float shoulderStart = start + slope * (linearEnd - start);
    float curvature = -(slope * peak / (peak - shoulderStart)) / peak;
    float toeWeight = 1.0 - smoothstep(0.0, start, x);
    float shoulderWeight = step(linearEnd, x);
    float linearWeight = 1.0 - toeWeight - shoulderWeight;
    float toeValue = start * pow(max(x / start, 0.0), toe);
    float linearValue = start + slope * (x - start);
    float shoulderValue = peak - (peak - shoulderStart) * exp(curvature * (x - linearEnd));
    return toeValue * toeWeight + linearValue * linearWeight + shoulderValue * shoulderWeight;
}

// Khronos PBR Neutral: linear up to a knee, then a soft shoulder that desaturates only the brightest
// colors, so base colors render as authored. Blender and many DCC tools offer it as their neutral view.
vec3 pbrNeutral(vec3 color) {
    const float startCompression = 0.8 - 0.04;
    const float desaturation = 0.15;
    float x = min(color.r, min(color.g, color.b));
    float offset = x < 0.08 ? x - 6.25 * x * x : 0.04;
    color -= offset;
    float peak = max(color.r, max(color.g, color.b));
    if (peak < startCompression)
        return clamp(color, 0.0, 1.0);
    const float d = 1.0 - startCompression;
    float newPeak = 1.0 - d * d / (peak + d - startCompression);
    color *= newPeak / peak;
    float g = 1.0 - 1.0 / (desaturation * (peak - newPeak) + 1.0);
    return clamp(mix(color, vec3(newPeak), g), 0.0, 1.0);
}

vec3 toneMap(vec3 color) {
    uint mapper = uint(frame.gradeTone.x + 0.5);
    if (mapper == 1u)
        return agx(color);
    if (mapper == 3u)
        return pbrNeutral(color);
    if (mapper == 2u) {
        vec4 c = frame.gradeCurve;
        vec3 perChannel = vec3(gtCurve(color.r, c.x, c.y, c.z, c.w), gtCurve(color.g, c.x, c.y, c.z, c.w),
            gtCurve(color.b, c.x, c.y, c.z, c.w));
        // A strong toe applied per channel shifts the hue of dark colors (dim warm walls turn orange), so the
        // toe acts on luminance and keeps the color's ratios; toward the shoulder the per-channel curve takes
        // over, so very bright colors still desaturate toward white.
        float luminance = dot(color, vec3(0.2126, 0.7152, 0.0722));
        vec3 preserved = color * (gtCurve(luminance, c.x, c.y, c.z, c.w) / max(luminance, 1e-6));
        float linearEnd = c.z + (c.y - c.z) * c.w;
        return clamp(mix(preserved, perChannel, smoothstep(c.z, linearEnd, luminance)), 0.0, 1.0);
    }
    return acesFilm(color);
}

vec3 bloom() {
    // Choose comparable radii in screen space when the render resolution changes.
    float level = log2(float(textureSize(bloomPyramid, 0).y) / 360.0);
    return textureLod(bloomPyramid, uv, level).rgb * 0.27
        + textureLod(bloomPyramid, uv, level + 1.0).rgb * 0.25
        + textureLod(bloomPyramid, uv, level + 2.0).rgb * 0.21
        + textureLod(bloomPyramid, uv, level + 3.0).rgb * 0.15
        + textureLod(bloomPyramid, uv, level + 4.0).rgb * 0.08
        + textureLod(bloomPyramid, uv, level + 5.0).rgb * 0.04;
}

void main() {
    if (post.debugView != 0) {
        outputColor = vec4(clamp(texture(sceneColor, uv).rgb, 0.0, 1.0), 1.0);
        return;
    }
    // The resolve pass always runs first for color views, so scene shading is compiled in one place only.
    vec3 color = texelFetch(resolvedHdr, ivec2(gl_FragCoord.xy), 0).rgb;
    if (post.controls.z > 0.0)
        color += post.controls.z * bloom();
    if (frame.weather.z > 0.0) {
        float depth = textureLod(sceneDepth, uv, 0.0).r;
        vec4 place = frame.inverseViewProjection * vec4(uv * 2.0 - 1.0, min(depth, 0.99999), 1.0);
        vec3 ray = place.xyz / place.w;
        float away = length(ray);
        // Drops gather the light around them: the sky's, and at night whatever the street gives off.
        vec3 drop = max(frame.irradiance[0].rgb * 0.26, vec3(0.0)) + color * 0.40 + frame.radiance.rgb * 0.012
            + textureLod(bloomPyramid, uv, log2(float(textureSize(bloomPyramid, 0).y) / 360.0) + 4.0).rgb * 0.75;
        vec3 face = cross(dFdx(ray), dFdy(ray));
        float upward = abs(face.y) / max(length(face), 1e-9);
        color += (drop - color * 0.45) * 0.8 * rainSplash(ray + frame.cameraPosition.xyz, upward, away, frame.weather.w);
        // Light in wet air: what shines brighter than the sky's own share spreads into a soft halo.
        float wide = log2(float(textureSize(bloomPyramid, 0).y) / 360.0);
        vec3 halo = textureLod(bloomPyramid, uv, wide + 3.0).rgb * 0.5 + textureLod(bloomPyramid, uv, wide + 4.6).rgb * 0.5;
        color += max(halo - frame.irradiance[0].rgb * 0.5, 0.0) * 0.13 * frame.weather.z;
        // Spray hangs over a street where the drops burst.
        float drift = rainNoise((ray + frame.cameraPosition.xyz).xz * 0.16 + frame.weather.w * vec2(0.35, 0.2));
        color = mix(color, drop, 0.17 * frame.weather.z * smoothstep(0.85, 1.0, upward) * smoothstep(5.0, 45.0, away) * smoothstep(0.25, 0.85, drift));
        // A drop is a tiny lens: seen against something dark it shines, before a bright sky it all but vanishes.
        float against = dot(color, vec3(0.3, 0.6, 0.1)) / max(dot(drop, vec3(0.3, 0.6, 0.1)), 1e-5);
        color = mix(color, drop, fallingRain(ray / away, away, frame.weather.w) * mix(1.15, 0.40, smoothstep(0.45, 1.6, against)));
    }
    float gain = post.controls.x * (post.controls.y > 0.5 ? exposure.value : 1.0);
    color = max(color * post.grade.rgb * gain, 0.0);
    // Grade in scene-linear light: white balance, contrast around 18% grey, saturation and vibrance.
    color = max(mat3(frame.gradeBalance) * color, 0.0);
    const vec3 luma = vec3(0.2126, 0.7152, 0.0722);
    if (frame.gradeTone.z != 1.0)
        color = 0.18 * pow(max(color, 1e-6) / 0.18, vec3(frame.gradeTone.z));
    float luminance = dot(color, luma);
    float saturation = post.grade.w;
    if (frame.gradeTone.w != 0.0) {
        float peak = max(color.r, max(color.g, color.b));
        float chroma = peak > 1e-6 ? (peak - min(color.r, min(color.g, color.b))) / peak : 0.0;
        saturation *= 1.0 + frame.gradeTone.w * (1.0 - chroma);
    }
    vec3 display = toneMap(max(mix(vec3(luminance), color, saturation), 0.0));
    // Display-referred: black point, then lift/gamma/gain on gamma-encoded values.
    float blackPoint = frame.gradeTone.y;
    if (blackPoint > 0.0)
        display = max(display - blackPoint, 0.0) / (1.0 - blackPoint);
    if (frame.gradeLift.w > 0.5) {
        vec3 encoded = pow(display, vec3(1.0 / 2.2));
        encoded = frame.gradeGain.rgb * (encoded + frame.gradeLift.rgb * (1.0 - encoded));
        encoded = pow(clamp(encoded, 0.0, 1.0), 1.0 / frame.gradeGamma.rgb);
        display = pow(encoded, vec3(2.2));
    }
    outputColor = vec4(display, 1.0);
}
