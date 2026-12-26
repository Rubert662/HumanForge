#version 460

layout(constant_id = 0) const bool encodeSrgb = false;
layout(set = 0, binding = 12) uniform sampler2D overlay;
layout(set = 0, binding = 14) uniform sampler2D filmicColor;
layout(set = 0, binding = 17) uniform sampler3D colorGrade;
layout(push_constant) uniform Post {
    vec4 controls;
    vec4 grade;
    vec4 lutMinAndStrength;
    vec4 lutMax;
    uint debugView;
    uint includeUi;  // 2: with glass, whose soft gradients need the dither too.
    uint antiAliasing;  // 1: smooth the edges here. 2: the temporal pass has, and some sharpness is due.
} post;

layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 outputColor;

vec3 toSrgb(vec3 color) {
    return mix(color * 12.92, 1.055 * pow(color, vec3(1.0 / 2.4)) - 0.055,
        greaterThan(color, vec3(0.0031308)));
}

vec3 applyGrade(vec3 color) {
    vec3 encoded = toSrgb(clamp(color, 0.0, 1.0));
    vec3 minimum = post.lutMinAndStrength.xyz;
    vec3 inputValue = clamp((encoded - minimum) / (post.lutMax.xyz - minimum), 0.0, 1.0);
    vec3 size = vec3(textureSize(colorGrade, 0));
    vec3 mapped = clamp(textureLod(colorGrade, (inputValue * (size - 1.0) + 0.5) / size, 0.0).rgb, 0.0, 1.0);
    vec3 linearGrade = mix(mapped / 12.92, pow((mapped + 0.055) / 1.055, vec3(2.4)),
        greaterThan(mapped, vec3(0.04045)));
    return mix(color, linearGrade, post.lutMinAndStrength.w);
}

float luma(vec3 color) {
    return sqrt(dot(color, vec3(0.2126, 0.7152, 0.0722)));
}

vec3 antialias(vec3 center) {
    vec2 pixel = 1.0 / vec2(textureSize(filmicColor, 0));
    float c = luma(center);
    vec3 north = textureLod(filmicColor, uv - vec2(0, pixel.y), 0).rgb;
    vec3 south = textureLod(filmicColor, uv + vec2(0, pixel.y), 0).rgb;
    vec3 west = textureLod(filmicColor, uv - vec2(pixel.x, 0), 0).rgb;
    vec3 east = textureLod(filmicColor, uv + vec2(pixel.x, 0), 0).rgb;
    float n = luma(north);
    float s = luma(south);
    float w = luma(west);
    float e = luma(east);
    float low = min(c, min(min(n,s), min(w,e)));
    float high = max(c, max(max(n,s), max(w,e)));
    if (high - low < max(0.03, high * 0.12))
        return center;

    float nw = luma(textureLod(filmicColor, uv - pixel, 0).rgb);
    float ne = luma(textureLod(filmicColor, uv + pixel * vec2(1, -1), 0).rgb);
    float sw = luma(textureLod(filmicColor, uv + pixel * vec2(-1, 1), 0).rgb);
    float se = luma(textureLod(filmicColor, uv + pixel, 0).rgb);
    float horizontal = 2.0 * abs(n + s - 2.0 * c)
        + abs(nw + sw - 2.0 * w) + abs(ne + se - 2.0 * e);
    float vertical = 2.0 * abs(w + e - 2.0 * c)
        + abs(nw + ne - 2.0 * n) + abs(sw + se - 2.0 * s);
    bool acrossY = horizontal >= vertical;
    vec2 along = acrossY ? vec2(pixel.x, 0) : vec2(0, pixel.y);
    vec2 across = acrossY ? vec2(0, pixel.y) : vec2(pixel.x, 0);
    float negative = acrossY ? n : w;
    float positive = acrossY ? s : e;
    float flank = positive;
    if (abs(negative - c) > abs(positive - c)) {
        across = -across;
        flank = negative;
    }
    float midpoint = (c + flank) * 0.5;
    float threshold = abs(c - flank) * 0.25;
    vec2 edge = uv + across * 0.5;
    float offset = 0.0;
    // A short search gives stair steps a continuous coverage ramp.
    const float distances[4] = float[4](1.0, 2.0, 3.5, 5.5);
    vec2 edgeDistance = vec2(0);
    for (int i = 0; i < 4 && any(equal(edgeDistance, vec2(0))); ++i) {
        float d = distances[i];
        if (edgeDistance.x == 0.0) {
            float difference = luma(textureLod(filmicColor, edge - along * d, 0).rgb) - midpoint;
            if (abs(difference) >= threshold)
                edgeDistance.x = sign(difference) * d;
        }
        if (edgeDistance.y == 0.0) {
            float difference = luma(textureLod(filmicColor, edge + along * d, 0).rgb) - midpoint;
            if (abs(difference) >= threshold)
                edgeDistance.y = sign(difference) * d;
        }
    }
    vec2 lengths = mix(abs(edgeDistance), vec2(7.5), equal(edgeDistance, vec2(0)));
    float nearer = lengths.x < lengths.y ? edgeDistance.x : edgeDistance.y;
    if (nearer * (c - midpoint) < 0.0)
        offset = 0.5 - min(lengths.x, lengths.y) / (lengths.x + lengths.y);
    float average = (2.0 * (n + s + w + e) + nw + ne + sw + se) / 12.0;
    float subpixel = smoothstep(0.0, 1.0, abs(average - c) / (high - low));
    offset = max(offset, subpixel * subpixel * 0.72);
    return textureLod(filmicColor, uv + across * offset, 0).rgb;
}

// Carrying the picture from frame to frame while the view moves costs it some of its fine detail. That is put back here, once,
// where it cannot build up: the pixel is pushed away from its neighbours, never past the lightest or darkest of them. The
// alpha channel of the temporal pass says how many samples a pixel holds; still ones are sharp already.
vec3 sharpen(vec4 center) {
    vec2 pixel = 1.0 / vec2(textureSize(filmicColor, 0));
    vec3 n = textureLod(filmicColor, uv - vec2(0, pixel.y), 0).rgb, s = textureLod(filmicColor, uv + vec2(0, pixel.y), 0).rgb;
    vec3 w = textureLod(filmicColor, uv - vec2(pixel.x, 0), 0).rgb, e = textureLod(filmicColor, uv + vec2(pixel.x, 0), 0).rgb;
    vec3 low = min(center.rgb, min(min(n, s), min(w, e))), high = max(center.rgb, max(max(n, s), max(w, e)));
    // The share of the four neighbours that takes the farthest of them exactly to black or white.
    vec3 room = max(-low / (4.0 * high + 1e-4), (1.0 - high) / min(4.0 * low - 4.0, -1e-4));
    float share = max(-0.1875, min(max(room.r, max(room.g, room.b)), 0.0)) * mix(0.85, 0.25, smoothstep(9.0, 26.0, center.a))
        * smoothstep(0.5, 5.0, center.a);  // A pixel that only just came into view is one raw sample: nothing to sharpen.
    return clamp((center.rgb + share * (n + s + w + e)) / (1.0 + 4.0 * share), low * 0.9, min(high * 1.1, 1.0));
}

vec3 fromSrgb(vec3 color) {
    return mix(color / 12.92, pow((color + 0.055) / 1.055, vec3(2.4)), greaterThan(color, vec3(0.04045)));
}

// Triangular noise of one 8-bit step, applied in the encoded domain, removes banding in dim gradients.
vec3 dither(vec3 color, float amount) {
    vec2 p = gl_FragCoord.xy;
    float a = fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
    float b = fract(52.9829189 * fract(dot(p + vec2(47.0, 17.0), vec2(0.06711056, 0.00583715))));
    vec3 encoded = toSrgb(clamp(color, 0.0, 1.0)) + (a + b - 1.0) * (amount / 255.0);
    return fromSrgb(clamp(encoded, 0.0, 1.0));
}

void main() {
    vec4 held = textureLod(filmicColor, uv, 0);
    vec3 scene = held.rgb;
    if (post.debugView == 0) {
        if (post.antiAliasing == 1)
            scene = antialias(scene);
        else if (post.antiAliasing == 2)
            scene = sharpen(held);
        if (post.lutMinAndStrength.w > 0.0)
            scene = applyGrade(scene);
    }
    float uiCoverage = 0.0;
    if (post.includeUi != 0) {
        vec4 layer = textureLod(overlay, uv, 0);
        scene = layer.rgb + (1.0 - layer.a) * scene;
        uiCoverage = post.includeUi == 2 ? 0.0 : layer.a;
    }
    if (post.debugView == 0)
        scene = dither(scene, 1.0 - uiCoverage);
    scene = clamp(scene, 0.0, 1.0);
    outputColor = vec4(encodeSrgb ? toSrgb(scene) : scene, 1.0);
}
