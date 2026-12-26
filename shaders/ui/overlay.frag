#version 460
#extension GL_EXT_nonuniform_qualifier : require

layout(set = 0, binding = 0) uniform sampler2D textures[];
layout(set = 0, binding = 40) uniform sampler2D backdrop;  // The scene, each level half the size of the last.
layout(push_constant) uniform OverlayDraw {
    vec2 extent;
    uint image;
    uint fill;  // ui::Fill
    vec4 shape;  // Of liquid glass: half its size, corner radius, blur.
    vec4 light;  // How far the edge bends light, rim, darkness and size of the shadow.
    vec4 glassTint;
} draw;
layout(location = 0) in vec2 uv;
layout(location = 1) in vec4 tint;
layout(location = 0) out vec4 outputColor;

vec3 toLinear(vec3 value) {
    return mix(value / 12.92, pow((value + 0.055) / 1.055, vec3(2.4)),
        greaterThan(value, vec3(0.04045)));
}

// Cubic B-spline filtering hides the texels of the small levels.
vec3 softLevel(vec2 at, float level) {
    vec2 size = vec2(textureSize(backdrop, int(level)));
    vec2 p = at * size - 0.5;
    vec2 f = fract(p);
    p -= f;
    vec2 f2 = f * f;
    vec2 f3 = f2 * f;
    vec2 w0 = (1.0 - f) * (1.0 - f) * (1.0 - f) / 6.0;
    vec2 w1 = (4.0 - 6.0 * f2 + 3.0 * f3) / 6.0;
    vec2 w3 = f3 / 6.0;
    vec2 w2 = 1.0 - w0 - w1 - w3;
    vec2 near = w0 + w1;
    vec2 far = w2 + w3;
    vec2 a = (p - 0.5 + w1 / near) / size;
    vec2 b = (p + 1.5 + w3 / far) / size;
    return near.y * (near.x * textureLod(backdrop, a, level).rgb + far.x * textureLod(backdrop, vec2(b.x, a.y), level).rgb)
        + far.y * (near.x * textureLod(backdrop, vec2(a.x, b.y), level).rgb + far.x * textureLod(backdrop, b, level).rgb);
}

// The first level has texels two pixels wide, and a level's filters spread light by about 0.75 of its texels.
vec3 blurredScene(vec2 pixel, float sigma) {
    float last = float(textureQueryLevels(backdrop) - 1);
    float level = clamp(log2(max(sigma, 0.01) / 0.75) - 1.0, 0.0, last);
    vec2 at = clamp(pixel / draw.extent, vec2(0.001), vec2(0.999));
    float low = floor(level);
    return mix(softLevel(at, low), softLevel(at, min(low + 1.0, last)), level - low);
}

// Distance to a box whose corners ease into its sides, and in yz the way straight out of it.
vec3 roundBox(vec2 p, vec2 half_, float radius) {
    vec2 side = vec2(p.x < 0.0 ? -1.0 : 1.0, p.y < 0.0 ? -1.0 : 1.0);
    float r = min(radius * 1.18, min(half_.x, half_.y));
    float power = mix(2.55, 2.0, smoothstep(0.80, 1.0, radius / min(half_.x, half_.y)));  // A capsule ends in a half circle.
    vec2 q = abs(p) - half_ + r;
    vec2 corner = max(q, 0.0);
    float reach = pow(pow(corner.x, power) + pow(corner.y, power), 1.0 / power);
    float d = min(max(q.x, q.y), 0.0) + reach - r;
    vec2 way = reach > 0.001 ? normalize(pow(corner / reach + 1e-5, vec2(power - 1.0))) : q.x > q.y ? vec2(1, 0) : vec2(0, 1);
    return vec3(d, way * side);
}

vec4 liquid() {
    vec2 half_ = draw.shape.xy;
    float bend = draw.light.x;
    vec3 box = roundBox(uv, half_, draw.shape.z);
    float d = box.x;
    vec2 way = box.yz;
    float shade = 0.0;
    if (draw.light.z > 0.0) {
        float soft = draw.light.w;
        float far = roundBox(uv - vec2(0, soft * 0.45), half_, draw.shape.z).x;
        float x = clamp(1.0 - (far + soft * 0.35) / (soft * 1.7), 0.0, 1.0);
        shade = draw.light.z * x * x * (3.0 - 2.0 * x);
    }
    float inside = clamp(0.5 - d, 0.0, 1.0);
    if (inside <= 0.0) { return vec4(0, 0, 0, shade); }
    // The edge is a quarter round. Light through it comes from deeper inside, the more so the steeper the glass is there.
    float width = min(bend * 1.55 + 1.0, min(half_.x, half_.y));
    float t = clamp(-d / width, 0.0, 1.0);
    float steep = 1.0 - sqrt(max(0.0, 1.0 - (1.0 - t) * (1.0 - t)));
    vec2 shift = -way * bend * steep * 2.1;
    float sigma = draw.shape.w * mix(0.55, 1.0, smoothstep(0.0, 0.9, t));
    vec3 seen;
    if (steep > 0.02) {   // Colors part a little where light bends most.
        vec3 a = blurredScene(gl_FragCoord.xy + shift * 0.90, sigma);
        vec3 b = blurredScene(gl_FragCoord.xy + shift, sigma);
        vec3 c = blurredScene(gl_FragCoord.xy + shift * 1.10, sigma);
        seen = vec3(a.r, b.g, c.b);
    } else {
        seen = blurredScene(gl_FragCoord.xy, sigma);
    }
    float gray = dot(seen, vec3(0.2126, 0.7152, 0.0722));
    seen = max(mix(vec3(gray), seen, 1.28), 0.0);
    vec3 glass = mix(seen, toLinear(draw.glassTint.rgb), draw.glassTint.a);
    // Lit from the upper left; the far rim catches what went through.
    vec2 lamp = normalize(vec2(-0.55, -0.83));
    float facing = dot(way, lamp);
    float glint = pow(max(facing, 0.0), 1.6) + 0.62 * pow(max(-facing, 0.0), 2.2) + 0.13;
    float pixel = draw.extent.y / 720.0;
    float line = smoothstep(1.7 * pixel, 0.35 * pixel, -d);
    float halo = pow(1.0 - t, 3.0);
    glass += draw.light.y * glint * (line * (0.60 + 0.35 * gray) + halo * 0.10 * (0.3 + gray));
    glass *= 1.0 - 0.10 * halo * max(-facing, 0.0) * draw.light.y;
    float alpha = inside + shade * (1.0 - inside);
    return vec4(clamp(glass, 0.0, 1.0) * inside, alpha);
}

void main() {
    if (draw.fill == 3u) {
        outputColor = vec4(blurredScene(gl_FragCoord.xy, draw.shape.x), 1.0);
        return;
    }
    if (draw.fill == 4u) {
        outputColor = liquid() * tint.a;
        return;
    }
    if (draw.fill != 0u) {
        float t = draw.fill == 1u ? dot(uv - draw.shape.xy, draw.shape.zw) : length((uv - draw.shape.xy) * draw.shape.zw);
        float steps = float(textureSize(textures[nonuniformEXT(draw.image)], 0).x);
        float along = (clamp(t, 0.0, 1.0) * (steps - 1.0) + 0.5) / steps;
        vec4 stop = textureLod(textures[nonuniformEXT(draw.image)], vec2(along, 0.25), 0.0);
        float fine = textureLod(textures[nonuniformEXT(draw.image)], vec2(along, 0.75), 0.0).a;
        float alpha = (stop.a * 256.0 + fine) / 257.0 * tint.a;
        outputColor = vec4(toLinear(stop.rgb) * alpha, alpha);
        return;
    }
    vec4 sampled = texture(textures[nonuniformEXT(draw.image)], uv, -0.5);
    float alpha = tint.a * sampled.a;
    vec3 srgb = clamp((tint.rgb * sampled.rgb) / max(alpha, 0.0001), 0.0, 1.0);
    outputColor = vec4(toLinear(srgb) * alpha, alpha);
}
