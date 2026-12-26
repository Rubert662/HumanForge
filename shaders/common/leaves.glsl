// Cutout leaves. Far away a pixel holds many leaves and the gaps between them, and a plain cutout turns the averaged
// picture into one solid leaf the size of the whole spray. There, pixels are kept in proportion to how much the leaves
// cover, against noise that temporal anti-aliasing smooths into real thinness; the picture is also read a mip sharper.
// Sprays seen edge-on would smear into brush strokes, so they give way to the ones that face the eye.
// The depth prepass and the shading pass ask alike, and must: shading only lands where the depth is equal.
bool leavesDiscarded(uint slot, vec2 uv, vec2 dx, vec2 dy, float strength, float limit, vec2 pixel, float frameIndex) {
    const vec2 size = vec2(textureSize(textures[nonuniformEXT(slot)], 0));
    const vec2 a = dx * size, b = dy * size;
    const float across = dot(a, a) + dot(b, b), area = abs(a.x * b.y - a.y * b.x);
    const float longest = 0.5 * (across + sqrt(max(across * across - 4.0 * area * area, 0.0)));  // Squared.
    const float level = 0.5 * log2(max(longest, 1e-8));
    const float facing = area / max(longest, 1e-8);  // 1 seen square on, 0 edge-on.
    const float alpha = textureGrad(textures[nonuniformEXT(slot)], uv, dx * 0.35, dy * 0.35).a * strength;
    const vec2 at = floor(pixel) + vec2(5.588238) * mod(frameIndex, 64.0);
    const float noise = fract(52.9829189 * fract(dot(at, vec2(0.06711056, 0.00583715))));
    const float kept = mix(1.0, smoothstep(0.03, 0.30, facing), smoothstep(0.2, 1.4, level));
    return noise > kept || alpha < mix(limit, 0.34 + 0.40 * fract(noise * 7.13 + 0.37), 0.85 * smoothstep(1.2, 3.6, level));
}
