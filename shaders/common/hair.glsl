// Hair ribbons stand in for many fibres each. Their coverage falls off across the ribbon (u) and toward the
// tip (v); pixels keep or drop it against interleaved gradient noise, so the depth prepass, shadow maps and
// shading pass discard exactly the same pixels and temporal anti-aliasing turns the dither into soft hair.
// The pattern moves every frame under TAA (frameIndex, 0 when still), so the history averages it into
// coverage instead of keeping a fixed speckle.
// Inside the ribbon run a few separate fibres that wander and part toward the tip, so a lock seen up close is
// strands with gaps rather than a strip of paper. They stand closer together at the root.
float hairFibres(vec2 uv) {
    float wander = 0.05 * sin(uv.y * 9.0 + 1.7) + 0.025 * sin(uv.y * 23.0);
    return 0.5 + 0.5 * cos(6.2831853 * 4.0 * (uv.x + wander * uv.y));
}

// uv.y runs from 1 at the root to 0 at the tip: glTF counts V from the top, so a strand drawn upward from V 0 arrives
// turned round.
float hairCoverage(vec2 uv) {
    uv.y = 1.0 - uv.y;
    float across = 1.0 - smoothstep(0.6, 1.0, abs(2.0 * uv.x - 1.0));
    float along = 1.0 - smoothstep(0.72, 1.0, uv.y);
    float parted = mix(0.45, 0.85, smoothstep(0.05, 0.8, uv.y));
    return across * mix(0.5, 1.0, along) * mix(1.0, smoothstep(0.02, 0.5, hairFibres(uv)), parted);
}

float hairNoise(vec2 pixel) {
    return fract(52.9829189 * fract(dot(pixel, vec2(0.06711056, 0.00583715))));
}

// The whole part of u numbers the ribbon (0 when the asset has no numbers). Each number shifts the pattern: were it the
// same for all, every layer would drop the same pixels and thick hair would be no denser than its top ribbon.
bool hairDiscarded(vec2 uv, vec2 pixel, float frameIndex) {
    float ribbon = floor(uv.x);
    float threshold = fract(hairNoise(floor(pixel) + vec2(5.588238) * mod(frameIndex, 64.0)) + ribbon * 0.618034);
    return hairCoverage(vec2(uv.x - ribbon, uv.y)) < threshold;
}
