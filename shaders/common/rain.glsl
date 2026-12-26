#ifndef ENGINE_RAIN_GLSL
#define ENGINE_RAIN_GLSL

// Wet ground, puddles, their ripples and falling rain (frame.weather). Include after frame.glsl.

vec3 rainHash(vec3 p) {
    p = fract(p * vec3(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yxz + 33.33);
    return fract((p.xxy + p.yxx) * p.zyx);
}

float rainNoise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(rainHash(vec3(i, 7.0)).x, rainHash(vec3(i + vec2(1, 0), 7.0)).x, f.x),
        mix(rainHash(vec3(i + vec2(0, 1), 7.0)).x, rainHash(vec3(i + vec2(1, 1), 7.0)).x, f.x), f.y);
}

// How much standing water covers level ground at a place, 0 to 1.
float puddleAt(vec2 xz, float footprint) {
    float broad = rainNoise(xz * 0.19) * 0.62 + rainNoise(xz * 0.53 + 17.0) * 0.38;
    float detail = footprint < 0.4 ? rainNoise(xz * 2.3 + 5.0) - 0.5 : 0.0;
    float level = broad + detail * 0.09;
    float edge = 1.0 - 0.62 * frame.weather.y;
    return smoothstep(edge - 0.03, edge + 0.19, level) * step(0.001, frame.weather.y);
}

// Slope of rings spreading where drops land.
vec2 rainRipples(vec2 xz, float time) {
    vec2 slope = vec2(0.0);
    for (int layer = 0; layer < 3; ++layer) {
        vec2 p = xz * (3.1 + 1.7 * float(layer)) + float(layer) * 13.7;
        vec2 cell = floor(p);
        float clock = time * 1.55 + rainHash(vec3(cell, float(layer))).z;
        vec3 drop = rainHash(vec3(cell, floor(clock) + float(layer) * 71.0));
        vec2 away = p - cell - 0.3 - 0.4 * drop.xy;
        float age = fract(clock);
        float d = length(away);
        float ring = (d - age * 0.42) * 26.0;
        float strength = (1.0 - age) * (1.0 - age) * exp(-ring * ring * 0.16) * smoothstep(0.5, 0.36, d);
        slope += away / max(d, 0.02) * sin(ring) * strength;
    }
    return slope;
}

// Noise on a circle around the eye, `turns` cells about: without a seam where the circle closes.
float rainRound(float share, float turns, float v) {
    float u = share * turns;
    vec2 i = floor(vec2(u, v)), f = vec2(u, v) - i;
    f = f * f * (3.0 - 2.0 * f);
    float left = mod(i.x, turns), right = mod(i.x + 1.0, turns);
    return mix(mix(rainHash(vec3(left, i.y, 7.0)).x, rainHash(vec3(right, i.y, 7.0)).x, f.x),
        mix(rainHash(vec3(left, i.y + 1.0, 7.0)).x, rainHash(vec3(right, i.y + 1.0, 7.0)).x, f.x), f.y);
}

// Streaks between the eye and `depth` metres along `ray`: how much of the light behind they replace. A drop falls a hand's
// breadth while a shutter is open, so near ones are few, long and soft, and far ones melt into sheets that the gusts push along.
float fallingRain(vec3 ray, float depth, float time) {
    float flatness = length(ray.xz), hard = frame.weather.z;
    if (hard <= 0.0 || flatness < 0.12)
        return 0.0;
    float angle = atan(ray.x, ray.z), tall = ray.y / flatness;
    // One wind for all of it: every drop leans the same way across the world, a little more in each gust.
    float slant = (0.02 + 0.15 * smoothstep(0.45, 1.0, hard)) * sin(angle + 0.8) * (1.0 + 0.2 * sin(time * 0.6));
    float share = fract((angle + tall * slant) / (2.0 * pi) + 0.5);
    float covered = 0.0;
    const float distances[6] = float[](1.1, 2.3, 4.2, 7.0, 12.0, 20.0);
    const float widths[6] = float[](0.040, 0.044, 0.052, 0.062, 0.085, 0.13);
    const float weights[6] = float[](0.07, 0.13, 0.15, 0.13, 0.10, 0.07);
    for (int layer = 0; layer < 6; ++layer) {
        float reach = distances[layer];
        if (reach / flatness > depth)
            break;
        float columns = floor(210.0 + 235.0 * float(layer));
        float across = share * columns + float(layer) * 0.37;
        float column = mod(floor(across), columns);
        vec3 random = rainHash(vec3(column, float(layer), 3.0));
        float cell = 1.0 + 0.7 * random.y;
        float along = (tall * reach + frame.cameraPosition.y + time * (7.4 + random.x * 2.2)) / cell + random.z * 37.0;
        vec3 streak = rainHash(vec3(column, floor(along), float(layer) + 9.0));
        float on = step(streak.x, hard * 0.52);
        float size = (0.24 + 0.22 * streak.z) / cell, head = fract(along) - 0.05;
        // Thickest at the drop itself and thinning out above it.
        float body = smoothstep(0.0, 0.10, head / size) * smoothstep(1.0, 0.15, head / size);
        float x = abs(fract(across) - 0.25 - 0.5 * streak.y);
        covered += on * body * smoothstep(widths[layer], 0.0, x) * weights[layer] * (0.25 + 1.5 * streak.y * streak.y);
    }
    // Sheets: past the single drops, thicker and thinner air drifting by, drawn out along the fall.
    float far = smoothstep(14.0, 90.0, depth) * hard;
    if (far > 0.0) {
        float sheet = mix(rainRound(share, 9.0, tall * 1.6 + time * 0.22), rainRound(share, 23.0, tall * 3.1 + time * 0.4), 0.35);
        float grain = rainRound(share, 2300.0, tall * 26.0 + time * 23.0) * 0.6 + rainRound(share, 1300.0, tall * 17.0 + time * 17.0) * 0.4;
        covered += far * (0.034 + 0.026 * sheet + 0.026 * (grain - 0.5));
    }
    return min(covered * smoothstep(0.12, 0.45, flatness), 0.6);
}

// Drops bursting on level ground near the eye: a small crown for a moment, then nothing.
float rainSplash(vec3 place, float upward, float away, float time) {
    float hard = frame.weather.z;
    if (hard <= 0.05 || upward < 0.9 || away > 16.0)
        return 0.0;
    float burst = 0.0;
    for (int layer = 0; layer < 2; ++layer) {
        vec2 p = place.xz * (4.6 + 2.3 * float(layer)) + float(layer) * 7.3;
        vec2 cell = floor(p);
        float clock = time * 3.4 + rainHash(vec3(cell, float(layer) + 21.0)).z * 5.0;
        vec3 drop = rainHash(vec3(cell, floor(clock) + float(layer) * 53.0));
        float age = fract(clock) * 2.6;
        if (drop.z > hard * 0.8 || age > 1.0)
            continue;
        float d = length(p - cell - 0.2 - 0.6 * drop.xy), wide = 0.02 + 0.08 * age;
        burst += (smoothstep(0.045, 0.0, abs(d - wide)) * 0.7 + smoothstep(0.05, 0.0, d) * (1.0 - age)) * (1.0 - age);
    }
    return min(burst, 1.0) * 0.36 * smoothstep(16.0, 6.0, away);
}

#endif
